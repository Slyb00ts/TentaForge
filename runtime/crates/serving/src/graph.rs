// =============================================================================
// File: graph.rs
// Description: GraphSession, the one caller of begin_graph_load and run_graph (TF-P02-080 S3,
//              contract section 10): B1–B3 in the retained construction, the registry's
//              realization check, the host-tier check before and after the answer with its
//              charge, the verified weight writes, the seal, the runs and the release.
// Example: let mut session = GraphSession::open(&execution, &port, &device, security, "cpu", charges)?;
//          let graph = session.load_onnx(&source, &bytes, Vec::new(), 1, 1)?;
// =============================================================================

//! **One path.** A graph is loaded and run only through the plugin ABI, over one
//! typed model port — the plugin in this process or in a worker — so the same session drives
//! both hosting modes (ADR-0012's hosting equivalence is measured at that seam). S4 wires this
//! session into `ServingEntry`, HTTP and the CLI with decision B; until then the graph tests drive
//! it directly, a time-boxed exception to the "everything over `ServingEntry`" rule (decision
//! S3-5).
//!
//! **The host's memory, charged before it is held** (contract 7.1, 7.2): before the call the host
//! checks what it already knows — the retained document, the charged weights span and the
//! transport staging — against its [`GraphCharges`] account. After the answer it checks again with
//! the answered arena and charges the held part, both in one locked step (the confirmation
//! review's note N-1). A load that does not fit is aborted before any arena exists: the backend
//! allocates arenas only at the seal (review M-3).
//!
//! **Partial results stay** (ADR-0012): a refused load keeps its construction, the steps it
//! completed and its typed cause. Handles it minted are released before the refusal returns, and
//! a release that itself fails is recorded as a second cause, the first staying first.

use crate::error::{ServingRefusal, ServingResult};
use crate::graph_charges::{
    AccountFault, GraphCharge, GraphCharges, HostTierRefusal, TransientCharge,
};
use crate::ports::{GraphModel, GraphPinnedVersions, GraphRun, GraphSeatLease, GraphSeats};
use crate::tensor_frame::{
    FrameTensor, MAX_FRAME_MODEL_NAME_BYTES, MAX_TENSORS, TensorFrame, canonical_frame_bound,
};
use std::sync::Arc;
use tenta_core_types::TenantId;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::CurrentSourceOperation;
use tenta_device::plugin::error::PluginRefusal;
use tenta_device::plugin::graph::{
    GRAPH_DTYPE_F32, GRAPH_DTYPE_I64, GraphLoad, GraphOutput, GraphRequest, GraphTensor,
    graph_signature_hash, graph_snapshot_hash,
};
use tenta_device::plugin::graph::{
    RunGraphSizes, admit_graph_transport, graph_load_host_staging, run_graph_host_bookkeeping,
    run_graph_host_staging,
};
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::hosting::HostingMode;
use tenta_device::plugin::repr::{
    ContentHashRepr, GraphPortRepr, ProfileRefRepr, SecurityEnvelope,
};
use tenta_device::plugin::session::{
    DeviceFront, ExecutionFront, ModelCall, ModelFront, ModelLoadFront, ModelOperation, ModelPort,
    WorkspaceFront,
};
use tenta_device::plugin::{SourceOperationLoan, Status};
use tenta_execution_artifact::{
    ExecutionManifest, ONNX_GRAPH_TRANSPORT_BOUND, OnnxGraphHead, OnnxGraphParseLimits,
    OnnxGraphPortRow, ProfileDescriptor, TREE_CHUNK_BYTES, chunk_leaves, decode_onnx_graph_head,
    onnx_graph_body_hash, onnx_graph_dtype_width, onnx_graph_identity, write_tree_hash,
};
use tenta_graph::{
    ConstructionCharge, ConstructionChargeEvent, ConstructionChargeRequest, ConstructionChargeSite,
    ConstructionInterrupted, ConstructionPhase,
};
use tenta_ir::IrRegistry;
use tenta_ir::onnx_registry::{head_operation_entry, onnx_operation_id, register_onnx_entries};
use tenta_model_formats::onnx::{OnnxError, OnnxWireScan, ProtoError, ProtoLimits, scan_onnx_wire};
use tenta_model_runtime::{
    ModelLoadInterrupted, OnnxGraphAllowance, OnnxGraphConstruction, OnnxGraphPrepareRefusal,
    build_onnx_graph, onnx_materialization_bound, prepare_onnx_graph,
};
use tenta_quant::BackendId;
use tenta_tensor_processors::{
    GraphPort, HSEMOTION, IMAGE_LIMITS, MEDIAPIPE_HAND, MEDIAPIPE_PALM, MOVENET, PPOCR_DET,
    PortElement, PortMismatch, Profile, SCRFD, TensorProcessorRefusal, YOLO_FACE, YOLO_POSE, YOLOX,
    YUNET,
};

/// **The id the CPU backend's ONNX realizations are registered under** (S4-3), for the binary's
/// `Backend::realization_id`, which may not reach `tenta-ir` itself (E139).
pub use tenta_ir::onnx_registry::CPU_BACKEND_ID as CPU_REALIZATION_ID;
/// The GPU backends' realization ids (TF-P02-080 S6 packet §7), re-exported for the composition
/// root as the CPU's is.
pub use tenta_ir::onnx_registry::{
    AMD_BACKEND_ID as AMD_REALIZATION_ID, APPLE_GPU_BACKEND_ID as APPLE_GPU_REALIZATION_ID,
    NVIDIA_BACKEND_ID as NVIDIA_REALIZATION_ID,
};

/// The largest weights write (ADR-0045: 16 MiB per chunk), a whole number of leaves.
const MAX_WRITE_BYTES: u64 = 16 * 1024 * 1024;

/// The step a load or a run stopped at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphStep {
    Prepare,
    Build,
    Registry,
    Capability,
    HostTier,
    Begin,
    /// `share_graph_weights` (ABI 39), between the begin and the first chunk: reached only when a
    /// live graph on this device has an equal span root hash.
    Share,
    /// `set_precision_plan` (ABI 22), between the begin and the first chunk: reached only when the device declares the
    /// compute-precision group and the session was given a plan.
    Precision,
    Recheck,
    Write,
    Seal,
    Run,
    Release,
}

/// Why a load, a run or a release was refused.
#[derive(Debug)]
pub enum GraphSessionRefusal {
    /// The reader, the converter or an identity refused the file before B1–B3 ran.
    Prepare(OnnxGraphPrepareRefusal),
    /// B1–B3 stopped; the construction holds the cause.
    Build(ModelLoadInterrupted),
    /// The head did not parse on the host (a head handed to `load_head`).
    Head(String),
    /// A head operation that is not in the registry, or that the backend does not realize.
    NoRealization { operation: String, backend: String },
    /// The host's construction budget refused a `GraphLoad` event.
    Charge(ConstructionInterrupted),
    /// The backend does not advertise an encoding the manifest names.
    Encoding { encoding: u32 },
    /// The host tier cannot hold the load or the run now.
    HostTier(HostTierRefusal),
    /// The graph account is closed: it recorded a double release (its first, here), and refuses
    /// every demand until it is replaced (S4d round 3, F4). Not a capacity refusal: waiting never
    /// clears it.
    AccountFaulted(AccountFault),
    /// A plugin word refused.
    Plugin {
        step: GraphStep,
        refusal: PluginRefusal,
    },
    /// A request this session cannot build (a tensor count, a dtype, a shape).
    Request(&'static str),
    /// A host step after B1–B3 panicked; the payload is kept in [`GraphLoadFailure::panic`].
    Panicked { after: Option<GraphStep> },
    /// The file is one a processor profile is bound to by its structure (ADR-0070 extended to `onnx-graph`), and its output
    /// ports are not the profile's (decision S4-17, processors.md §5).
    Profile(TensorProcessorRefusal),
    /// The shared admission refused the head on the host before `begin_graph_load`: a two-tier
    /// load is admitted against the GPU realization table to compute its pinned staging
    /// (TF-P02-080 S6 packet §8 rule 3), so an integer value refuses here (decision S6-5).
    Admission(tenta_schedule::graph::GraphRefusal),
}

impl GraphSessionRefusal {
    /// The session's refusal for the account's: a faulted account's is its own,
    /// [`Self::AccountFaulted`]; any other is the host tier's.
    #[must_use]
    pub const fn account(refusal: HostTierRefusal) -> Self {
        match refusal.fault {
            Some(fault) => Self::AccountFaulted(fault),
            None => Self::HostTier(refusal),
        }
    }
}

/// What a refused load keeps (ADR-0012): the construction (for a file), the steps it completed,
/// the first cause and, when the abort of what it minted failed too, that second cause, together
/// with the minted handles and the host charge (`held`), which [`GraphSession::retry_abort`]
/// releases; and a host step's raw panic payload (`panic`).
///
/// **The construction is retained custody** (S4d construction review, finding 2). A failure lives
/// as long as its holder keeps it, so the construction's reservation is converted to retained
/// custody, which the account counts as held. It is admitted only beside every held graph's worst
/// run; when it is not, the construction is dropped at once and its reservation given back, and
/// `released_for_room` records why. A refusal before the construction exists keeps no reservation.
pub struct GraphLoadFailure<'b, 't> {
    port: &'t ModelPort,
    pub construction: Option<Box<OnnxGraphConstruction<'b>>>,
    pub steps: Vec<GraphStep>,
    pub cause: GraphSessionRefusal,
    pub second: Option<GraphSessionRefusal>,
    pub held: Option<HeldLoad>,
    pub panic: Option<HostPanic>,
    /// The account's refusal to retain the construction beside every held graph's worst run: the
    /// construction was dropped and its reservation given back.
    pub released_for_room: Option<HostTierRefusal>,
    /// The load's construction reservation (S4d), retained custody while the construction is
    /// kept; declared last so it is given back only after the construction is dropped.
    funding: Option<TransientCharge>,
}

impl GraphLoadFailure<'_, '_> {
    /// The bytes of the load's construction reservation this failure still holds as retained
    /// custody (S4d): given back when the failure, and with it the construction, is dropped.
    #[must_use]
    pub fn reserved_bytes(&self) -> u64 {
        self.funding.as_ref().map_or(0, TransientCharge::bytes)
    }

    /// Converts the construction's reservation to retained custody, or — when the account cannot
    /// hold it beside every held graph's worst run — drops the construction and then gives the
    /// reservation back. Without a construction there is nothing to keep, and the reservation is
    /// given back at once.
    fn retain_custody(mut self: Box<Self>) -> Box<Self> {
        let Some(funding) = self.funding.as_mut() else {
            return self;
        };
        if self.construction.is_none() {
            self.funding = None;
            return self;
        }
        if let Err(refusal) = funding.retain() {
            self.construction = None;
            self.funding = None;
            self.released_for_room = Some(refusal);
        }
        self
    }

    /// Borrows the original plugin callback panic from its retained session owner.
    pub fn session_panic(
        &self,
    ) -> Result<Option<std::cell::Ref<'_, tenta_device::plugin::RetainedPanic>>, PluginRefusal>
    {
        self.port.retained_session_panic()
    }

    /// Whether the stopped load still holds backend handles (its abort failed or a panic stopped
    /// it), so [`GraphSession::retry_abort`] is due.
    #[must_use]
    pub const fn holds_a_load(&self) -> bool {
        self.held.is_some()
    }
}

impl std::fmt::Debug for GraphLoadFailure<'_, '_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GraphLoadFailure")
            .field("construction", &self.construction)
            .field("steps", &self.steps)
            .field("cause", &self.cause)
            .field("second", &self.second)
            .field("held", &self.held)
            .field("panic", &self.panic)
            .field("released_for_room", &self.released_for_room)
            .finish()
    }
}

/// A load's original fronts and the host charge, held until a seal or an abort
/// succeeds.
#[derive(Debug)]
pub struct HeldLoad {
    load: ModelLoadFront,
    workspace: WorkspaceFront,
    charge: Option<GraphCharge>,
}

/// A host step's raw panic payload, kept whole (contract §12). It is lent out only as an opaque
/// [`tenta_graph::RetainedPanicView`], never as an erased `dyn Any`: a public erased position is
/// one a `MeasuredPathToken` could inhabit and be recovered from by `downcast` (TF-P02-042).
pub struct HostPanic {
    payload: Box<dyn std::any::Any + Send>,
}

impl HostPanic {
    fn new(payload: Box<dyn std::any::Any + Send>) -> Self {
        Self { payload }
    }

    /// Lends the retained payload out, opaquely.
    #[must_use]
    pub fn view(&self) -> tenta_graph::RetainedPanicView<'_> {
        tenta_graph::RetainedPanicView::new(&*self.payload)
    }
}

impl std::fmt::Debug for HostPanic {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("HostPanic(..)")
    }
}

/// A tensor on the host: dtype code, dimensions and little-endian bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostTensor {
    pub dtype: u32,
    pub dims: Vec<u64>,
    pub bytes: Vec<u8>,
}

impl HostTensor {
    /// This tensor as the borrowed run input for `port`. A rank past eight keeps its true rank
    /// and is refused by the port check rather than cut short here.
    #[must_use]
    pub fn view(&self, port: u32) -> FrameTensor<'_> {
        let mut shape = [0_u64; 8];
        for (slot, extent) in shape.iter_mut().zip(&self.dims) {
            *slot = *extent;
        }
        FrameTensor {
            port,
            dtype: self.dtype,
            rank: u32::try_from(self.dims.len()).unwrap_or(u32::MAX),
            shape,
            bytes: &self.bytes,
        }
    }
}

/// **A graph call in flight** (ABI 67, group 47), or a run's answer before it is cut: the call's seats, its ticket while it
/// is in flight, each request's written outputs once answered, the outputs' storage, and each request's funding, given back
/// when this is dropped. Owed its collect ([`GraphSession::collect_many_on`]) before any other word of its load.
pub struct GraphCallInFlight {
    slot: u32,
    ticket: Option<u64>,
    rows: Vec<Vec<WrittenOutput>>,
    output_storage: Vec<Vec<Aligned>>,
    alignment_copies: Vec<usize>,
    fundings: Vec<TransientCharge>,
    started: std::time::Instant,
}

impl std::fmt::Debug for GraphCallInFlight {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GraphCallInFlight")
            .field("slot", &self.slot)
            .field("ticket", &self.ticket)
            .field("requests", &self.output_storage.len())
            .finish_non_exhaustive()
    }
}

impl GraphCallInFlight {
    /// How many requests the call carries.
    #[must_use]
    pub fn requests(&self) -> usize {
        self.output_storage.len()
    }
}

/// What an `OK` answer wrote of one output: its type, its extents and its byte count.
type WrittenOutput = (u32, Vec<u64>, usize);

/// **A collect's refusal** ([`GraphSession::collect_many_on`]): the cause, and the call itself where the refusal came
/// before the plugin's collect, so its ticket is still in flight and is owed a collect again.
#[derive(Debug)]
pub struct CollectRefusal {
    /// Why the collect did not answer.
    pub refusal: GraphSessionRefusal,
    /// The call, still in flight on the device, or `None` once the plugin's collect retired its ticket.
    pub in_flight: Option<Box<GraphCallInFlight>>,
}

impl CollectRefusal {
    fn collected(refusal: GraphSessionRefusal) -> Self {
        Self {
            refusal,
            in_flight: None,
        }
    }

    fn in_flight(refusal: GraphSessionRefusal, call: GraphCallInFlight) -> Self {
        Self {
            refusal,
            in_flight: Some(Box::new(call)),
        }
    }
}

/// The outputs a call lends its plugin: one per port of each request, over the request's own storage.
fn graph_outputs<'s>(
    graph: &LoadedGraph,
    storage: &'s mut [Vec<Aligned>],
) -> Vec<Vec<GraphOutput<'s>>> {
    storage
        .iter_mut()
        .map(|storage| {
            graph
                .outputs
                .iter()
                .zip(storage.iter_mut())
                .enumerate()
                .map(|(port, (row, storage))| GraphOutput {
                    port: port as u32,
                    dtype: row.dtype,
                    bytes: storage.bytes_mut(),
                    rank: 0,
                    shape: [0; 8],
                    written: 0,
                })
                .collect()
        })
        .collect()
}

/// What an `OK` answer wrote of each output: its type, its extents and its bytes, held to the output's storage.
fn written_rows(
    outputs: &[Vec<GraphOutput<'_>>],
) -> Result<Vec<Vec<WrittenOutput>>, GraphSessionRefusal> {
    outputs
        .iter()
        .map(|outputs| {
            outputs
                .iter()
                .map(|output| {
                    let written = usize::try_from(output.written)
                        .map_err(|_| GraphSessionRefusal::Request("written"))?;
                    if written > output.bytes.len() {
                        return Err(GraphSessionRefusal::Request("written"));
                    }
                    let dims: Vec<u64> = output
                        .shape
                        .iter()
                        .take(output.rank as usize)
                        .copied()
                        .collect();
                    Ok((output.dtype, dims, written))
                })
                .collect()
        })
        .collect()
}

/// A loaded, sealed graph.
#[derive(Debug)]
pub struct LoadedGraph {
    model: ModelFront,
    workspace: WorkspaceFront,
    seats: u32,
    max_requests: u32,
    inputs: Vec<GraphPortRepr>,
    outputs: Vec<GraphPortRepr>,
    arena_bytes_per_seat: u64,
    charge: Option<GraphCharge>,
    graph_load: Option<(ConstructionCharge, Option<ConstructionChargeSite>)>,
    /// Set once the workspace is released, so a release that stopped halfway resumes at the model.
    workspace_released: bool,
    /// The processor profile bound to the file by its structure and checked against the head's
    /// output ports at load (decision S4-17; S4d step 4). `None` serves raw tensors only.
    profile: Option<&'static Profile>,
    /// The load's own `onnx_graph_identity` of the head it sent (S4c2c D2).
    artifact: ContentHash,
    /// The snapshot hash `begin_graph_load` carried for this load (S4c2c D2).
    snapshot: ContentHash,
    /// The manifest's span root hash (the hash of span ordinal zero): what an equal-root load
    /// shares its weights with (ABI 39). `None` for a manifest without a span zero.
    span_root: Option<ContentHash>,
    /// Whether this load holds a reference on another load's weights span instead of a span of
    /// its own (`share_graph_weights` answered `OK`).
    shares_weights: bool,
    /// What the backend answered to the plan the load requested: one entry per request, what will run (empty when
    /// no plan was requested or the device does not declare the group).
    precision: Vec<tenta_device::plugin::repr::PrecisionRoleRepr>,
    /// The output storage the host's output half gave back, for the next run ([`KeptOutputs`]).
    kept: Arc<KeptOutputs>,
    /// The most bytes `kept` holds, priced in the load's host charge.
    kept_bytes: u64,
}

impl LoadedGraph {
    /// **The bytes of output storage this graph keeps at most for its next runs**: its seats times the sum of its output ports'
    /// storage (each port's largest answer and 8 bytes of alignment), charged with the load as host memory.
    #[must_use]
    pub const fn kept_output_bytes(&self) -> u64 {
        self.kept_bytes
    }

    /// How many output storage buffers the graph keeps now for its next runs.
    #[must_use]
    pub fn kept_outputs(&self) -> usize {
        self.kept.kept()
    }

    /// The backend's answers to the compute-precision plan this load requested (ABI 22).
    #[must_use]
    pub fn precision(&self) -> &[tenta_device::plugin::repr::PrecisionRoleRepr] {
        &self.precision
    }

    /// The span root hash of this load's weights (ABI 39).
    #[must_use]
    pub const fn span_root(&self) -> Option<&ContentHash> {
        self.span_root.as_ref()
    }

    /// Whether this load took a reference on the weights span of another load, so the account
    /// charged its arenas only.
    #[must_use]
    pub const fn shares_weights(&self) -> bool {
        self.shares_weights
    }

    /// The processor profile the load bound to this file and checked against its ports, if any.
    #[must_use]
    pub const fn profile(&self) -> Option<&'static Profile> {
        self.profile
    }

    /// What the host's `GraphLoad` phase charged to the construction budget (charge table §2) and
    /// the last site it charged, for a load from a file; `None` for a head loaded directly.
    #[must_use]
    pub const fn graph_load_charge(
        &self,
    ) -> Option<(ConstructionCharge, Option<ConstructionChargeSite>)> {
        self.graph_load
    }

    /// The backend's activation arena per seat, as the load's plan answered it (ABI 69), or the begin's answer where no plan
    /// crossed; the account charged the load by it.
    #[must_use]
    pub const fn arena_bytes_per_seat(&self) -> u64 {
        self.arena_bytes_per_seat
    }

    /// The bytes the host charged for this load to its host limit (contract 7.1); on a one-tier
    /// account, everything the load holds.
    #[must_use]
    pub fn charged(&self) -> u64 {
        self.charge.as_ref().map_or(0, GraphCharge::bytes)
    }

    /// The bytes charged for this load to a two-tier account's device limit (its arenas and its
    /// span; TF-P02-080 S6 packet §8); zero on a one-tier account.
    #[must_use]
    pub fn charged_device(&self) -> u64 {
        self.charge.as_ref().map_or(0, GraphCharge::device_bytes)
    }

    /// The original model front the seal answered.
    #[must_use]
    pub const fn model(&self) -> &ModelFront {
        &self.model
    }

    /// The graph's one workspace.
    #[must_use]
    pub const fn workspace(&self) -> &WorkspaceFront {
        &self.workspace
    }

    /// Requests per `run_graph` call the load admits.
    #[must_use]
    pub const fn max_requests(&self) -> u32 {
        self.max_requests
    }

    /// The seats.
    #[must_use]
    pub const fn seats(&self) -> u32 {
        self.seats
    }

    /// The input ports.
    #[must_use]
    pub fn inputs(&self) -> &[GraphPortRepr] {
        &self.inputs
    }

    /// The output ports.
    #[must_use]
    pub fn outputs(&self) -> &[GraphPortRepr] {
        &self.outputs
    }

    /// The model and workspace fronts a run is prepared on, for the transport staging control
    /// that dispatches a run directly (S4d E2). Absent from a build without the `fixture` feature.
    #[cfg(feature = "fixture")]
    #[must_use]
    pub const fn fronts(&self) -> (&ModelFront, &WorkspaceFront) {
        (&self.model, &self.workspace)
    }

    /// The artifact identity this load sent: the head's `onnx_graph_identity`.
    #[must_use]
    pub const fn artifact(&self) -> &ContentHash {
        &self.artifact
    }

    /// The snapshot hash this load sent to `begin_graph_load`.
    #[must_use]
    pub const fn snapshot(&self) -> &ContentHash {
        &self.snapshot
    }
}

/// A stopped load's first cause and, when releasing what it minted failed too, the second.
type LoadStop = Box<(GraphSessionRefusal, Option<GraphSessionRefusal>)>;

/// A guarded load's stop: the cause, a second cause, and a host step's panic payload.
type GuardedStop = Box<(
    GraphSessionRefusal,
    Option<GraphSessionRefusal>,
    Option<HostPanic>,
)>;

/// The session over one opened device.
pub struct GraphSession<'t> {
    execution: &'t ExecutionFront,
    port: &'t ModelPort,
    device: &'t DeviceFront,
    security: SecurityEnvelope,
    backend: BackendId,
    registry: IrRegistry,
    charges: Arc<GraphCharges>,
    /// The load between its `begin_graph_load` answer and its seal or abort.
    in_flight: Option<HeldLoad>,
    /// The profile `load_onnx` bound to the file it is loading, read by the load's worst request
    /// (the task routes' demand is kept free beside held bytes) and moved into the loaded graph.
    loading_profile: Option<&'static Profile>,
    /// The compute-precision plan every load of this session requests (empty: none).
    precision: Vec<tenta_device::plugin::repr::PrecisionRoleRepr>,
    #[cfg(feature = "fixture")]
    panic_after: Option<GraphStep>,
}

fn hash_repr(hash: &ContentHash) -> Result<ContentHashRepr, GraphSessionRefusal> {
    ContentHashRepr::of(hash).map_err(|_| GraphSessionRefusal::Request("content hash"))
}

/// The `onnx-graph` v1 profile the S2 producer writes (its `schema_ref` is the S2 table).
#[cfg(test)]
fn profile() -> Result<(ProfileDescriptor, ProfileRefRepr), GraphSessionRefusal> {
    profile_for(1)
}

/// The `onnx-graph` profile of `version` (1, or 2 with Concat, Mul and Slice; ADR-0045 amendment of 2026-11-01).
fn profile_for(version: u32) -> Result<(ProfileDescriptor, ProfileRefRepr), GraphSessionRefusal> {
    let invalid = |_| GraphSessionRefusal::Request("profile");
    let digest = tenta_device::plugin::conformance::onnx_graph_schema_table_digest(version)
        .ok_or(GraphSessionRefusal::Request("profile version"))?;
    let descriptor = ProfileDescriptor {
        name: tenta_device::plugin::conformance::ONNX_GRAPH_PROFILE_NAME.into(),
        version,
        body_hash: onnx_graph_body_hash().map_err(|_| GraphSessionRefusal::Request("body"))?,
        schema_ref: ContentHash::new(
            SchemaId::new("onnx-schema-table", version)
                .map_err(|_| GraphSessionRefusal::Request("id"))?,
            digest,
        ),
    };
    let repr = ProfileRefRepr::new(
        &descriptor.name,
        descriptor.version,
        hash_repr(&descriptor.body_hash)?,
        hash_repr(&descriptor.schema_ref)?,
    )
    .map_err(invalid)?;
    Ok((descriptor, repr))
}

/// The profile version a decoded head belongs to: the version of the schema-table hash it carries.
fn head_profile_version(head: &OnnxGraphHead) -> u32 {
    head.schema_table.domain().version()
}

fn port_repr(row: &OnnxGraphPortRow) -> GraphPortRepr {
    GraphPortRepr {
        struct_size: std::mem::size_of::<GraphPortRepr>(),
        role: row.role,
        pair: row.pair,
        dtype: row.dtype,
        rank: row.rank,
        min: row.min,
        max: row.max,
        symbol: row.symbol,
        value_dependent: row.value_dependent,
        reserved: 0,
    }
}

const fn round_up(bytes: u64, page: u64) -> Option<u64> {
    match bytes.checked_add(page - 1) {
        Some(v) => Some(v / page * page),
        None => None,
    }
}

/// **An output port's storage capacity**: its type's width times its largest extents, the bytes a run's storage for it holds
/// (beside 8 bytes of alignment). The refusal names the dtype without a width or the capacity past the host's `usize`.
fn output_capacity(port: &GraphPortRepr) -> Result<u64, &'static str> {
    let width = onnx_graph_dtype_width(port.dtype).ok_or("output dtype")?;
    port.max
        .iter()
        .take(port.rank as usize)
        .try_fold(width, |bytes, extent| bytes.checked_mul(*extent))
        .filter(|bytes| usize::try_from(*bytes).is_ok())
        .ok_or("output capacity")
}

/// Every output port's [`output_capacity`], or `None` where one has none.
fn output_capacities(outputs: &[GraphPortRepr]) -> Option<Vec<u64>> {
    outputs
        .iter()
        .map(|port| output_capacity(port).ok())
        .collect()
}

/// A byte buffer whose start is aligned to 8, so every tensor dtype's element width divides its
/// address (ADR-0045: every pointer is aligned to the element width). Safe: the aligned window is
/// found with `align_offset`.
struct Aligned {
    storage: Vec<u8>,
    offset: usize,
    len: usize,
}

impl Aligned {
    fn zeroed(len: usize) -> Self {
        Self::over(vec![0_u8; len + 8], len)
    }

    /// **A kept output storage for a window of `len`**, its stale bytes cleared to zero first: the run sees the zeroed window a
    /// fresh allocation gives it. `storage` holds `len + 8` bytes of capacity, so nothing is allocated.
    fn cleared(mut storage: Vec<u8>, len: usize) -> Self {
        storage.fill(0);
        storage.resize(len + 8, 0);
        Self::over(storage, len)
    }

    fn over(storage: Vec<u8>, len: usize) -> Self {
        let offset = storage.as_ptr().align_offset(8).min(8);
        Self {
            storage,
            offset,
            len,
        }
    }

    fn of(bytes: &[u8]) -> Self {
        let mut out = Self::zeroed(bytes.len());
        out.bytes_mut().copy_from_slice(bytes);
        out
    }

    fn bytes(&self) -> &[u8] {
        self.storage
            .get(self.offset..self.offset + self.len)
            .unwrap_or_default()
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        self.storage
            .get_mut(self.offset..self.offset + self.len)
            .unwrap_or_default()
    }

    /// The first `written` bytes as an owned vector; the allocation itself when the window starts at its beginning (an allocator
    /// aligns a buffer this large to 16), trimmed to them where it held more, else a copy.
    fn into_bytes(mut self, written: usize) -> Vec<u8> {
        if self.offset == 0 {
            self.storage.truncate(written);
            if self.storage.capacity() > written + 8 {
                self.storage.shrink_to_fit();
            }
            self.storage
        } else {
            self.bytes().get(..written).unwrap_or_default().to_vec()
        }
    }

    /// **The first `written` bytes, kept at the storage's whole capacity where they fill at least half of the window** (and the
    /// window starts the allocation), so the storage can go back to its graph's [`KeptOutputs`]: `true` then. A smaller answer
    /// is [`Self::into_bytes`]'s, trimmed and never kept, so an answer holds at most twice the bytes it answers.
    fn into_kept_bytes(mut self, written: usize) -> (Vec<u8>, bool) {
        if self.offset == 0 && written.saturating_mul(2) >= self.len {
            self.storage.truncate(written);
            (self.storage, true)
        } else {
            (self.into_bytes(written), false)
        }
    }
}

/// **A graph's kept output storage** (the GB10's PP-OCR det collapse of 2026-12-02): the storage a run's outputs were answered in,
/// given back by the host's own output half once it has read them ([`crate::entry::TensorGraphAnswer::complete`]), and taken by
/// the next run of the graph instead of fresh memory. Fresh multi-megabyte memory is untouched kernel pages a device's copy faults
/// on page by page; kept storage has been written before.
///
/// One shelf per output capacity (the storage's `capacity + 8` bytes), holding at most the load's seats times the ports of that
/// capacity: the load's seats of output sets, priced once at the load as a host part of its charge
/// ([`LoadedGraph::kept_output_bytes`]). A buffer is counted in one place at a time: on its shelf by the load's charge, lent to a
/// run by that run's funding. Taken from by the one loop, given back to on whichever thread runs the output half.
pub(crate) struct KeptOutputs {
    shelves: std::sync::Mutex<Vec<Shelf>>,
}

/// The kept storage of one capacity: at most `limit` buffers of exactly `capacity` bytes of capacity.
struct Shelf {
    capacity: usize,
    limit: usize,
    kept: Vec<Vec<u8>>,
}

impl std::fmt::Debug for KeptOutputs {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("KeptOutputs")
            .field("kept", &self.kept())
            .finish_non_exhaustive()
    }
}

impl KeptOutputs {
    /// The shelves of a graph whose output ports answer `capacities` bytes at most, `sets` sets of them, and the bytes they keep
    /// at most. `None` when the bytes overflow.
    fn for_ports(capacities: &[u64], sets: u32) -> Option<(Self, u64)> {
        let mut shelves: Vec<Shelf> = Vec::new();
        let mut bytes = 0_u64;
        for capacity in capacities {
            let storage = usize::try_from(capacity.checked_add(8)?).ok()?;
            bytes = bytes.checked_add(capacity.checked_add(8)?.checked_mul(u64::from(sets))?)?;
            match shelves.iter_mut().find(|shelf| shelf.capacity == storage) {
                Some(shelf) => shelf.limit += sets as usize,
                None => shelves.push(Shelf {
                    capacity: storage,
                    limit: sets as usize,
                    kept: Vec::new(),
                }),
            }
        }
        Some((
            Self {
                shelves: std::sync::Mutex::new(shelves),
            },
            bytes,
        ))
    }

    fn shelves(&self) -> std::sync::MutexGuard<'_, Vec<Shelf>> {
        // every write under the lock is one push or one pop: a poisoned list is still a consistent one
        self.shelves
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Whether any shelf has room: a load bound to no detection keeps nothing, and its answers are trimmed as they always were.
    fn keeps(&self) -> bool {
        self.shelves().iter().any(|shelf| shelf.limit > 0)
    }

    /// A kept storage of exactly `capacity` bytes of capacity, or `None` (the run allocates).
    fn take(&self, capacity: usize) -> Option<Vec<u8>> {
        self.shelves()
            .iter_mut()
            .find(|shelf| shelf.capacity == capacity)
            .and_then(|shelf| shelf.kept.pop())
    }

    /// **Gives an answer's bytes back to their shelf**, where their capacity is one of the graph's output capacities and the
    /// shelf is not full; any other buffer is dropped.
    pub(crate) fn give_back(&self, bytes: Vec<u8>) {
        let mut shelves = self.shelves();
        if let Some(shelf) = shelves
            .iter_mut()
            .find(|shelf| shelf.capacity == bytes.capacity())
            && shelf.kept.len() < shelf.limit
        {
            shelf.kept.push(bytes);
            return;
        }
        drop(shelves);
        drop(bytes);
    }

    /// The buffers kept now.
    fn kept(&self) -> usize {
        self.shelves().iter().map(|shelf| shelf.kept.len()).sum()
    }

    /// Empties every shelf and keeps nothing from now on: the load's charge that priced them is refunded.
    fn close(&self) {
        let emptied: Vec<Vec<Vec<u8>>> = self
            .shelves()
            .iter_mut()
            .map(|shelf| {
                shelf.limit = 0;
                std::mem::take(&mut shelf.kept)
            })
            .collect();
        drop(emptied);
    }
}

/// **The bound on this crate's own host bookkeeping per tensor of a run**, in bytes: each input's
/// size entry, copy slot and plugin descriptor; each output's capacity entry, storage slot, plugin
/// destination, answer entry and answered extents (at most eight `u64`). The unit test
/// `the_bookkeeping_bound_covers_every_per_tensor_entry` checks it against the real layouts. What
/// the adapter allocates beneath the port is `tenta-device`'s own exact figure,
/// `run_graph_host_bookkeeping` (S4d E2 review), not part of this bound.
pub const RUN_BOOKKEEPING_PER_TENSOR: u64 = 512;

/// What one run allocates on the host while it runs (ADR-0047 §4), from the admitted inputs and
/// the admitted sizes: every misaligned input's aligned copy (`len + 8`), every output's
/// storage (`capacity + 8`), every answer copy at its capacity, [`RUN_BOOKKEEPING_PER_TENSOR`]
/// per tensor, the adapter's own host bookkeeping as `tenta-device` computes it from exact type
/// sizes (`run_graph_host_bookkeeping`, both modes), and — through a worker — the bridge client's
/// own staging for the run (S4d E2; nothing in process). `None` when the sum overflows.
#[must_use]
pub fn run_transient_bytes(
    hosting: HostingMode,
    inputs: &[FrameTensor<'_>],
    sizes: &RunGraphSizes,
) -> Option<u64> {
    let copies = inputs
        .iter()
        .filter(|tensor| tensor.bytes.as_ptr().align_offset(8) != 0)
        .try_fold(0_u64, |total, tensor| {
            total.checked_add((tensor.bytes.len() as u64).checked_add(8)?)
        })?;
    let outputs = sizes.capacities.iter().try_fold(0_u64, |total, capacity| {
        total.checked_add(capacity.checked_mul(2)?.checked_add(8)?)
    })?;
    let tensors = (inputs.len() as u64).checked_add(sizes.capacities.len() as u64)?;
    let staging = run_graph_host_staging(hosting, std::slice::from_ref(sizes))?.checked_add(
        run_graph_host_bookkeeping(
            hosting,
            sizes.inputs.len(),
            sizes.capacities.len(),
            std::slice::from_ref(sizes),
        )?,
    )?;
    copies
        .checked_add(outputs)?
        .checked_add(tensors.checked_mul(RUN_BOOKKEEPING_PER_TENSOR)?)?
        .checked_add(staging)
}

/// **The worst single request of a graph** (S4d review finding 1, and E4): the received frame
/// body at its largest ([`frame_body_bound`] with a 256-byte name), every input copied at its
/// port's maximum (`bytes + 8`, as if misaligned) plus [`run_transient_bytes`]'s outputs,
/// answers, bookkeeping and — through a worker — bridge staging at the port maxima. A load keeps
/// this free of held bytes, so every request of an admitted graph — its body and the run grown on
/// it — fits once the transients around it are given back. The answer frame's serialization
/// (S4d E3) owns only its response head beside the answer, which this covers. `None` on overflow
/// or a port without a width.
#[must_use]
pub fn worst_run_transient_bytes(
    hosting: HostingMode,
    inputs: &[GraphPortRepr],
    outputs: &[GraphPortRepr],
) -> Option<u64> {
    let port_bytes = |port: &GraphPortRepr| {
        port.max
            .iter()
            .take(port.rank as usize)
            .try_fold(onnx_graph_dtype_width(port.dtype)?, |bytes, extent| {
                bytes.checked_mul(*extent)
            })
    };
    let input_bytes: Vec<u64> = inputs.iter().map(port_bytes).collect::<Option<_>>()?;
    let output_bytes: Vec<u64> = outputs.iter().map(port_bytes).collect::<Option<_>>()?;
    let copies = input_bytes.iter().try_fold(0_u64, |total, bytes| {
        total.checked_add(bytes.checked_add(8)?)
    })?;
    let outputs_total = output_bytes.iter().try_fold(0_u64, |total, bytes| {
        total.checked_add(bytes.checked_mul(2)?.checked_add(8)?)
    })?;
    let tensors = (inputs.len() as u64).checked_add(outputs.len() as u64)?;
    let sizes = [RunGraphSizes {
        inputs: input_bytes,
        capacities: output_bytes,
    }];
    let staging = run_graph_host_staging(hosting, &sizes)?.checked_add(
        run_graph_host_bookkeeping(hosting, inputs.len(), outputs.len(), &sizes)?,
    )?;
    let body = frame_body_bound(MAX_FRAME_MODEL_NAME_BYTES, inputs)?;
    copies
        .checked_add(outputs_total)?
        .checked_add(tensors.checked_mul(RUN_BOOKKEEPING_PER_TENSOR)?)?
        .checked_add(staging)?
        .checked_add(body)
}

/// **The largest body any route of a graph receives** (S4d2, PM decision R2): its largest
/// `/v1/tensors` frame, or the task form bound when a profile is bound and that is larger. A load
/// keeps one more of these free so a receiving server's second large-body slot is funded. `None`
/// on overflow.
#[must_use]
pub fn largest_route_body(inputs: &[GraphPortRepr], profile: Option<&Profile>) -> Option<u64> {
    let frame = frame_body_bound(MAX_FRAME_MODEL_NAME_BYTES, inputs)?;
    Some(match profile {
        Some(_) => frame.max(VISION_BODY_BOUND),
        None => frame,
    })
}

/// **The detector profiles a load binds by the graph's class** (decision S4-17; S4d step 4; ADR-0070 extended to `onnx-graph`):
/// a graph of a profile's class, or one of the forms the host makes of it, is served by that profile, whatever its weights. A
/// graph of none of them serves raw tensors only. YuNet runs on every graph backend; YOLOX-tiny joins with
/// `onnx-graph` version 2 (Concat, Mul and Slice; ADR-0045 amendment of 2026-11-01); the other detector profiles join
/// when their graphs do.
pub const DETECTION_PROFILES: &[&Profile] = &[
    &YUNET,
    &YOLOX,
    &SCRFD,
    &PPOCR_DET,
    &YOLO_FACE,
    &YOLO_POSE,
    &HSEMOTION,
    &MOVENET,
    &MEDIAPIPE_PALM,
    &MEDIAPIPE_HAND,
];

/// **The input symbols a detector file leaves free, bound to the profile's frame side** when a load names no bindings
/// (`(profile name, symbols)`): SCRFD declares its input `[1,3,?,?]` and its decoder is built for the 640 frame.
/// A symbol bound to the profile's frame side (`None`) or to a fixed extent.
type ProfileSymbols = (&'static str, &'static [(&'static str, Option<u64>)]);

/// PP-OCR detection declares `[DynamicDimension.0, 3, DynamicDimension.1, DynamicDimension.2]`: one image, the frame side on
/// each spatial axis.
const PROFILE_SYMBOLS: &[ProfileSymbols] = &[
    ("scrfd-v1", &[("?", None)]),
    (
        "ppocr-det-v1",
        &[
            ("DynamicDimension.0", Some(1)),
            ("DynamicDimension.1", None),
            ("DynamicDimension.2", None),
        ],
    ),
    // HSEmotion declares `[batch_size, 3, 224, 224]`: one image a run
    ("hsemotion-v1", &[("batch_size", Some(1))]),
];

/// The transform pin of the recognizer whose graph ends in the device pick (the processor chain of its declaration).
pub const PICK_TRANSFORM: &str = "tenta-graph-processors/1 ctc-pick-argmax/1";

/// The deployment text of a graph served on the raw tensor route with `seats` workspace seats and `width` requests a run: the configuration pin of a graph
/// that has no detector profile, and of the recognizer with its pick.
#[must_use]
pub fn tensors_deployment(seats: u32, width: u32) -> String {
    format!("tenta-graph-deployment/1 route=tensors seats={seats} max-requests={width}")
}

impl GraphDeclaration {
    /// The declaration of the recognizer whose graph ends in the device pick (`graph_file` answered `true`): a different deployment from the file it came from.
    ///
    /// # Errors
    /// A schema identifier the content-hash vocabulary refuses (not reachable for these names).
    pub fn pick_recognizer(seats: u32, width: u32) -> ServingResult<Self> {
        Self::declared(PICK_TRANSFORM, &tensors_deployment(seats, width))
    }
}

/// Whether `outputs` are the device pick's: `ctc_pick_ids` (`int64`) then `ctc_pick_values` (`f32`), each `[batch, steps, 1]` (rank 3, the last extent 1).
fn pick_outputs(outputs: &[GraphPortRepr]) -> bool {
    matches!(
        outputs,
        [ids, values] if ids.dtype == GRAPH_DTYPE_I64
            && values.dtype == GRAPH_DTYPE_F32
            && [ids, values].iter().all(|port| port.rank == 3 && port.min[2] == 1 && port.max[2] == 1)
    )
}

/// The symbols the recognizer with its pick binds at load: one crop (`DynamicDimension.0`) on the canvas `REC_CANVAS` wide (`DynamicDimension.1`; 1280,
/// `T = 160` time steps). PP-OCRv5 recognition declares `[DynamicDimension.0, 3, 48, DynamicDimension.1]`; a line wider than its 48-pixel height by
/// more than 26.7 times is squeezed.
#[must_use]
pub fn pick_recognizer_symbols() -> Vec<(String, u64)> {
    vec![
        ("DynamicDimension.0".to_owned(), 1),
        (
            "DynamicDimension.1".to_owned(),
            tenta_tensor_processors::REC_CANVAS as u64,
        ),
    ]
}

/// **What a graph file is**, read from its structure (ADR-0070 extended to `onnx-graph`; never from its bytes' checksum): a detector
/// profile's export or a form the host made of it, the recognizer's export or that export with its pick, or a graph of none.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Recognised {
    /// A detector profile serves it, as this form.
    Detector(tenta_tensor_processors::Profiled),
    /// A PP-OCRv5 recognition export (`PPOCR_REC_CLASS`), with the device pick appended or not.
    Recognizer { picked: bool },
    /// A graph no profile serves: it runs raw. Its class where it has one (a speech graph's), `None` for a graph of no class.
    Raw(Option<GraphClass>),
}

/// **What a structure read of a document may hold**: half of the construction reservation the document is funded with
/// ([`construction_bytes`]), which the read runs inside and gives back before the construction is built. The other half is the
/// read's field lists and maps, a few dozen bytes a wire field where the reservation funds 1 KiB.
#[must_use]
const fn recognition_bytes(fields: u64, materialized: u64) -> u64 {
    construction_bytes(fields, materialized) / 2
}

/// The refusal of a graph whose structure read passes what its load is funded for ([`recognition_bytes`]): its text, its
/// names or its values are past what any graph of its fields holds. Refused, never served raw unrecognised.
pub const STRUCTURE_PAST_ITS_FUNDING: &str =
    "the graph's structure passes what its load is funded for";

/// A document's pre-scan: its funding for a read of its structure ([`recognition_bytes`]), `None` past the field cap (its
/// load is refused there).
fn recognition_funding(bytes: &[u8]) -> Option<u64> {
    let scan = construction_scan(bytes);
    (scan.fields <= CONSTRUCTION_FIELD_ALLOWANCE)
        .then(|| recognition_bytes(scan.fields, onnx_materialization_bound(&scan)))
}

/// [`Recognised`] of `bytes`, its structure read holding at most `budget` bytes of text; a file whose structure is not read
/// is [`Recognised::Raw`]. A read past `budget` is the `Err`: the graph is not judged.
fn recognised_within(bytes: &[u8], budget: u64) -> Result<Recognised, &'static str> {
    use tenta_tensor_processors::structure::{GraphStructure, StructureRefusal, recognise};
    let structure = match GraphStructure::read_within(bytes, budget) {
        Ok(structure) => structure,
        Err(StructureRefusal::Bound) => return Err(STRUCTURE_PAST_ITS_FUNDING),
        Err(_) => return Ok(Recognised::Raw(None)),
    };
    if let Some(served) = tenta_tensor_processors::served_by(&structure, DETECTION_PROFILES) {
        return Ok(Recognised::Detector(served));
    }
    if structure.digest() == tenta_tensor_processors::PPOCR_REC_PICK_STRUCTURE {
        return Ok(Recognised::Recognizer { picked: true });
    }
    match recognise(
        &structure,
        tenta_tensor_processors::graph_classes::GRAPH_CLASSES,
    ) {
        Ok(class) if class == tenta_tensor_processors::PPOCR_REC_CLASS => {
            Ok(Recognised::Recognizer { picked: false })
        }
        class => Ok(Recognised::Raw(class.ok())),
    }
}

/// The class of a graph that is `what`.
fn class_of(what: Recognised) -> Option<GraphClass> {
    match what {
        Recognised::Detector(served) => Some(served.profile.class),
        Recognised::Recognizer { .. } => Some(tenta_tensor_processors::PPOCR_REC_CLASS),
        Recognised::Raw(class) => class,
    }
}

/// [`Recognised`] of `bytes` within its own funding; a file past the field cap is [`Recognised::Raw`] unread. Only the crate's
/// tests read a file this way, unreserved: a host reads it inside [`graph_file`]'s reservation or a load's.
#[cfg(test)]
fn recognised(bytes: &[u8]) -> Result<Recognised, &'static str> {
    recognition_funding(bytes).map_or(Ok(Recognised::Raw(None)), |budget| {
        recognised_within(bytes, budget)
    })
}

/// The refusal of a host edit whose file is not the form its profile lists: the edit and the listing disagree.
const UNLISTED_FORM: ServingRefusal = ServingRefusal::Processor {
    rule: "the edited graph is not a form its profile lists",
};

/// `file` where its structure digest is `listed`, refused as [`UNLISTED_FORM`] otherwise; read within `budget`.
fn listed_form(file: Vec<u8>, listed: Option<[u8; 32]>, budget: u64) -> ServingResult<Vec<u8>> {
    let digest =
        match tenta_tensor_processors::structure::GraphStructure::read_within(&file, budget) {
            Ok(structure) => Some(structure.digest()),
            Err(tenta_tensor_processors::structure::StructureRefusal::Bound) => {
                return Err(ServingRefusal::Processor {
                    rule: STRUCTURE_PAST_ITS_FUNDING,
                });
            }
            Err(_) => None,
        };
    if digest.is_some() && digest == listed {
        Ok(file)
    } else {
        Err(UNLISTED_FORM)
    }
}

/// **A graph file as every load of it reads it** ([`graph_file`]): the bytes the backend is given, whether the recognizer's
/// pick was appended, the family's seats and call width ([`family_of`]), the detector profile that serves it and the graph's class
/// (any rule's: a speech graph's too).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServedFile {
    pub bytes: Vec<u8>,
    pub picked: bool,
    /// `(seats, max_requests)`.
    pub family: (u32, u32),
    /// The detection profile that serves the file by its structure, or none: what a file is, whatever name an operator serves
    /// it under. A caller that chooses by the graph (the host's precision plan of a graph load) reads this, never the served
    /// name.
    pub profile: Option<&'static str>,
    /// The class of the graph (ADR-0070 extended to `onnx-graph`): a detector profile's, the recognizer's, another rule's (a
    /// speech graph's), or none for a graph of no class. The host's precision rows and the speech roads choose by it.
    pub class: Option<GraphClass>,
}

/// **A graph's class** (ADR-0070 extended to `onnx-graph`), as the host keys what it decides by the graph.
pub use tenta_tensor_processors::structure::GraphClass;

/// **The number of `Conv` nodes the program a graph of `class` is served as runs** (its rule's `convs`): a row that names a Conv
/// of the class is held to `1..=` it. `None` for a class no rule names, and for a class a detector profile serves cut
/// ([`tenta_tensor_processors::Profile::cut`]: MoveNet, the palm detector, the hand landmarks), whose served program is the cut
/// one and whose rule counts the export: no count of the cut program is listed, so no row names such a class yet.
#[must_use]
pub fn class_convs(class: GraphClass) -> Option<usize> {
    if DETECTION_PROFILES
        .iter()
        .any(|profile| profile.class == class && profile.cut.is_some())
    {
        return None;
    }
    tenta_tensor_processors::graph_classes::GRAPH_CLASSES
        .iter()
        .find(|rule| rule.class == class)
        .map(|rule| rule.convs)
}

/// **The bytes a graph file is loaded as** on the backend `realization`, by what the file is ([`Recognised`]): an export of a
/// profile that cuts, cut on every backend ([`tenta_tensor_processors::cut_graph::with_cut`]; ADR-0045 amendment of 2026-12-01, the
/// graph cut), and from there as the cut file; a recognition export with the CTC pick appended to its graph
/// ([`tenta_tensor_processors::pick_graph::with_device_pick`]); a detector's export or cut, on a backend whose row of
/// [`BYTE_INPUT_DETECTORS`] names its profile and where the profile lists the byte form, with its input handed as the canvas's
/// bytes ([`tenta_tensor_processors::byte_graph::with_byte_input`] with the profile's normalisation: the same model, the same
/// profile, its input stage writing bytes); any other file as it was read. Each edit is held to the form its profile lists, so
/// every later reading of the file finds the same profile. The second answer says whether the pick was appended, which the
/// deployment declaration pins ([`GraphDeclaration::pick_recognizer`]) and the OCR routes read back
/// ([`GraphModel::ctc_pick_recognizer`]): a file that is not of the recognition class is never one, so a different recognition
/// export is refused by the route that would use it as one, before its request runs the detector. A backend that cannot run
/// `ArgMax` and `ReduceMax` refuses the load by name.
///
/// The file is read once, within a reservation of `account` as large as a load of it is funded with ([`recognition_bytes`])
/// plus the file's bytes for its edited copy, given back before the answer; a file past the field cap is answered as it was read (its load refuses it).
///
/// A file is recognised by its structure, whatever its names; the edits still find their places by the export's names (the
/// cut's tensor, the input port the byte input replaces, the recognizer's output the pick reads), so a re-export that renames
/// them is recognised as its class and then refused by the edit, by name, never served unedited.
///
/// # Errors
/// The account's refusal of the read's reservation; a structure past what its load is funded for
/// ([`STRUCTURE_PAST_ITS_FUNDING`]); a recognition export the pick cannot be appended to (its operator set is outside
/// [`tenta_tensor_processors::pick_graph::PICK_OPSETS`] included); an export the byte input cannot be written into or its cut
/// made in; an edit whose file is not the form its profile lists.
pub fn graph_file(
    file: Vec<u8>,
    realization: &str,
    account: &std::sync::Arc<GraphCharges>,
) -> ServingResult<ServedFile> {
    let Some(budget) = recognition_funding(&file) else {
        return Ok(ServedFile {
            bytes: file,
            picked: false,
            family: (1, 1),
            profile: None,
            class: None,
        });
    };
    // the read, and the edited copy beside the file (an edit writes a new file of about the file's bytes)
    let funding = account
        .reserve_transient(budget.saturating_mul(2).saturating_add(file.len() as u64))
        .map_err(crate::server::body_refusal)?;
    let what =
        recognised_within(&file, budget).map_err(|rule| ServingRefusal::Processor { rule })?;
    let (bytes, picked) = edited(file, what, realization, budget)?;
    drop(funding);
    Ok(ServedFile {
        bytes,
        picked,
        family: family_of(what, realization),
        profile: match what {
            Recognised::Detector(served) => Some(served.profile.name),
            Recognised::Recognizer { .. } | Recognised::Raw(_) => None,
        },
        class: class_of(what),
    })
}

/// [`graph_file`]'s bytes for a file that is `what`: each edit's form read within `budget`.
fn edited(
    file: Vec<u8>,
    what: Recognised,
    realization: &str,
    budget: u64,
) -> ServingResult<(Vec<u8>, bool)> {
    use tenta_tensor_processors::Form;
    let processor = |rule: &'static str| ServingRefusal::Processor { rule };
    match what {
        Recognised::Recognizer { picked: false } => {
            let picked =
                tenta_tensor_processors::pick_graph::with_device_pick(&file, "fetch_name_0")
                    .map_err(|refusal| processor(refusal.rule()))?;
            let picked = listed_form(
                picked,
                Some(tenta_tensor_processors::PPOCR_REC_PICK_STRUCTURE),
                budget,
            )?;
            Ok((picked, true))
        }
        Recognised::Detector(served) if served.form != Form::Bytes => {
            let profile = served.profile;
            let file = match (served.form, profile.cut) {
                (Form::Export, Some(cut)) => listed_form(
                    tenta_tensor_processors::cut_graph::with_cut(&file, cut)
                        .map_err(|refusal| processor(refusal.rule()))?,
                    profile.cut_structure,
                    budget,
                )?,
                _ => file,
            };
            if profile.byte_structure.is_none() || !takes_byte_input(profile, realization) {
                return Ok((file, false));
            }
            let bytes =
                tenta_tensor_processors::byte_graph::with_byte_input(&file, &profile.normalise)
                    .map_err(|refusal| processor(refusal.rule()))?;
            Ok((listed_form(bytes, profile.byte_structure, budget)?, false))
        }
        Recognised::Detector(_) | Recognised::Recognizer { picked: true } | Recognised::Raw(_) => {
            Ok((file, false))
        }
    }
}

/// **The detectors a backend is served with a byte input**, by the backend's own measurement through the production path:
/// `(realization, profile names)` (ADR-0045 amendment of 2026-11-30, decision 8). The backend's admission table takes a port of
/// bytes ([`tenta_schedule::graph::backend_realizations`]) and its kernel reads the planner's table; a backend that is not here,
/// and a detector its row does not name, are fed the normalised tensor as before. The Apple GPU's row is the graphs whose
/// median request of three alternated rounds was shorter at one, eight and 32 clients (1 to 10 %); YOLOX-tiny was not
/// and keeps the tensor (`evidence/TF-P02-104/apple-graphs-against-coreml-20261130.md`, step 18); yolov8n-pose was not at
/// eight body readers and is with sixteen (1.2 to 3 % at eight clients, 2.6 % at 32 by the median, step 22); the palm
/// detector's and the hand landmarks' cuts 1 to 2.5 % at 32 clients (step 23). On the GB10 the hand landmarks' cut gained 1.7 % at 32
/// clients over its four seats in both passes (+1.0 and +2.3 %), at eight in one pass of two, and the palm detector's nothing (0.0 to
/// -2.0 %), so it keeps the tensor there (`evidence/TF-P02-104/gb10-hand-20261201.md`).
const BYTE_INPUT_DETECTORS: [(&str, &[&str]); 3] = [
    (
        NVIDIA_REALIZATION_ID,
        &[
            "ppocr-det-v1",
            "yolo-pose-v1",
            "yolo-face-v1",
            "yolox-v1",
            "yunet-v1",
            "scrfd-v1",
            "movenet-v1",
            "mediapipe-hand-v1",
        ],
    ),
    (
        AMD_REALIZATION_ID,
        &[
            "ppocr-det-v1",
            "yolo-pose-v1",
            "yolo-face-v1",
            "yolox-v1",
            "yunet-v1",
            "scrfd-v1",
            "hsemotion-v1",
            "movenet-v1",
            "mediapipe-palm-v1",
            "mediapipe-hand-v1",
        ],
    ),
    (
        APPLE_GPU_REALIZATION_ID,
        &[
            "yolo-pose-v1",
            "ppocr-det-v1",
            "yolo-face-v1",
            "yunet-v1",
            "scrfd-v1",
            "hsemotion-v1",
            "mediapipe-palm-v1",
            "mediapipe-hand-v1",
        ],
    ),
];

/// Whether `realization`'s row of [`BYTE_INPUT_DETECTORS`] names `profile`.
fn takes_byte_input(profile: &Profile, realization: &str) -> bool {
    BYTE_INPUT_DETECTORS
        .iter()
        .any(|(backend, names)| *backend == realization && names.contains(&profile.name))
}

/// The most seats, and requests in one `run_graph` call, a graph load may name (the plugin ABI's bound).
pub const MAX_GRAPH_SEATS: u32 = tenta_device::plugin::graph::GRAPH_MAX_REQUESTS;

/// **The widest load the admission allows of `(seats, max_requests)`** (G1): the call width is cut to
/// `GRAPH_WORK_CAP / work_per_request`, at least one; the seats to what the calls a device keeps in flight at that
/// figure can hold (`GRAPH_MAX_IN_FLIGHT` times it), since a seat adds no work to a call (the cap bounds one call,
/// and the seats are priced by their arenas; ADR-0047 amendment of 2026-12-04). A graph the shared admission does not
/// plan (an operation outside its table) is left as asked and the backend admits or refuses it as
/// before. A caller that asks for one seat and one request is never touched. The table is the
/// backend's ([`tenta_schedule::graph::backend_realizations`]).
fn admitted_width(
    head: &OnnxGraphHead,
    seats: u32,
    max_requests: u32,
    backend_id: &str,
) -> (u32, u32) {
    if seats <= 1 && max_requests <= 1 {
        return (seats, max_requests);
    }
    let Ok(program) = tenta_schedule::graph::admit(
        head_profile_version(head),
        head,
        &tenta_schedule::graph::backend_realizations(backend_id),
        1,
    ) else {
        return (seats, max_requests);
    };
    let most = tenta_schedule::graph::GRAPH_WORK_CAP / program.work_per_request.max(1);
    let most = u32::try_from(most).unwrap_or(u32::MAX).max(1);
    let in_flight = u32::try_from(tenta_device::plugin::graph::GRAPH_MAX_IN_FLIGHT).unwrap_or(1);
    (
        seats.min(most.saturating_mul(in_flight)),
        max_requests.min(most),
    )
}

/// **The seats a graph family is loaded with, and the width of its `run_graph` call** (ADR-0047,
/// G1): `(seats, max_requests)`. A caller may submit up to `max_requests` requests of one graph in
/// a single call; the seats are the workspace slots that call may be spread over. The family is
/// told by what the file is ([`Recognised`]) as the profile bindings are; a file no family lists keeps `(1, 1)`.
///
/// A backend that runs a call's requests at once on the load's seats loads the detectors it measured
/// faster that way with several seats and a call as wide (four, eight where its row says so), memory linear in the seats
/// ([`OVERLAPPED_DETECTORS`]: NVIDIA, the 3090's table, a call over R requests of one graph 1.16-1.31x
/// per request, and since 2026-12-01 the pose and face graphs, 13 to 15 % less a request with eight
/// clients and 9 to 11 % with 32, nothing to one, where SCRFD gains nothing on sm_86, and MoveNet's cut,
/// 11 to 13 % less a request with eight and 32 clients on the GB10, and the palm detector's and the hand landmarks' cuts, 14 to 32 %
/// less with eight and 32 clients on the GB10 (the hand's with the byte input); AMD since 2026-11-30, a batch of the seats' dispatches side by side, 16 to 26 % less
/// a request on the three YOLO graphs, and since 2026-12-01 on MoveNet's cut, 16 to 19 % less a request with eight and 32
/// clients, and on the palm detector's and the hand landmarks' cuts, with the byte input, 17 to 29 % less with eight and 32 clients
/// and 6 to 16 % to one, and nothing or a loss on the others, whose dispatches are the card's whole width or too short to share it; the Apple GPU since 2026-11-30, a step's dispatches of
/// the seats side by side in one command buffer, on its five detectors of one frame size, and since 2026-12-01 on
/// HSEmotion, 35 to 44 % less a request with eight and 32 clients and nothing to one; with sixteen body readers since
/// 2026-12-01, eight seats and a call of eight on YOLOX-tiny (3 to 3.5 % less a request with 32 clients), the face graph
/// (4 % with eight, 2 % with 32) and HSEmotion (16 % with eight, 7 % with 32), where YuNet was slower and SCRFD and the
/// pose graph within 1 % either way); the palm detector's and the hand landmarks' cuts with eight seats since 2026-12-01
/// (against one: 31 to 33 % less a request with eight clients, 50 to 58 % with 32; against four: up to 6 % with 32). The CPU
/// backend runs a call's requests one after another, so seats beyond one buy nothing there and are
/// not taken; the PP-OCR detector keeps one seat on the Apple GPU, where four of its seats do not fit
/// the graph account beside the other models. The recognition
/// family, whose lines are many small requests where the per-call host overhead dominates, is given a
/// call of eight everywhere and eight seats on NVIDIA. What a seat or a wider call costs is whatever
/// the backend's load charges the graph account (`tenta graph ... charged=`); no figure is kept here.
fn family_of(what: Recognised, realization: &str) -> (u32, u32) {
    match what {
        Recognised::Recognizer { .. } if realization == NVIDIA_REALIZATION_ID => (8, 8),
        Recognised::Recognizer { .. } => (1, 8),
        Recognised::Detector(served) => OVERLAPPED_DETECTORS
            .iter()
            .find(|(backend, _, names)| {
                *backend == realization && names.contains(&served.profile.name)
            })
            .map_or((1, 1), |(_, width, _)| (*width, *width)),
        Recognised::Raw(_) => (1, 1),
    }
}

/// **The detectors a backend loads with several seats and a call as wide**, by the backend's own
/// measurement: `(realization, seats and requests a call, profile names)`, a row a width. A backend
/// that is not here, and a detector no row of its names, keep one seat and a call of one.
const OVERLAPPED_DETECTORS: [(&str, u32, &[&str]); 4] = [
    (
        NVIDIA_REALIZATION_ID,
        4,
        &[
            "ppocr-det-v1",
            "yolox-v1",
            "yunet-v1",
            "yolo-pose-v1",
            "yolo-face-v1",
            "movenet-v1",
            "mediapipe-palm-v1",
            "mediapipe-hand-v1",
        ],
    ),
    (
        AMD_REALIZATION_ID,
        4,
        &[
            "yolox-v1",
            "yolo-pose-v1",
            "yolo-face-v1",
            "hsemotion-v1",
            "movenet-v1",
            "mediapipe-palm-v1",
            "mediapipe-hand-v1",
        ],
    ),
    (
        APPLE_GPU_REALIZATION_ID,
        4,
        &["yunet-v1", "scrfd-v1", "yolo-pose-v1"],
    ),
    (
        APPLE_GPU_REALIZATION_ID,
        8,
        &[
            "yolox-v1",
            "yolo-face-v1",
            "hsemotion-v1",
            "mediapipe-palm-v1",
            "mediapipe-hand-v1",
        ],
    ),
];

/// The bindings of a load of a file `profile` serves: its row of [`PROFILE_SYMBOLS`], none where it has no row.
fn profile_bindings(profile: &Profile) -> Vec<(String, u64)> {
    PROFILE_SYMBOLS
        .iter()
        .find(|(name, _)| *name == profile.name)
        .map(|(_, symbols)| {
            symbols
                .iter()
                .map(|(symbol, extent)| {
                    (
                        (*symbol).to_owned(),
                        extent.unwrap_or(u64::from(profile.fit.side)),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

/// **The longest body `/v1/vision/detect` admits**: the largest image file and a bounded
/// `multipart/form-data` envelope around it (64 KiB: the boundaries, the part headers, the model
/// name and the two threshold fields).
pub const VISION_BODY_BOUND: u64 = IMAGE_LIMITS.max_encoded_bytes + (64 << 10);

/// **A profiled graph's worst task request beside its tensor run** (S4d step 4): the body, the
/// largest decode and input half `image-decode` v1 admits for the profile (a fused JPEG decode or
/// a whole PNG decode, TF-P02-080 slice D) and its output half. Summed as if all were alive at
/// once. `None` on overflow.
#[must_use]
pub fn vision_worst_bytes(profile: &Profile) -> Option<u64> {
    VISION_BODY_BOUND
        .checked_add(IMAGE_LIMITS.worst_input_demand(profile))?
        .checked_add(profile.answer_demand())
}

/// **Starts the process-wide CPU worker pool and charges it once to the graph account**
/// (TF-P02-080 slice C; PM decision 2026-10-13). The JPEG decoder (`/v1/vision/detect`,
/// `run --image`) and the CPU graph executor (TF-P02-092 CG2) lease from one pool per process,
/// whose worker stacks and slot table are held for the process's life. It is the process's
/// memory, not a load's or a backend's, so its owner charges it exactly once: a graph process has
/// one device and one account (S4d E1), which already funds the decode's transients, and the pool
/// is charged there as held memory before the first load, with no run headroom of its own. Started
/// here rather than by the first large image or the first graph run, so the charge precedes every
/// request and the threads' start-up is no request's latency. Answers the pool (for its counters)
/// and the charge, which the caller refunds when it closes.
///
/// # Errors
/// The account's refusal when the pool's bytes do not fit (the pool exists by then; the caller
/// refuses to serve).
pub fn charge_worker_pool(
    account: &GraphCharges,
) -> Result<(&'static tenta_cpu_simd::WorkerPool, GraphCharge), HostTierRefusal> {
    let pool = tenta_cpu_simd::WorkerPool::global();
    let charge = account.check_and_charge(pool.held_bytes() as u64, 0)?;
    Ok((pool, charge))
}

/// **The processor declaration a deployment pins for a graph** (S4c2a, S4d step 4): `none` for a
/// raw graph; for a profiled one, `image-decode` v1, its limits and the profile's name and stage
/// versions, so a changed decoder, limit or stage is a changed processors pin.
#[must_use]
pub fn processor_declaration(profile: Option<&Profile>) -> String {
    match profile {
        None => "tenta-graph-processors/1 none".to_owned(),
        Some(profile) => format!(
            "tenta-graph-processors/1 {} max-encoded={} max-side={} max-pixels={} \
             max-jpeg-scans={} max-jpeg-metadata-segments={} {} {}",
            tenta_tensor_processors::IMAGE_DECODE,
            IMAGE_LIMITS.max_encoded_bytes,
            IMAGE_LIMITS.max_side,
            IMAGE_LIMITS.max_pixels,
            tenta_tensor_processors::MAX_JPEG_SCANS,
            tenta_tensor_processors::MAX_JPEG_METADATA_SEGMENTS,
            profile.name,
            profile.stages.join(" ")
        ),
    }
}

/// The profile `profile` (the one that serves the loaded file, read once at the load's start), checked against the head's
/// output ports with the document's own output names; `None` for a file no profile serves.
fn bound_profile(
    profile: Option<&'static Profile>,
    document: &tenta_model_formats::onnx::ModelDocument<'_>,
    head: &OnnxGraphHead,
) -> Result<Option<&'static Profile>, GraphSessionRefusal> {
    let Some(profile) = profile else {
        return Ok(None);
    };
    let names = document.graph().outputs();
    if names.len() != head.outputs.len() {
        return Err(GraphSessionRefusal::Profile(
            TensorProcessorRefusal::ProfilePorts {
                port: profile.ports.len(),
                mismatch: PortMismatch::Count,
            },
        ));
    }
    let ports: Vec<GraphPort<'_>> = names
        .iter()
        .zip(&head.outputs)
        .map(|(name, (row, _))| GraphPort {
            name: name.name(),
            element: if row.dtype == tenta_device::plugin::graph::GRAPH_DTYPE_F32 {
                PortElement::F32
            } else {
                PortElement::Other
            },
            dims: row.max.get(..row.rank as usize).unwrap_or_default(),
        })
        .collect();
    profile
        .check_ports(&ports)
        .map_err(GraphSessionRefusal::Profile)?;
    Ok(Some(profile))
}

/// **The largest request frame a graph admits, named with a `name_len`-byte name** (S4d E4,
/// ADR-0047 §2): its prefix, one descriptor per input port and every input at its port's maximum
/// extents. `/v1/tensors` refuses a longer `Content-Length` for the model before the rest of the
/// body is read. `None` on overflow, a port without a width or more than 32 inputs.
#[must_use]
pub fn frame_body_bound(name_len: usize, inputs: &[GraphPortRepr]) -> Option<u64> {
    let mut payloads = [0_u64; MAX_TENSORS];
    for (slot, port) in payloads.iter_mut().zip(inputs) {
        *slot = port
            .max
            .iter()
            .take(port.rank as usize)
            .try_fold(onnx_graph_dtype_width(port.dtype)?, |bytes, extent| {
                bytes.checked_mul(*extent)
            })?;
    }
    if inputs.len() > MAX_TENSORS {
        return None;
    }
    canonical_frame_bound(name_len, payloads.get(..inputs.len())?.iter().copied())
}

/// **The most protobuf fields one construction may read** (S4d construction review): 128 Ki, twice
/// the largest structure measured among the inventory's real models (62,260 fields, Piper
/// `pl_PL-jarvis`). A document whose pre-scan counts more is refused before anything is reserved
/// or allocated. Raising it is a later PM decision.
pub const CONSTRUCTION_FIELD_ALLOWANCE: u64 = 128 * 1024;

/// The fixed part of a construction's reservation: 1 MiB.
pub const CONSTRUCTION_BASE_BYTES: u64 = 1 << 20;

/// The host bytes one funded field may grow to across B1–B3 and the host steps after them:
/// 1 KiB, 3.8 times the worst measured (271 B per field above the 1 MiB base, over the 798
/// committed source documents and 22 real models in
/// `evidence/TF-P02-080/s4d-design-20261009/implementation.md`, part C).
pub const CONSTRUCTION_BYTES_PER_FIELD: u64 = 1024;

/// **What a document is funded for** (S4d construction review, rounds 2 and 3), scanned before
/// anything is allocated by [`scan_onnx_wire`]: the wire fields the reader charges — walking only
/// the fields the reader itself reads as messages, so payload and string bytes are one field
/// however they parse — and the values B1–B3 may materialize. The scan is never below the reader
/// on any of the 820 measured documents, and the reader is then held to its `fields` as its limit,
/// so a scan that ever counted fewer would refuse the load rather than overrun its reservation.
#[must_use]
pub fn construction_scan(document: &[u8]) -> OnnxWireScan {
    scan_onnx_wire(document, ProtoLimits::default().depth)
}

/// **The limits a load's construction runs under** (S4d construction review). B1–B3 borrow every
/// raw and external weight from the document; what grows with the input is structure and the
/// payload bytes they materialize. Each is limited where it is counted, and refuses before the
/// allocation it guards:
///
/// - the reader's wire fields: `fields` (the pre-scan's count);
/// - the construction budget's objects `4 F + 4096`, text bytes `64 F + 64 Ki` and shape slots
///   `2 F + 4096`;
/// - the head: `128 F + 64 Ki` bytes (never above the grammar's cap);
/// - materialized payload bytes: `materialized`, the bound
///   [`onnx_materialization_bound`] derives from the pre-scan.
///
/// The ratios are those of the measured inventory with room (worst measured per read field:
/// objects 1.8, text 28, slots 0.6, head 47 bytes); the construction budget's work is not memory
/// and keeps its own limit.
#[must_use]
pub const fn construction_allowance(fields: u64, materialized: u64) -> OnnxGraphAllowance {
    OnnxGraphAllowance {
        fields,
        construction: ConstructionCharge {
            objects: fields.saturating_mul(4).saturating_add(4096),
            text_bytes: fields.saturating_mul(64).saturating_add(64 << 10),
            work: tenta_graph::ConstructionBudget::DEFAULT_LIMITS.work,
            shape_slots: fields.saturating_mul(2).saturating_add(4096),
        },
        head_bytes: fields.saturating_mul(128).saturating_add(64 << 10),
        materialized_bytes: materialized,
    }
}

/// **A load's construction reservation** for `fields` funded fields and `materialized` payload
/// bytes (S4d construction review): taken before B1–B3 allocate and held until the construction
/// is dropped, or retained with a failure that keeps it.
///
/// `CONSTRUCTION_BASE_BYTES + CONSTRUCTION_BYTES_PER_FIELD × fields + materialized`. The last
/// term funds the payload bytes B1–B3 hold materialized (enforced to the byte by the
/// materialization cap); the field term funds the structure — the reader's fields and documents,
/// the construction's objects, names and shape slots, the head with its check copy and its host
/// decode — whose every input-scaling count is limited in proportion to `fields`. The weights and
/// the head are borrowed from the construction by the host steps after it, not copied. The
/// per-field cost is measured, not derived: the controls
/// `a_load_never_allocates_beyond_its_reservations` and
/// `real_models_construct_within_their_reservation` hold it to every committed and inventoried
/// document.
#[must_use]
pub const fn construction_bytes(fields: u64, materialized: u64) -> u64 {
    CONSTRUCTION_BASE_BYTES
        .saturating_add(CONSTRUCTION_BYTES_PER_FIELD.saturating_mul(fields))
        .saturating_add(materialized)
}

/// [`construction_bytes`] for `document`'s own pre-scan: what [`GraphSession::load_onnx`]
/// reserves for it.
#[must_use]
pub fn construction_transient_bytes(document: &[u8]) -> u64 {
    let scan = construction_scan(document);
    construction_bytes(scan.fields, onnx_materialization_bound(&scan))
}

/// What an answer owns after its run: the written bytes, the answered extents and one entry per
/// output. The run's reservation shrinks to this once its staging is dropped.
#[must_use]
pub fn answer_transient_bytes(outputs: &[HostTensor]) -> u64 {
    outputs.iter().fold(
        (outputs.len() as u64).saturating_mul(std::mem::size_of::<HostTensor>() as u64),
        |total, tensor| {
            total
                .saturating_add(tensor.bytes.len() as u64)
                .saturating_add((tensor.dims.len() as u64).saturating_mul(8))
        },
    )
}

/// **The host bytes of a two-tier graph load** (S6-3, S6-AMD-2): the pinned staging of the fused
/// dispatch list and the geometry blocks the backend builds on the host, where the backend kind
/// stages them there ([`tenta_schedule::graph::backend_stages_ports_on_the_host`]; NVIDIA does not),
/// and the backend kind's queue constant ([`tenta_schedule::graph::backend_queue_host_bytes`]; no
/// ABI field carries either). This is
/// what the load reserves; on a backend that shares its queue a load that joins a held one is then
/// charged without the queue ([`GraphCharges::hold_queue`]). `None` on overflow.
fn two_tier_host_bytes(
    program: &tenta_schedule::graph::GraphProgram,
    seats: u32,
    backend_id: &str,
) -> Option<u64> {
    use tenta_schedule::graph as sg;
    let staging = if sg::backend_stages_ports_on_the_host(backend_id) {
        sg::program_host_staging_bytes(program, seats, true)?
            .checked_add(sg::program_geometry_bytes(program, true)?)?
    } else {
        0
    };
    staging.checked_add(sg::backend_queue_host_bytes(backend_id))
}

/// **The shared queue a two-tier load of `backend` holds, and its host bytes**: `Some` for a
/// backend whose graph loads of one security envelope share one queue
/// ([`tenta_schedule::graph::backend_queue_shared_per_envelope`]: AMD), keyed by the envelope; `None`
/// for a backend whose loads each own theirs (or have none), which keep the figure in every charge.
fn shared_queue_of(
    backend_id: &str,
    security: SecurityEnvelope,
) -> Option<(crate::graph_charges::SharedQueueKey, u64)> {
    use tenta_schedule::graph as sg;
    sg::backend_queue_shared_per_envelope(backend_id).then(|| {
        (
            crate::graph_charges::SharedQueueKey {
                security_context: security.security_context,
                tenant: security.tenant,
            },
            sg::backend_queue_host_bytes(backend_id),
        )
    })
}

impl<'t> GraphSession<'t> {
    /// A session over an opened device. `backend` is the plugin's registration id (`cpu`,
    /// `amd-gfx1201`, `apple-gpu`; contract 2.3); `charges` is the device's one host account.
    ///
    /// # Errors
    /// A backend id that is not one, or a registry that cannot register the ten entries.
    pub fn open(
        execution: &'t ExecutionFront,
        port: &'t ModelPort,
        device: &'t DeviceFront,
        security: SecurityEnvelope,
        backend: &str,
        charges: Arc<GraphCharges>,
    ) -> Result<Self, GraphSessionRefusal> {
        let backend = BackendId::new(backend).map_err(|_| GraphSessionRefusal::NoRealization {
            operation: String::new(),
            backend: backend.to_owned(),
        })?;
        let mut registry = IrRegistry::with_standard_formats()
            .map_err(|_| GraphSessionRefusal::Request("registry"))?;
        register_onnx_entries(&mut registry)
            .map_err(|_| GraphSessionRefusal::Request("registry"))?;
        Ok(Self {
            execution,
            port,
            device,
            security,
            backend,
            registry,
            charges,
            in_flight: None,
            loading_profile: None,
            precision: Vec::new(),
            #[cfg(feature = "fixture")]
            panic_after: None,
        })
    }

    /// The compute-precision plan (ABI 22) every graph this session loads from now on requests of a backend that
    /// declares the group: the formats its convolutions multiply their operands in. The backend's answers are kept with
    /// the loaded graph ([`LoadedGraph::precision`]).
    pub fn set_precision_plan(&mut self, plan: Vec<tenta_device::plugin::repr::PrecisionRoleRepr>) {
        self.precision = plan;
    }

    /// Whether every head operation is a registered entry the backend realizes (contract 2.3).
    fn check_realizations(&self, head: &OnnxGraphHead) -> Result<(), GraphSessionRefusal> {
        let profile = head_profile_version(head);
        for operation in &head.operations {
            let realized = head_operation_entry(
                profile,
                &operation.name,
                operation.version,
                &operation.schema,
            )
            .and_then(|entry| onnx_operation_id(entry).ok())
            .and_then(|id| self.registry.resolve_operation(&id).ok())
            .is_some_and(|semantics| semantics.has_realization_for(&self.backend));
            if operation.namespace != "onnx" || !realized {
                return Err(GraphSessionRefusal::NoRealization {
                    operation: format!(
                        "{}/{}/{}",
                        operation.namespace, operation.name, operation.version
                    ),
                    backend: self.backend.as_str().to_owned(),
                });
            }
        }
        Ok(())
    }

    /// Loads an ONNX file through B1–B3 and onto the backend (contract §10 step 2).
    ///
    /// # Errors
    /// The first refusal, with everything the load kept.
    pub fn load_onnx<'b, B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        bytes: &'b [u8],
        bindings: Vec<(String, u64)>,
        seats: u32,
        max_requests: u32,
    ) -> Result<LoadedGraph, Box<GraphLoadFailure<'b, 't>>> {
        self.load_onnx_beside(source, bytes, bindings, seats, max_requests, &[])
    }

    /// [`Self::load_onnx`] beside the graphs already loaded on this device (ABI 39): when one of
    /// `beside` has the same span root hash as this file's manifest, the plugin declares
    /// `shared-graph-weights` and the donor was charged by this session's account, the load calls
    /// `share_graph_weights` between its begin and its first chunk, writes no chunk, and the
    /// account charges the span once. Every other case loads as [`Self::load_onnx`] does.
    ///
    /// # Errors
    /// The first refusal, with everything the load kept.
    pub fn load_onnx_beside<'b, B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        bytes: &'b [u8],
        bindings: Vec<(String, u64)>,
        seats: u32,
        max_requests: u32,
        beside: &[&LoadedGraph],
    ) -> Result<LoadedGraph, Box<GraphLoadFailure<'b, 't>>> {
        // The construction's fields and materializable values, scanned without allocating; past the
        // field cap the load is refused as the reader would refuse it, before anything is reserved
        // (S4d construction review).
        let scan = construction_scan(bytes);
        let (fields, materialized) = (scan.fields, onnx_materialization_bound(&scan));
        if fields > CONSTRUCTION_FIELD_ALLOWANCE {
            return Err(Box::new(GraphLoadFailure {
                port: self.port,
                construction: None,
                steps: Vec::new(),
                cause: GraphSessionRefusal::Prepare(OnnxGraphPrepareRefusal::Read(
                    OnnxError::Wire(ProtoError::Limit("fields")),
                )),
                second: None,
                held: None,
                panic: None,
                released_for_room: None,
                funding: None,
            }));
        }
        // The construction's memory is reserved before the first byte of it is allocated (S4d
        // review finding 2), and held until the construction is dropped: by this function on
        // success, or by the failure that keeps it.
        let funding = match self
            .charges
            .reserve_transient(construction_bytes(fields, materialized))
        {
            Ok(funding) => funding,
            Err(refusal) => {
                return Err(Box::new(GraphLoadFailure {
                    port: self.port,
                    construction: None,
                    steps: Vec::new(),
                    cause: GraphSessionRefusal::account(refusal),
                    second: None,
                    held: None,
                    panic: None,
                    released_for_room: None,
                    funding: None,
                }));
            }
        };
        // What the file is, read once from its structure within the construction's reservation (the read is dropped before
        // the construction is built): the profile its bindings and its answer come from.
        // A read past its bound is a graph no profile serves here, judged by the construction under its own funding: every file a
        // host serves was read by `graph_file` first, which refuses it by name.
        let served = match recognised_within(bytes, recognition_bytes(fields, materialized)) {
            Ok(Recognised::Detector(served)) => Some(served.profile),
            Ok(Recognised::Recognizer { .. } | Recognised::Raw(_)) | Err(_) => None,
        };
        let bindings = match served {
            Some(profile) if bindings.is_empty() => profile_bindings(profile),
            _ => bindings,
        };
        let mut steps = Vec::new();
        let allowance = construction_allowance(fields, materialized);
        let mut construction = match prepare_onnx_graph(bytes, bindings, &allowance) {
            Ok(construction) => Box::new(construction),
            Err(refusal) => {
                // Nothing of the construction is kept: the reservation is given back here.
                drop(funding);
                return Err(Box::new(GraphLoadFailure {
                    port: self.port,
                    construction: None,
                    steps,
                    cause: GraphSessionRefusal::Prepare(refusal),
                    second: None,
                    held: None,
                    panic: None,
                    released_for_room: None,
                    funding: None,
                }));
            }
        };
        steps.push(GraphStep::Prepare);
        let fail = |construction, steps, cause, funding| {
            Box::new(GraphLoadFailure {
                port: self.port,
                construction: Some(construction),
                steps,
                cause,
                second: None,
                held: None,
                panic: None,
                released_for_room: None,
                funding: Some(funding),
            })
        };
        if let Err(stop) = build_onnx_graph(&mut construction) {
            return Err(fail(
                construction,
                steps,
                GraphSessionRefusal::Build(stop),
                funding,
            )
            .retain_custody());
        }
        steps.push(GraphStep::Build);
        // The host steps after B1–B3 (contract §12): a panic among them is caught into the
        // failure's panic slot, with the construction kept.
        let host_steps = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || -> Result<_, GraphSessionRefusal> {
                self.hook(GraphStep::Build);
                // The head is decoded from the construction's own bytes; nothing is copied.
                let head = {
                    let Some(artifact) = construction.result() else {
                        return Err(GraphSessionRefusal::Request("no head"));
                    };
                    self.decode(artifact.head())?
                };
                self.check_realizations(&head)?;
                // The file's processor profile, by its structure, checked against the head's output
                // ports before any plugin word (decision S4-17, S4d step 4).
                let profile = bound_profile(served, construction.source().document(), &head)?;
                // Charge table §2: `ResolveRealization` per head operation, `PlanLoad` once.
                let before = tenta_graph::ConstructionCharges::usage(construction.body().charges());
                let backend_len = self.backend.as_str().len() as u64;
                for (index, operation) in head.operations.iter().enumerate() {
                    let q = (operation.namespace.len() + operation.name.len()) as u64 + backend_len;
                    let site = ConstructionChargeSite::new(
                        ConstructionPhase::GraphLoad,
                        ConstructionChargeEvent::ResolveRealization,
                        index as u64,
                    );
                    let request = ConstructionChargeRequest::Units(ConstructionCharge {
                        objects: 2,
                        text_bytes: q,
                        work: 1,
                        shape_slots: 0,
                    });
                    construction
                        .charge_after_build(site, request)
                        .map_err(GraphSessionRefusal::Charge)?;
                }
                let ports = (head.inputs.len() + head.outputs.len()) as u64;
                let site = ConstructionChargeSite::new(
                    ConstructionPhase::GraphLoad,
                    ConstructionChargeEvent::PlanLoad,
                    0,
                );
                let request = ConstructionChargeRequest::Units(ConstructionCharge {
                    objects: 2,
                    text_bytes: 0,
                    work: 1 + ports,
                    shape_slots: 0,
                });
                construction
                    .charge_after_build(site, request)
                    .map_err(GraphSessionRefusal::Charge)?;
                steps.push(GraphStep::Registry);
                let after = tenta_graph::ConstructionCharges::usage(construction.body().charges());
                let charged = ConstructionCharge {
                    objects: after.objects.saturating_sub(before.objects),
                    text_bytes: after.text_bytes.saturating_sub(before.text_bytes),
                    work: after.work.saturating_sub(before.work),
                    shape_slots: after.shape_slots.saturating_sub(before.shape_slots),
                };
                let last = construction.body().progress();
                Ok((head, charged, last, profile))
            },
        ));
        let (head, charged, last, profile) = match host_steps {
            Ok(Ok(prepared)) => prepared,
            Ok(Err(cause)) => {
                return Err(fail(construction, steps, cause, funding).retain_custody());
            }
            Err(payload) => {
                let after = steps.last().copied();
                let mut failure = fail(
                    construction,
                    steps,
                    GraphSessionRefusal::Panicked { after },
                    funding,
                );
                failure.panic = Some(HostPanic::new(payload));
                return Err(failure.retain_custody());
            }
        };
        // **The seats and the call width are upper bounds** (G1): a call over `n` requests must keep
        // the plan's work, `n` times a request's, within `GRAPH_WORK_CAP` (rule P2, contract 5.3), so the
        // load asks for the most that the admission result allows of what the caller wanted.
        let (seats, max_requests) =
            admitted_width(&head, seats, max_requests, self.backend.as_str());
        // The plugin steps write the head and the weights from the construction's own bytes (S4d
        // construction review): the weights are borrowed from the document or materialized once
        // by B3, never copied again here.
        let loaded = match construction.result() {
            Some(artifact) => {
                let weights: Vec<&[u8]> = artifact.weights().iter().map(AsRef::as_ref).collect();
                self.loading_profile = profile;
                self.guarded_load(
                    source,
                    artifact.head(),
                    &head,
                    &weights,
                    seats,
                    max_requests,
                    beside,
                    &mut steps,
                )
            }
            None => Err(Box::new((
                GraphSessionRefusal::Request("no head"),
                None,
                None,
            ))),
        };
        self.loading_profile = None;
        match loaded {
            Ok(mut graph) => {
                graph.graph_load = Some((charged, last));
                Ok(graph)
            }
            Err(stop) => {
                let (cause, second, panic) = *stop;
                Err(Box::new(GraphLoadFailure {
                    port: self.port,
                    construction: Some(construction),
                    steps,
                    cause,
                    second,
                    held: self.in_flight.take(),
                    panic,
                    released_for_room: None,
                    funding: Some(funding),
                })
                .retain_custody())
            }
        }
    }

    /// Loads a head and its weights directly, B1–B3 skipped (control C5: oracle-built heads, the
    /// integer realizations among them). The registry check still runs.
    ///
    /// # Errors
    /// The first refusal, with the steps the load completed.
    pub fn load_head<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        head_bytes: &[u8],
        weights: &[&[u8]],
        seats: u32,
        max_requests: u32,
    ) -> Result<LoadedGraph, Box<GraphLoadFailure<'static, 't>>> {
        self.load_head_beside(source, head_bytes, weights, seats, max_requests, &[])
    }

    /// [`Self::load_head`] beside the graphs already loaded on this device; see
    /// [`Self::load_onnx_beside`].
    ///
    /// # Errors
    /// The first refusal, with the steps the load completed.
    pub fn load_head_beside<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        head_bytes: &[u8],
        weights: &[&[u8]],
        seats: u32,
        max_requests: u32,
        beside: &[&LoadedGraph],
    ) -> Result<LoadedGraph, Box<GraphLoadFailure<'static, 't>>> {
        let mut steps = Vec::new();
        let failed = |steps, cause, second, held, panic| {
            Box::new(GraphLoadFailure {
                port: self.port,
                construction: None,
                steps,
                cause,
                second,
                held,
                panic,
                released_for_room: None,
                funding: None,
            })
        };
        let host_steps = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let head = self.decode(head_bytes)?;
            self.check_realizations(&head)?;
            Ok(head)
        }));
        let head = match host_steps {
            Ok(Ok(head)) => head,
            Ok(Err(cause)) => return Err(failed(Vec::new(), cause, None, None, None)),
            Err(payload) => {
                return Err(failed(
                    Vec::new(),
                    GraphSessionRefusal::Panicked { after: None },
                    None,
                    None,
                    Some(HostPanic::new(payload)),
                ));
            }
        };
        steps.push(GraphStep::Registry);
        match self.guarded_load(
            source,
            head_bytes,
            &head,
            weights,
            seats,
            max_requests,
            beside,
            &mut steps,
        ) {
            Ok(graph) => Ok(graph),
            Err(stop) => {
                let (cause, second, panic) = *stop;
                let held = self.in_flight.take();
                Err(failed(steps, cause, second, held, panic))
            }
        }
    }

    /// The plugin steps of a load with a panic caught (contract §12): a panic keeps its payload,
    /// and the handles minted before it stay with the session (`in_flight`).
    #[allow(clippy::too_many_arguments)]
    fn guarded_load<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        head_bytes: &[u8],
        head: &OnnxGraphHead,
        weights: &[&[u8]],
        seats: u32,
        max_requests: u32,
        beside: &[&LoadedGraph],
        steps: &mut Vec<GraphStep>,
    ) -> Result<LoadedGraph, GuardedStop> {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.load_parsed(
                source,
                head_bytes,
                head,
                weights,
                seats,
                max_requests,
                beside,
                steps,
            )
        }));
        match outcome {
            Ok(Ok(graph)) => Ok(graph),
            Ok(Err(stop)) => {
                let (cause, second) = *stop;
                Err(Box::new((cause, second, None)))
            }
            Err(payload) => Err(Box::new((
                GraphSessionRefusal::Panicked {
                    after: steps.last().copied(),
                },
                None,
                Some(HostPanic::new(payload)),
            ))),
        }
    }

    /// Decodes a head under the profile its schema-table hash names: version 1 first (every head written before version 2
    /// decodes there and only there), then version 2. The first refusal is the one reported.
    fn decode(&self, head_bytes: &[u8]) -> Result<OnnxGraphHead, GraphSessionRefusal> {
        let mut first = None;
        for version in tenta_schedule::graph::ONNX_PROFILE_VERSIONS {
            let (descriptor, _) = profile_for(version)?;
            match decode_onnx_graph_head(head_bytes, &descriptor, &OnnxGraphParseLimits::FIXED) {
                Ok((head, _)) => return Ok(head),
                Err(refusal) => {
                    first.get_or_insert_with(|| GraphSessionRefusal::Head(refusal.to_string()));
                }
            }
        }
        Err(first.unwrap_or(GraphSessionRefusal::Request("profile version")))
    }

    #[allow(clippy::too_many_arguments)]
    fn load_parsed<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        head_bytes: &[u8],
        head: &OnnxGraphHead,
        weights: &[&[u8]],
        seats: u32,
        max_requests: u32,
        beside: &[&LoadedGraph],
        steps: &mut Vec<GraphStep>,
    ) -> Result<LoadedGraph, LoadStop> {
        let plugin =
            |step, refusal| Box::new((GraphSessionRefusal::Plugin { step, refusal }, None));
        let port = self.port;
        let (_, profile_repr) =
            profile_for(head_profile_version(head)).map_err(|e| Box::new((e, None)))?;
        // Group 13's row: every manifest encoding must be advertised.
        let call = port
            .try_begin_call(ModelOperation::GetModelLoadCapability)
            .map_err(|refusal| plugin(GraphStep::Capability, refusal))?;
        let ModelCall::GetModelLoadCapability(call) = call else {
            return Err(Box::new((
                GraphSessionRefusal::Request("capability operation"),
                None,
            )));
        };
        let mut prepared = call
            .prepare(source, self.security, self.device, profile_repr)
            .map_err(|refusal| plugin(GraphStep::Capability, refusal))?;
        prepared
            .check_authenticated_owner()
            .map_err(|refusal| plugin(GraphStep::Capability, refusal))?;
        let capability = prepared.dispatch().settle_with(|answer| {
            answer.map_err(|refusal| plugin(GraphStep::Capability, refusal))
        })?;
        let manifest = ExecutionManifest::decode(&head.manifest)
            .map_err(|_| Box::new((GraphSessionRefusal::Request("manifest"), None)))?;
        for tensor in &manifest.tensors {
            if !capability.advertises(tensor.encoding) {
                return Err(Box::new((
                    GraphSessionRefusal::Encoding {
                        encoding: tensor.encoding,
                    },
                    None,
                )));
            }
        }
        steps.push(GraphStep::Capability);
        // The host tier before the call: the document, the charged span, the staging.
        let report = self
            .execution
            .placement_capabilities(self.device)
            .map_err(|refusal| plugin(GraphStep::HostTier, refusal))?;
        let page = report.allocation_granule.max(1);
        let span = manifest.spans.first().map_or(0, |span| span.length);
        let charged_span = round_up(span, page)
            .ok_or_else(|| Box::new((GraphSessionRefusal::Request("span"), None)))?;
        // The transport staging is reserved for the whole load (S4-4 revision 4) when there is a
        // transport: through a worker, the bridge's larger frame of the load — the begin frame
        // with the head and the port rows, or the largest weights write — as `tenta-device`
        // computes it (S4d E2). In process the load writes from borrowed bytes and stages nothing
        // (S4d review finding 6). The guard gives it back when the load returns.
        let largest_chunk = weights
            .iter()
            .map(|bytes| (bytes.len() as u64).min(MAX_WRITE_BYTES))
            .max()
            .unwrap_or(0);
        let staging = graph_load_host_staging(
            self.execution.hosting(),
            head_bytes.len() as u64,
            (head.inputs.len() + head.outputs.len()) as u64,
            largest_chunk,
        )
        .ok_or_else(|| Box::new((GraphSessionRefusal::Request("staging overflows"), None)))?;
        let _load_transient = self
            .charges
            .reserve_transient(staging)
            .map_err(|refusal| Box::new((GraphSessionRefusal::account(refusal), None)))?;
        // **A two-tier device's pinned host staging** (TF-P02-080 S6 packet §8 rule 3, decision
        // S6-3): the backend stages a seat's inputs, outputs and the batch's kernel arguments in
        // host memory the device reads, which no ABI field reports. The host computes it from the
        // head with the shared admission, plan and fused rewrite — the backend allocates the same
        // figure by the same function — and reserves it here, before `begin_graph_load`; the
        // recheck converts the reservation into the load's held host charge. Admission refuses an
        // integer value or weight here, before `begin_graph_load` (decision S6-5).
        // begin_graph_load with the head's port rows, byte for byte.
        let inputs: Vec<GraphPortRepr> = head.inputs.iter().map(port_repr).collect();
        let outputs: Vec<GraphPortRepr> =
            head.outputs.iter().map(|(row, _)| port_repr(row)).collect();
        if inputs
            .iter()
            .chain(&outputs)
            .any(|port| onnx_graph_dtype_width(port.dtype).is_none())
        {
            return Err(Box::new((
                GraphSessionRefusal::Request("a port dtype without a width"),
                None,
            )));
        }
        // **The output storage the graph keeps for its next runs** ([`KeptOutputs`]): its seats of output sets at most, host
        // memory held as long as the load, so priced once here with the load's host part. Only a graph whose outputs the host's
        // own output half reads and gives back keeps any: one with a detection profile. Any other keeps none and is charged
        // nothing for it.
        let kept_sets = if self.loading_profile.is_some() {
            seats
        } else {
            0
        };
        let (kept, kept_bytes) = output_capacities(&outputs)
            .and_then(|capacities| KeptOutputs::for_ports(&capacities, kept_sets))
            .ok_or_else(|| {
                Box::new((
                    GraphSessionRefusal::Request("kept output storage overflows"),
                    None,
                ))
            })?;
        let mut pinned_staging = if self.charges.is_two_tier() {
            let version = head_profile_version(head);
            let program = tenta_schedule::graph::admit(
                version,
                head,
                &tenta_schedule::graph::backend_realizations(self.backend.as_str()),
                max_requests,
            )
            .map_err(|refusal| Box::new((GraphSessionRefusal::Admission(refusal), None)))?;
            // A backend whose table takes a port of bytes runs it folded (ADR-0045 amendment of 2026-11-30,
            // the byte input): a port the planner does not fold is refused here, as that backend refuses it.
            tenta_schedule::byte_input::fold_byte_ports(&program)
                .map_err(|refusal| Box::new((GraphSessionRefusal::Admission(refusal), None)))?;
            // The GPUs run the fused dispatch list (packet §3); the kernarg page counts it. The
            // geometry blocks the backend builds on the host for its gather dispatches before they
            // reach the device (decision (4) of S6-AMD-2) are this side's too, held with the load.
            let pinned = two_tier_host_bytes(&program, seats, self.backend.as_str())
                .ok_or_else(|| {
                    Box::new((
                        GraphSessionRefusal::Request("pinned staging overflows"),
                        None,
                    ))
                })?
                .checked_add(kept_bytes)
                .ok_or_else(|| {
                    Box::new((
                        GraphSessionRefusal::Request("pinned staging overflows"),
                        None,
                    ))
                })?;
            // the kept output storage is host memory too: it joins the pinned staging's reservation and becomes its host part
            Some(
                self.charges
                    .reserve_transient(pinned)
                    .map_err(|refusal| Box::new((GraphSessionRefusal::account(refusal), None)))?,
            )
        } else {
            None
        };
        // The span lives in device memory: on a two-tier account it is checked against the device
        // limit, on a one-tier account against the one room. A load that a donor will lend its span
        // (ABI 39) brings no span of its own: the check asks for none, and if the word does not take,
        // the charge after the begin refuses the full load and aborts it.
        let span_asked = if self
            .share_donor(span_root_of(&manifest).as_ref(), beside)
            .is_some()
        {
            0
        } else {
            charged_span
        };
        self.charges
            .check_tiers(0, span_asked)
            .map_err(|refusal| Box::new((GraphSessionRefusal::account(refusal), None)))?;
        steps.push(GraphStep::HostTier);
        // A profiled graph also keeps its worst task request free: the encoded image, its decode,
        // the profile's input and output halves (S4d step 4). And a receiving server takes a
        // second large body while the first is decoded or run (S4d2, PM decision R2), so one more
        // of this graph's largest route bodies is kept free beside them. Two decodes at once can
        // still contend for the account: that is a refunded `429`, not a capacity refusal.
        let worst_run = worst_run_transient_bytes(self.execution.hosting(), &inputs, &outputs)
            .and_then(|run| match self.loading_profile {
                Some(profile) => run.checked_add(vision_worst_bytes(profile)?),
                None => Some(run),
            })
            .and_then(|run| run.checked_add(largest_route_body(&inputs, self.loading_profile)?))
            .ok_or_else(|| {
                Box::new((GraphSessionRefusal::Request("run demand overflows"), None))
            })?;
        let artifact = onnx_graph_identity(head_bytes)
            .map_err(|_| Box::new((GraphSessionRefusal::Request("identity"), None)))?;
        let identity = hash_repr(&artifact).map_err(|e| Box::new((e, None)))?;
        let signature = graph_signature_hash(&inputs, &outputs);
        let length = head_bytes.len() as u64;
        let snapshot = graph_snapshot_hash(&identity, length, &profile_repr, &signature);
        let snapshot_pin = snapshot
            .to_hash()
            .map_err(|_| Box::new((GraphSessionRefusal::Request("snapshot"), None)))?;
        let load = GraphLoad {
            source_artifact_hash: identity,
            source_artifact_length: length,
            profile: profile_repr,
            signature_hash: signature,
            snapshot_hash: snapshot,
            seats,
            max_requests,
            weights_on_card_kind: tenta_device::plugin::repr::WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            inputs: &inputs,
            outputs: &outputs,
        };
        let call = port
            .try_begin_call(ModelOperation::BeginGraphLoad)
            .map_err(|refusal| plugin(GraphStep::Begin, refusal))?;
        let ModelCall::BeginGraphLoad(call) = call else {
            return Err(Box::new((
                GraphSessionRefusal::Request("begin operation"),
                None,
            )));
        };
        let mut prepared = call
            .prepare(
                source,
                self.security,
                self.device,
                head_bytes,
                identity,
                load,
            )
            .map_err(|refusal| plugin(GraphStep::Begin, refusal))?;
        prepared
            .check_authenticated_owner()
            .map_err(|refusal| plugin(GraphStep::Begin, refusal))?;
        let arena = prepared.dispatch().settle_with(|answer| {
            let answer = answer.map_err(|refusal| plugin(GraphStep::Begin, refusal))?;
            let arena = answer.arena_bytes_per_seat();
            let (load, workspace) = answer.split();
            self.in_flight = Some(HeldLoad {
                load,
                workspace,
                charge: None,
            });
            steps.push(GraphStep::Begin);
            Ok::<_, LoadStop>(arena)
        })?;
        // **The arena the plan placed** (ABI 69, ADR-0013 amendment of 2026-12-02 on the graph arena after the plan): a
        // backend that stores a graph's activations in half under the plan answers a smaller arena than its begin did, and
        // the account below is charged by it, in either direction, and refunds it at the release
        let (precision, planned_arena) = self.request_precision(source, steps)?;
        let arena = planned_arena.unwrap_or(arena);
        // **One weights span for several loads of one graph file** (ABI 39): between the begin and
        // the first chunk, a live graph of this device with an equal span root hash is asked to
        // lend its span. A refusal of the word is not an error: the load streams its chunks and is
        // charged in full, as without the word.
        let span_root = span_root_of(&manifest);
        let donor = match self.share_donor(span_root.as_ref(), beside) {
            Some(donor) => self.share_weights(source, donor, steps)?.then_some(donor),
            None => None,
        };
        let shared = donor.is_some();
        // **The queue's host bytes once per envelope** (TF-P02-082, ADR-0039 amendment of
        // 2026-11-02): a backend that runs every graph load of a security envelope on one queue has
        // them held by the envelope's first live load on this device and joined by the rest. The
        // pinned reservation above counted them for every load (it cannot know, before the charge,
        // whether the queue is still held); the charge below gives them back when it joins.
        let shared_queue = pinned_staging
            .is_some()
            .then(|| shared_queue_of(self.backend.as_str(), self.security))
            .flatten();
        let funding = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.hook(GraphStep::Begin);
            // A sharing load is charged its arenas only: the span is the donor's, charged once.
            let span_here = if shared { 0 } else { charged_span };
            let held = round_up(arena, page)
                .and_then(|a| a.checked_mul(u64::from(seats)))
                .and_then(|a| a.checked_add(span_here))
                .ok_or(GraphSessionRefusal::Request("demand overflows"))?;
            // The load's transients are still reserved, so the account checks
            // `held + transient` here without counting them twice; the headroom is this
            // graph's worst single run, kept free of held bytes (S4d review finding 1). On a
            // two-tier account the arenas and the span are the device part, and the pinned
            // staging reserved before the begin becomes the host part, in one locked step.
            let mut charge = match pinned_staging.take() {
                Some(pinned) => pinned
                    .into_held(held, worst_run)
                    .map_err(|(refusal, _pinned)| GraphSessionRefusal::account(refusal))?,
                // one room: the kept output storage beside the arenas and the span
                None => self
                    .charges
                    .check_and_charge(
                        held.checked_add(kept_bytes)
                            .ok_or(GraphSessionRefusal::Request("demand overflows"))?,
                        worst_run,
                    )
                    .map_err(GraphSessionRefusal::account)?,
            };
            if let Some((key, queue_bytes)) = shared_queue {
                // A charge of this account that holds no queue yet: it cannot be refused.
                let _held = self.charges.hold_queue(&mut charge, key, queue_bytes);
            }
            // The span is counted once: this load allocated it, or joins the donor's.
            let counted = match donor.and_then(|donor| donor.charge.as_ref()) {
                Some(of_donor) => self
                    .charges
                    .span_of(of_donor)
                    .is_some_and(|span| self.charges.join_span(&mut charge, span)),
                None => self
                    .charges
                    .register_span(&mut charge, charged_span)
                    .is_some(),
            };
            if let Some(in_flight) = self.in_flight.as_mut() {
                in_flight.charge = Some(charge);
            }
            if !counted {
                // The donor's span left the account between the check and the charge (it cannot
                // while the donor is borrowed): the load is aborted by the caller of this closure
                // and refunds what it holds.
                return Err(GraphSessionRefusal::Request("span account"));
            }
            steps.push(GraphStep::Recheck);
            self.hook(GraphStep::Recheck);
            Ok::<(), GraphSessionRefusal>(())
        }));
        match funding {
            Ok(Ok(())) => {}
            Ok(Err(cause)) => {
                let second = self.abort_in_flight(source);
                return Err(Box::new((cause, second)));
            }
            Err(payload) => std::panic::resume_unwind(payload),
        }
        // The weights, tensor by tensor, at most 16 MiB a write, each with its tree hash. A load
        // that shares the donor's span needs no chunk: every leaf of its ledger is verified.
        if !shared && let Err(cause) = self.write_weights(source, head, &manifest, weights) {
            let second = self.abort_in_flight(source);
            return Err(Box::new((cause, second)));
        }
        steps.push(GraphStep::Write);
        self.hook(GraphStep::Write);
        let seal = (|| {
            let failed = |refusal| GraphSessionRefusal::Plugin {
                step: GraphStep::Seal,
                refusal,
            };
            let held = self
                .in_flight
                .as_ref()
                .ok_or(GraphSessionRefusal::Request("held load"))?;
            let call = port
                .try_begin_call(ModelOperation::SealModel)
                .map_err(failed)?;
            let ModelCall::SealModel(call) = call else {
                return Err(GraphSessionRefusal::Request("seal operation"));
            };
            let mut prepared = call
                .prepare(source, self.security, &held.load, &held.workspace)
                .map_err(failed)?;
            prepared.check_authenticated_owner().map_err(failed)?;
            prepared.dispatch().settle_with(|answer| {
                let model = answer.map_err(failed)?;
                let held = self
                    .in_flight
                    .take()
                    .ok_or(GraphSessionRefusal::Request("held load"))?;
                steps.push(GraphStep::Seal);
                Ok(LoadedGraph {
                    model,
                    workspace: held.workspace,
                    seats,
                    max_requests,
                    inputs,
                    outputs,
                    arena_bytes_per_seat: arena,
                    charge: held.charge,
                    graph_load: None,
                    workspace_released: false,
                    profile: self.loading_profile,
                    artifact,
                    snapshot: snapshot_pin,
                    span_root,
                    shares_weights: shared,
                    precision,
                    kept: Arc::new(kept),
                    kept_bytes,
                })
            })
        })();
        match seal {
            Ok(graph) => Ok(graph),
            Err(cause) => {
                let second = self.abort_in_flight(source);
                Err(Box::new((cause, second)))
            }
        }
    }

    /// The graph of `beside` this load may share a span with: the same span root hash, charged by
    /// this session's account with a span that is live there, and the plugin declares both
    /// `tensor-graph` and `shared-graph-weights`. `None` loads as before the word.
    fn share_donor<'g>(
        &self,
        root: Option<&ContentHash>,
        beside: &[&'g LoadedGraph],
    ) -> Option<&'g LoadedGraph> {
        let root = root?;
        if beside.is_empty() || !self.declares_sharing() {
            return None;
        }
        beside.iter().copied().find(|donor| {
            donor.span_root.as_ref() == Some(root)
                && donor
                    .charge
                    .as_ref()
                    .and_then(|charge| self.charges.span_of(charge))
                    .is_some()
        })
    }

    /// **Whether the device keeps graph calls in flight** (ABI 67): the capability blob declares `tensor-graph-async`
    /// beside `tensor-graph`. An unreadable blob declares nothing.
    #[must_use]
    pub fn declares_calls_in_flight(&self) -> bool {
        use tenta_device::plugin::groups::CapabilityPredicate;
        self.execution.capabilities(self.device).is_ok_and(|blob| {
            crate::execute::declares_predicate(blob.predicates, CapabilityPredicate::TensorGraph)
                && crate::execute::declares_predicate(
                    blob.predicates,
                    CapabilityPredicate::TensorGraphAsync,
                )
        })
    }

    /// **The seats a graph of `width` requests a call loads with** (ABI 67): two sets of the width where the device keeps
    /// calls in flight, so one call runs while the next is staged; `seats` otherwise. The CPU runs a call at its enqueue,
    /// so a second set buys nothing there and is not taken.
    #[must_use]
    pub fn seats_for_calls(&self, seats: u32, width: u32) -> u32 {
        if self.backend.as_str() != CPU_REALIZATION_ID && self.declares_calls_in_flight() {
            seats.max(width.saturating_mul(2)).min(MAX_GRAPH_SEATS)
        } else {
            seats
        }
    }

    /// Whether the plugin's capability blob declares `shared-graph-weights` (bit 39) beside
    /// `tensor-graph`. An unreadable blob declares nothing.
    fn declares_sharing(&self) -> bool {
        self.execution
            .capabilities(self.device)
            .is_ok_and(|blob| sharing_declared(blob.predicates))
    }

    /// **The compute-precision plan of the load in flight** (ABI 22), between the begin and the first chunk: requested
    /// where the session holds a plan and the device declares the group, and the backend's answer kept. A required entry
    /// the backend does not compute aborts the load. Beside the answer, the arena a seat takes under the plan (ABI 69):
    /// `None` where no plan crossed, and the begin's figure stands.
    fn request_precision<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        steps: &mut Vec<GraphStep>,
    ) -> Result<
        (
            Vec<tenta_device::plugin::repr::PrecisionRoleRepr>,
            Option<u64>,
        ),
        LoadStop,
    > {
        let declared = self.execution.capabilities(self.device).is_ok_and(|blob| {
            blob.predicates
                & (1 << tenta_device::plugin::groups::CapabilityPredicate::ComputePrecision.bit())
                != 0
        });
        if self.precision.is_empty() || !declared {
            return Ok((Vec::new(), None));
        }
        let stop = |this: &mut Self, refusal| {
            let second = this.abort_in_flight(source);
            Box::new((
                GraphSessionRefusal::Plugin {
                    step: GraphStep::Precision,
                    refusal,
                },
                second,
            ))
        };
        let Some(held) = self.in_flight.as_ref() else {
            return Err(Box::new((GraphSessionRefusal::Request("held load"), None)));
        };
        let call = match self.port.try_begin_call(ModelOperation::SetPrecisionPlan) {
            Ok(ModelCall::SetPrecisionPlan(call)) => call,
            Ok(_) => {
                return Err(Box::new((
                    GraphSessionRefusal::Request("precision operation"),
                    None,
                )));
            }
            Err(refusal) => return Err(stop(self, refusal)),
        };
        let mut prepared = match call.prepare(source, self.security, &held.load, &self.precision) {
            Ok(prepared) => prepared,
            Err(refusal) => return Err(stop(self, refusal)),
        };
        if let Err(refusal) = prepared.check_authenticated_owner() {
            return Err(stop(self, refusal));
        }
        match prepared.dispatch().settle_with(Ok::<_, LoadStop>)? {
            Ok(tenta_device::plugin::session::PrecisionPlanAnswer {
                roles,
                arena_bytes_per_seat,
            }) => {
                steps.push(GraphStep::Precision);
                Ok((roles, Some(arena_bytes_per_seat)))
            }
            Err(refusal) => Err(stop(self, refusal)),
        }
    }

    /// Calls `share_graph_weights` on the in-flight load. `Ok(true)`: the load holds a reference
    /// on the donor's span. `Ok(false)`: the word did not take (a host refusal before any effect,
    /// or the plugin's `INVALID` by name, no effect), and the load goes on by chunks. Any other
    /// refusal ends the load.
    fn share_weights<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        donor: &LoadedGraph,
        steps: &mut Vec<GraphStep>,
    ) -> Result<bool, LoadStop> {
        let stop = |this: &mut Self, refusal| {
            let second = this.abort_in_flight(source);
            Box::new((
                GraphSessionRefusal::Plugin {
                    step: GraphStep::Share,
                    refusal,
                },
                second,
            ))
        };
        let Some(held) = self.in_flight.as_ref() else {
            return Err(Box::new((GraphSessionRefusal::Request("held load"), None)));
        };
        let call = match self.port.try_begin_call(ModelOperation::ShareGraphWeights) {
            Ok(ModelCall::ShareGraphWeights(call)) => call,
            Ok(_) => {
                return Err(Box::new((
                    GraphSessionRefusal::Request("share operation"),
                    None,
                )));
            }
            Err(_) => return Ok(false),
        };
        // A host refusal here has no effect: the donor is not one this load may take.
        let Ok(mut prepared) = call.prepare(source, self.security, &held.load, &donor.model) else {
            return Ok(false);
        };
        if let Err(refusal) = prepared.check_authenticated_owner() {
            return Err(stop(self, refusal));
        }
        let outcome = prepared.dispatch().settle_with(Ok::<_, LoadStop>);
        match outcome? {
            Ok(()) => {
                steps.push(GraphStep::Share);
                Ok(true)
            }
            Err(refusal) if is_invalid(&refusal) => Ok(false),
            Err(refusal) => Err(stop(self, refusal)),
        }
    }

    /// Aborts the in-flight load. On success its handles are gone and its charge is refunded; on
    /// failure both stay held by the session, for [`Self::retry_abort`] (contract §10, review L-8):
    /// the backend may still hold the memory, so nothing is refunded.
    fn abort_in_flight<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
    ) -> Option<GraphSessionRefusal> {
        self.in_flight.as_ref()?;
        let failed = |refusal| GraphSessionRefusal::Plugin {
            step: GraphStep::Release,
            refusal,
        };
        let port = self.port;
        let abort = (|| {
            let held = self
                .in_flight
                .as_ref()
                .ok_or(GraphSessionRefusal::Request("held load"))?;
            let call = port
                .try_begin_call(ModelOperation::AbortModelLoad)
                .map_err(failed)?;
            let ModelCall::AbortModelLoad(call) = call else {
                return Err(GraphSessionRefusal::Request("abort operation"));
            };
            let mut prepared = call
                .prepare(source, self.security, &held.load, &held.workspace)
                .map_err(failed)?;
            prepared.check_authenticated_owner().map_err(failed)?;
            prepared.dispatch().settle_with(|answer| {
                answer.map_err(failed)?;
                if let Some(held) = self.in_flight.take()
                    && let Some(charge) = held.charge
                {
                    self.charges
                        .refund(charge)
                        .map_err(|_| GraphSessionRefusal::Request("a charge of another account"))?;
                }
                Ok(())
            })
        })();
        abort.err()
    }

    /// Retries the abort of a stopped load that still holds its handles (its first abort failed,
    /// or a panic stopped it). On success the backend's reservation is released, the host charge
    /// refunded, and the failure holds no load any more.
    ///
    /// # Errors
    /// The abort's refusal; the failure keeps the handles and the charge for another retry.
    pub fn retry_abort<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        failure: &mut GraphLoadFailure<'_, 't>,
    ) -> Result<(), GraphSessionRefusal> {
        let Some(held) = failure.held.take() else {
            return Ok(());
        };
        self.in_flight = Some(held);
        match self.abort_in_flight(source) {
            None => Ok(()),
            Some(refusal) => {
                failure.held = self.in_flight.take();
                Err(refusal)
            }
        }
    }

    /// The test hook that panics at a step, for the custody controls. Absent from a build without
    /// the `fixture` feature.
    #[cfg(feature = "fixture")]
    pub fn panic_after(&mut self, step: Option<GraphStep>) {
        self.panic_after = step;
    }

    #[cfg(feature = "fixture")]
    fn hook(&self, step: GraphStep) {
        if self.panic_after == Some(step) {
            // The one deliberate unwind: the custody control needs a host step that panics.
            #[allow(clippy::panic)]
            {
                panic!("the custody control's panic after {step:?}");
            }
        }
    }

    #[cfg(not(feature = "fixture"))]
    #[allow(clippy::unused_self)]
    const fn hook(&self, _step: GraphStep) {}

    fn write_weights<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        head: &OnnxGraphHead,
        manifest: &ExecutionManifest,
        weights: &[&[u8]],
    ) -> Result<(), GraphSessionRefusal> {
        if weights.len() != head.weight_count as usize || weights.len() != manifest.tensors.len() {
            return Err(GraphSessionRefusal::Request("weight count"));
        }
        let leaves_per_write = (MAX_WRITE_BYTES / TREE_CHUNK_BYTES) as usize;
        for (tensor, bytes) in manifest.tensors.iter().zip(weights) {
            if bytes.len() as u64 != tensor.length {
                return Err(GraphSessionRefusal::Request("weight length"));
            }
            for (index, piece) in bytes
                .chunks(leaves_per_write * TREE_CHUNK_BYTES as usize)
                .enumerate()
            {
                let offset =
                    tensor.offset + (index as u64) * (leaves_per_write as u64) * TREE_CHUNK_BYTES;
                let hash = write_tree_hash(piece.len() as u64, &chunk_leaves(piece))
                    .map_err(|_| GraphSessionRefusal::Request("chunk hash"))?;
                let failed = |refusal| GraphSessionRefusal::Plugin {
                    step: GraphStep::Write,
                    refusal,
                };
                let held = self
                    .in_flight
                    .as_ref()
                    .ok_or(GraphSessionRefusal::Request("held load"))?;
                let call = self
                    .port
                    .try_begin_call(ModelOperation::WriteModelChunk)
                    .map_err(failed)?;
                let ModelCall::WriteModelChunk(call) = call else {
                    return Err(GraphSessionRefusal::Request("write operation"));
                };
                let mut prepared = call
                    .prepare(
                        source,
                        self.security,
                        &held.load,
                        0,
                        offset,
                        piece,
                        hash_repr(&hash)?,
                    )
                    .map_err(failed)?;
                prepared.check_authenticated_owner().map_err(failed)?;
                prepared
                    .dispatch()
                    .settle_with(|answer| answer.map_err(failed))?;
            }
        }
        Ok(())
    }

    /// Admits `inputs` against the loaded ports and both bridge envelopes, before any tensor or
    /// output storage exists (S4c2c D3): port position, dtype, rank, extents within their bounds,
    /// shared symbols, exact payload lengths and output capacities. The port and length checks
    /// allocate nothing; the envelope check builds the existing per-request size list (one `u64`
    /// per port).
    ///
    /// # Errors
    /// The first mismatch, as `Request`, or the envelope's refusal.
    pub fn admit_inputs(
        graph: &LoadedGraph,
        inputs: &[FrameTensor<'_>],
    ) -> Result<RunGraphSizes, GraphSessionRefusal> {
        if inputs.len() != graph.inputs.len() {
            return Err(GraphSessionRefusal::Request("input count"));
        }
        let mut symbols = [None; 32 * 8];
        let mut used = 0;
        for (index, (port, tensor)) in graph.inputs.iter().zip(inputs).enumerate() {
            let rank = port.rank as usize;
            if tensor.port as usize != index {
                return Err(GraphSessionRefusal::Request("input position"));
            }
            if tensor.dtype != port.dtype || tensor.rank as usize != rank {
                return Err(GraphSessionRefusal::Request("input port"));
            }
            let dims = tensor
                .shape
                .get(..rank)
                .ok_or(GraphSessionRefusal::Request("input port"))?;
            let width = onnx_graph_dtype_width(port.dtype)
                .ok_or(GraphSessionRefusal::Request("input dtype"))?;
            let length = dims
                .iter()
                .enumerate()
                .try_fold(width, |bytes, (index, extent)| {
                    let minimum = port
                        .min
                        .get(index)
                        .ok_or(GraphSessionRefusal::Request("input port"))?;
                    let maximum = port
                        .max
                        .get(index)
                        .ok_or(GraphSessionRefusal::Request("input port"))?;
                    if !(minimum..=maximum).contains(&extent) {
                        return Err(GraphSessionRefusal::Request("input extent"));
                    }
                    let symbol = *port
                        .symbol
                        .get(index)
                        .ok_or(GraphSessionRefusal::Request("input port"))?;
                    if symbol != 0 {
                        if let Some((_, expected)) = symbols
                            .get(..used)
                            .ok_or(GraphSessionRefusal::Request("input symbols"))?
                            .iter()
                            .flatten()
                            .find(|(id, _)| *id == symbol)
                        {
                            if expected != extent {
                                return Err(GraphSessionRefusal::Request("input symbol"));
                            }
                        } else {
                            let entry = symbols
                                .get_mut(used)
                                .ok_or(GraphSessionRefusal::Request("input symbols"))?;
                            *entry = Some((symbol, *extent));
                            used += 1;
                        }
                    }
                    bytes
                        .checked_mul(*extent)
                        .ok_or(GraphSessionRefusal::Request("input length"))
                })?;
            if tensor.bytes.len() as u64 != length {
                return Err(GraphSessionRefusal::Request("input length"));
            }
        }
        let capacities: Vec<u64> = graph
            .outputs
            .iter()
            .map(|port| output_capacity(port).map_err(GraphSessionRefusal::Request))
            .collect::<Result<_, _>>()?;
        let sizes = RunGraphSizes {
            inputs: inputs
                .iter()
                .map(|tensor| tensor.bytes.len() as u64)
                .collect(),
            capacities,
        };
        admit_graph_transport(std::slice::from_ref(&sizes), GroupFunction::RunGraph).map_err(
            |refusal| GraphSessionRefusal::Plugin {
                step: GraphStep::Run,
                refusal,
            },
        )?;
        Ok(sizes)
    }

    /// Runs one request on `slot` (contract §10 step 3): inputs in port order, borrowed (S4c2c
    /// D3); outputs sized at their ports' max bounds, the answered shapes read back.
    ///
    /// An input whose bytes already start on an 8-byte boundary is lent to the plugin as it is;
    /// only a misaligned one is copied into aligned storage. A canonical frame's payloads are
    /// 8-aligned relative to its body, so an 8-aligned body is run with zero input copies.
    ///
    /// **Funded before it is allocated** (ADR-0047 §4, S4d): once the frame fits the ports, the
    /// run reserves [`run_transient_bytes`] from the device's account — the aligned copies, the
    /// output storage at the ports' maxima, the answer's copies at those maxima and the per-tensor
    /// bookkeeping — before it allocates any of them or begins the call. After the plugin settles,
    /// the staging is dropped and the reservation shrinks to the answer's own storage
    /// ([`answer_transient_bytes`], and the whole of an output's storage kept for the graph's [`KeptOutputs`] where the answer
    /// fills at least half of it; a raw answer is trimmed to its bytes, [`GraphRun::trimmed`]); the [`GraphRun`] carries it, and it is given back when the
    /// answer is dropped. The outputs' storage is taken from the graph's [`KeptOutputs`] where it keeps one, cleared to zero,
    /// and freshly allocated otherwise. A run that does not fit is `HostTier`, before any effect.
    ///
    /// # Errors
    /// A request that does not match the ports, a reservation that does not fit, or the plugin's
    /// refusal.
    pub fn run<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        graph: &LoadedGraph,
        slot: u32,
        inputs: &[FrameTensor<'_>],
    ) -> Result<GraphRun, GraphSessionRefusal> {
        self.run_on(source, graph, slot, inputs, None)
    }

    /// [`Self::run`] on a received body (S4d E4): when `body` is the reservation that funds the
    /// frame the inputs borrow from, the run's demand is reserved by **growing** it
    /// ([`TransientCharge::grow`]) in one locked step, so the body is its base and the account
    /// classifies a refusal over the whole request; the body's bytes are never in the run's demand.
    /// `None` reserves the run alone, as [`Self::run`] does.
    ///
    /// # Errors
    /// As [`Self::run`]; a body reserved from another account is `Request` before any effect.
    pub fn run_on<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        graph: &LoadedGraph,
        slot: u32,
        inputs: &[FrameTensor<'_>],
        body: Option<&TransientCharge>,
    ) -> Result<GraphRun, GraphSessionRefusal> {
        let mut runs = self.run_many_on(source, graph, slot, &[(inputs, body)])?;
        runs.pop()
            .ok_or(GraphSessionRefusal::Request("answered count"))
    }

    /// **Several requests of one graph in one `run_graph` call** (ADR-0047, G2): each request is
    /// admitted against the ports and funded on its own (`body` as in [`Self::run_on`]), the call
    /// carries all of them on `slot`, and each answer is cut to the extents and bytes its own
    /// `OK` wrote. The plugin runs the requests as it runs them one at a time, so an answer is
    /// the one the request has alone. At most [`LoadedGraph::max_requests`] requests.
    ///
    /// # Errors
    /// As [`Self::run`]; any request's refusal refuses the call before any effect, and a plugin
    /// refusal is the call's.
    pub fn run_many_on<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        graph: &LoadedGraph,
        slot: u32,
        batch: &[(&[FrameTensor<'_>], Option<&TransientCharge>)],
    ) -> Result<Vec<GraphRun>, GraphSessionRefusal> {
        let run = self.call_many_on(source, graph, slot, batch, None)?;
        Self::answers_of(&graph.kept, run)
    }

    /// **Several requests of one graph enqueued under `ticket`** (ABI 67, group 47): admitted and funded as
    /// [`Self::run_many_on`] admits and funds them, request `i` on seat `slot + i`; answered before the device has finished.
    /// The outputs are [`Self::collect_many_on`]'s, which the caller owes the ticket before any other word of the load.
    ///
    /// # Errors
    /// As [`Self::run_many_on`]; nothing is in flight after a refusal.
    pub fn enqueue_many_on<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        graph: &LoadedGraph,
        slot: u32,
        batch: &[(&[FrameTensor<'_>], Option<&TransientCharge>)],
        ticket: u64,
    ) -> Result<GraphCallInFlight, GraphSessionRefusal> {
        self.call_many_on(source, graph, slot, batch, Some(ticket))
    }

    /// **The answers of a call [`Self::enqueue_many_on`] put in flight**, waited for and cut as [`Self::run_many_on`] cuts a
    /// run's; the ticket is retired.
    ///
    /// # Errors
    /// The call's refusal, or the collect's; the call's funding is given back either way.
    pub fn collect_many_on<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        graph: &LoadedGraph,
        mut call: GraphCallInFlight,
    ) -> Result<Vec<GraphRun>, CollectRefusal> {
        let failed = |refusal| GraphSessionRefusal::Plugin {
            step: GraphStep::Run,
            refusal,
        };
        if call.ticket.is_none() {
            return Err(CollectRefusal::collected(GraphSessionRefusal::Request(
                "a call collected twice",
            )));
        }
        // a refusal before the plugin's collect leaves the call in flight: it is handed back, never dropped
        let prepared = match self.port.try_begin_call(ModelOperation::RunGraph) {
            Ok(ModelCall::RunGraph(prepared)) => prepared,
            Ok(_) => {
                return Err(CollectRefusal::in_flight(
                    GraphSessionRefusal::Request("run operation"),
                    call,
                ));
            }
            Err(refusal) => return Err(CollectRefusal::in_flight(failed(refusal), call)),
        };
        let mut prepared = match prepared.prepare(
            source,
            self.security,
            &graph.model,
            &graph.workspace,
            call.slot,
        ) {
            Ok(prepared) => prepared,
            Err(refusal) => return Err(CollectRefusal::in_flight(failed(refusal), call)),
        };
        if let Err(refusal) = prepared.check_authenticated_owner() {
            return Err(CollectRefusal::in_flight(failed(refusal), call));
        }
        let Some(ticket) = call.ticket.take() else {
            return Err(CollectRefusal::collected(GraphSessionRefusal::Request(
                "a call collected twice",
            )));
        };
        let count = call.requests();
        let mut outputs = graph_outputs(graph, &mut call.output_storage);
        let mut requests: Vec<GraphRequest<'_, '_>> = outputs
            .iter_mut()
            .map(|outputs| GraphRequest {
                inputs: &[],
                outputs,
            })
            .collect();
        let answered = prepared
            .collect(ticket, &mut requests)
            .settle_with(|answer| {
                if answer.map_err(failed)? as usize != count {
                    return Err(GraphSessionRefusal::Request("answered count"));
                }
                Ok(())
            });
        drop(requests);
        answered.map_err(CollectRefusal::collected)?;
        call.rows = written_rows(&outputs).map_err(CollectRefusal::collected)?;
        drop(outputs);
        Self::answers_of(&graph.kept, call).map_err(CollectRefusal::collected)
    }

    /// **Whether a call in flight has finished on the device** (ABI 67): done or failed, with no wait. A call no longer in
    /// flight has.
    ///
    /// # Errors
    /// The poll's refusal.
    pub fn poll_many_on<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        graph: &LoadedGraph,
        call: &GraphCallInFlight,
    ) -> Result<bool, GraphSessionRefusal> {
        let failed = |refusal| GraphSessionRefusal::Plugin {
            step: GraphStep::Run,
            refusal,
        };
        let Some(ticket) = call.ticket else {
            return Ok(true);
        };
        let ModelCall::RunGraph(prepared) = self
            .port
            .try_begin_call(ModelOperation::RunGraph)
            .map_err(failed)?
        else {
            return Err(GraphSessionRefusal::Request("run operation"));
        };
        let mut prepared = prepared
            .prepare(
                source,
                self.security,
                &graph.model,
                &graph.workspace,
                call.slot,
            )
            .map_err(failed)?;
        prepared.check_authenticated_owner().map_err(failed)?;
        prepared.poll(ticket).settle_with(|answer| {
            answer
                .map(|state| state.state != tenta_device::plugin::repr::STEP_STATE_PENDING)
                .map_err(failed)
        })
    }

    /// **The one admission, funding and plugin call of [`Self::run_many_on`] and [`Self::enqueue_many_on`]**: a run
    /// (`ticket` `None`) answers its outputs into the call's own storage; an enqueue leaves them to the collect.
    fn call_many_on<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        graph: &LoadedGraph,
        slot: u32,
        batch: &[(&[FrameTensor<'_>], Option<&TransientCharge>)],
        ticket: Option<u64>,
    ) -> Result<GraphCallInFlight, GraphSessionRefusal> {
        let failed = |refusal| GraphSessionRefusal::Plugin {
            step: GraphStep::Run,
            refusal,
        };
        let started = std::time::Instant::now();
        let end = usize::try_from(slot)
            .ok()
            .and_then(|slot| slot.checked_add(if ticket.is_some() { batch.len() } else { 1 }));
        if end.is_none_or(|end| end > graph.seats as usize)
            || graph.workspace_released
            || batch.is_empty()
            || batch.len() > graph.max_requests as usize
        {
            return Err(GraphSessionRefusal::Request("slot"));
        }
        let sizes: Vec<RunGraphSizes> = batch
            .iter()
            .map(|(inputs, _)| Self::admit_inputs(graph, inputs))
            .collect::<Result<_, _>>()?;
        admit_graph_transport(&sizes, GroupFunction::RunGraph).map_err(failed)?;
        let mut fundings = Vec::with_capacity(batch.len());
        for ((inputs, body), sizes) in batch.iter().zip(&sizes) {
            let demand = run_transient_bytes(self.execution.hosting(), inputs, sizes)
                .ok_or(GraphSessionRefusal::Request("run demand overflows"))?;
            let funding = match body {
                Some(body) if !body.is_of(&self.charges) => {
                    return Err(GraphSessionRefusal::Request(
                        "a body funded by another account",
                    ));
                }
                Some(body) => body.grow(demand),
                None => self.charges.reserve_transient(demand),
            }
            .map_err(GraphSessionRefusal::account)?;
            fundings.push(funding);
        }
        let call = self
            .port
            .try_begin_call(ModelOperation::RunGraph)
            .map_err(failed)?;
        let ModelCall::RunGraph(call) = call else {
            return Err(GraphSessionRefusal::Request("run operation"));
        };
        let mut prepared = call
            .prepare(source, self.security, &graph.model, &graph.workspace, slot)
            .map_err(failed)?;
        prepared.check_authenticated_owner().map_err(failed)?;
        let copies: Vec<Vec<Option<Aligned>>> = batch
            .iter()
            .map(|(inputs, _)| {
                inputs
                    .iter()
                    .map(|tensor| {
                        (tensor.bytes.as_ptr().align_offset(8) != 0)
                            .then(|| Aligned::of(tensor.bytes))
                    })
                    .collect()
            })
            .collect();
        let alignment_copies: Vec<usize> = copies
            .iter()
            .map(|copies| copies.iter().flatten().count())
            .collect();
        let mut output_storage: Vec<Vec<Aligned>> = sizes
            .iter()
            .map(|sizes| {
                sizes
                    .capacities
                    .iter()
                    .map(|capacity| {
                        // the storage an earlier answer gave back, cleared, where the graph keeps one; fresh memory otherwise
                        let len = *capacity as usize;
                        match graph.kept.take(len + 8) {
                            Some(kept) => Aligned::cleared(kept, len),
                            None => Aligned::zeroed(len),
                        }
                    })
                    .collect()
            })
            .collect();
        let tensors: Vec<Vec<GraphTensor<'_>>> = batch
            .iter()
            .zip(&copies)
            .map(|((inputs, _), copies)| {
                inputs
                    .iter()
                    .zip(copies)
                    .map(|(tensor, copy)| GraphTensor {
                        port: tensor.port,
                        dtype: tensor.dtype,
                        rank: tensor.rank,
                        shape: tensor.shape,
                        bytes: copy.as_ref().map_or(tensor.bytes, Aligned::bytes),
                    })
                    .collect()
            })
            .collect();
        let mut outputs = graph_outputs(graph, &mut output_storage);
        let mut requests: Vec<GraphRequest<'_, '_>> = tensors
            .iter()
            .zip(outputs.iter_mut())
            .map(|(inputs, outputs)| GraphRequest { inputs, outputs })
            .collect();
        let count = batch.len();
        let answered = match ticket {
            None => prepared.dispatch(&mut requests).settle_with(|answer| {
                if answer.map_err(failed)? as usize != count {
                    return Err(GraphSessionRefusal::Request("answered count"));
                }
                Ok(())
            }),
            Some(ticket) => prepared
                .enqueue(&mut requests, ticket)
                .settle_with(|answer| answer.map_err(failed)),
        };
        drop(requests);
        answered?;
        // a run's outputs are written; an enqueue's are the collect's
        let rows = match ticket {
            None => written_rows(&outputs)?,
            Some(_) => Vec::new(),
        };
        // The staging goes first; only then is its reservation given back (refunds follow the
        // real owner's drop). `requests` held only borrows and had no drop of its own.
        drop(outputs);
        drop(tensors);
        drop(copies);
        drop(sizes);
        Ok(GraphCallInFlight {
            slot,
            ticket,
            rows,
            output_storage,
            alignment_copies,
            fundings,
            started,
        })
    }

    /// **A call's answers**, each cut to the extents and bytes its own `OK` wrote, an output's storage kept whole for the graph's
    /// list ([`KeptOutputs`]) where the answer fills at least half of it and trimmed otherwise ([`Aligned::into_kept_bytes`]), and
    /// its funding shrunk to what the answer holds: its bytes, and the rest of each storage kept whole.
    fn answers_of(
        kept: &Arc<KeptOutputs>,
        call: GraphCallInFlight,
    ) -> Result<Vec<GraphRun>, GraphSessionRefusal> {
        if call.ticket.is_some() || call.rows.len() != call.output_storage.len() {
            return Err(GraphSessionRefusal::Request("answered count"));
        }
        let wall = call.started.elapsed();
        let keeps = kept.keeps();
        Ok(call
            .rows
            .into_iter()
            .zip(call.output_storage)
            .zip(call.alignment_copies)
            .zip(call.fundings)
            .map(|(((rows, storage), alignment_copies), mut funding)| {
                let mut whole = 0_u64;
                let answers: Vec<HostTensor> = rows
                    .into_iter()
                    .zip(storage)
                    .map(|((dtype, dims, written), storage)| {
                        let (bytes, kept) = if keeps {
                            storage.into_kept_bytes(written)
                        } else {
                            (storage.into_bytes(written), false)
                        };
                        if kept {
                            whole = whole.saturating_add((bytes.capacity() - bytes.len()) as u64);
                        }
                        HostTensor { dtype, dims, bytes }
                    })
                    .collect();
                funding.shrink_to(answer_transient_bytes(&answers).saturating_add(whole));
                GraphRun {
                    outputs: answers,
                    alignment_copies,
                    run_wall: wall,
                    funding,
                    kept: Some(Arc::clone(kept)),
                }
            })
            .collect())
    }

    /// Releases a graph's workspace and model, then refunds its charge.
    ///
    /// # Errors
    /// The plugin's refusal (a `BUSY` while a run holds a slot is returned as it is, not retried:
    /// retrying is the caller's policy, ADR-0023). The graph is handed back with the refusal.
    pub fn release<B>(
        &mut self,
        source: &CurrentSourceOperation<'_, B>,
        mut graph: LoadedGraph,
    ) -> Result<(), (Box<LoadedGraph>, GraphSessionRefusal)> {
        let failed = |refusal| GraphSessionRefusal::Plugin {
            step: GraphStep::Release,
            refusal,
        };
        let release = (|| {
            if !graph.workspace_released {
                let call = self
                    .port
                    .try_begin_call(ModelOperation::ReleaseWorkspace)
                    .map_err(failed)?;
                let ModelCall::ReleaseWorkspace(call) = call else {
                    return Err(GraphSessionRefusal::Request("workspace release operation"));
                };
                let mut prepared = call
                    .prepare(source, self.security, &graph.workspace)
                    .map_err(failed)?;
                prepared.check_authenticated_owner().map_err(failed)?;
                prepared.dispatch().settle_with(|answer| {
                    answer.map_err(failed)?;
                    graph.workspace_released = true;
                    Ok(())
                })?;
            }
            let call = self
                .port
                .try_begin_call(ModelOperation::ReleaseModel)
                .map_err(failed)?;
            let ModelCall::ReleaseModel(call) = call else {
                return Err(GraphSessionRefusal::Request("model release operation"));
            };
            let mut prepared = call
                .prepare(source, self.security, &graph.model)
                .map_err(failed)?;
            prepared.check_authenticated_owner().map_err(failed)?;
            prepared.dispatch().settle_with(|answer| {
                answer.map_err(failed)?;
                // the kept output storage goes before the charge that priced it; an answer still out drops its storage
                graph.kept.close();
                if let Some(charge) = graph.charge.take() {
                    self.charges
                        .refund(charge)
                        .map_err(|_| GraphSessionRefusal::Request("a charge of another account"))?;
                }
                Ok(())
            })
        })();
        release.map_err(|cause| (Box::new(graph), cause))
    }
}

/// The fixed run-input view of one frame: at most `MAX_TENSORS` borrowed tensors, no allocation.
fn frame_inputs<'f>(frame: &TensorFrame<'f>) -> ([FrameTensor<'f>; MAX_TENSORS], usize) {
    const NONE: FrameTensor<'static> = FrameTensor {
        port: 0,
        dtype: 0,
        rank: 0,
        shape: [0; 8],
        bytes: &[],
    };
    let mut inputs = [NONE; MAX_TENSORS];
    let mut count = 0;
    for (slot, tensor) in inputs.iter_mut().zip(frame.tensors()) {
        *slot = *tensor;
        count += 1;
    }
    (inputs, count)
}

/// Whether a capability blob's predicate mask declares `tensor-graph` and `shared-graph-weights`
/// (ABI 39): the group is present only over both.
const fn sharing_declared(predicates: u64) -> bool {
    use tenta_device::plugin::groups::CapabilityPredicate;
    crate::execute::declares_predicate(predicates, CapabilityPredicate::TensorGraph)
        && crate::execute::declares_predicate(predicates, CapabilityPredicate::SharedGraphWeights)
}

/// The hash of the manifest's span ordinal zero, the span root hash `share_graph_weights`
/// compares (the weights span every graph load declares).
fn span_root_of(manifest: &ExecutionManifest) -> Option<ContentHash> {
    manifest
        .spans
        .iter()
        .find(|span| span.ordinal == 0)
        .map(|span| span.hash.clone())
}

/// Whether a plugin refusal is the status `INVALID`, as it came in either hosting mode: the
/// plugin's by-name refusals of `share_graph_weights` (`weights-differ`, `weights-after-write`, ...),
/// which leave the load as it was.
const fn is_invalid(refusal: &PluginRefusal) -> bool {
    matches!(
        refusal,
        PluginRefusal::PluginRefused {
            status: Status::INVALID,
            ..
        } | PluginRefusal::Bridged {
            status: Status::INVALID,
            ..
        }
    )
}

/// Whether a plugin refusal is the status `BUSY`, as it came in either hosting mode.
const fn is_busy(refusal: &PluginRefusal) -> bool {
    matches!(
        refusal,
        PluginRefusal::PluginRefused {
            status: Status::BUSY,
            ..
        } | PluginRefusal::Bridged {
            status: Status::BUSY,
            ..
        }
    )
}

/// **One loaded graph served behind `ServingEntry`** (ADR-0047 §3, S4c2c D1): the typed session,
/// the sealed graph, the original source registration it runs under, the catalog identity and
/// owner it is served as, its pins (D2) and its workspace seats (D5). It is the one
/// [`GraphModel`] implementation; the entry sees none of its parts.
pub struct ServedGraph<'t, 's, B> {
    session: GraphSession<'t>,
    graph: LoadedGraph,
    source: &'s SourceOperationLoan<B>,
    model: String,
    owner: TenantId,
    pins: GraphPinnedVersions,
    seats: Arc<GraphSeats>,
    /// [`GraphModel::frame_bound`], from the loaded input ports and the served name.
    frame_bound: u64,
    /// [`GraphModel::keeps_calls_in_flight`]: the device declares group 47 and the load holds two sets of its call width.
    calls_in_flight: bool,
    /// The ticket of the next call put in flight.
    next_ticket: u64,
    /// **The calls a collect could not reach** (refused before the plugin's collect), with the seats each holds, at most
    /// two (two calls in flight): collected, their answers dropped, before any other word of this graph
    /// ([`Self::collect_stranded`]).
    stranded: Vec<(GraphCallInFlight, GraphSeatLease)>,
    /// The calls on the device now, and the most there have been at once ([`Self::in_flight_peak`]).
    in_flight: usize,
    in_flight_peak: usize,
}

impl<'t, 's, B> ServedGraph<'t, 's, B> {
    /// Serves `graph`, loaded by `session` under `source`, as the catalog's `model` owned by
    /// `owner`, with the deployment's declared processor and configuration identities.
    #[must_use]
    pub fn new(
        session: GraphSession<'t>,
        graph: LoadedGraph,
        source: &'s SourceOperationLoan<B>,
        model: &str,
        owner: TenantId,
        processors: ContentHash,
        configuration: ContentHash,
    ) -> Self {
        let pins = GraphPinnedVersions::from_loaded(&graph, processors, configuration);
        let seats = GraphSeats::new(graph.seats);
        // A graph whose largest frame cannot be named (an overflowing port) admits no body; its
        // frames would be refused by the port admission anyway.
        let frame_bound = frame_body_bound(model.len(), &graph.inputs)
            .map_or(0, |bound| bound.min(ONNX_GRAPH_TRANSPORT_BOUND));
        let calls_in_flight = session.declares_calls_in_flight()
            && graph.seats >= graph.max_requests.saturating_mul(2);
        Self {
            session,
            graph,
            source,
            model: model.to_owned(),
            owner,
            pins,
            seats,
            frame_bound,
            calls_in_flight,
            next_ticket: 1,
            stranded: Vec::new(),
            in_flight: 0,
            in_flight_peak: 0,
        }
    }

    /// The loaded graph.
    #[must_use]
    pub const fn graph(&self) -> &LoadedGraph {
        &self.graph
    }

    /// The graph's workspace seats.
    #[must_use]
    pub const fn seats(&self) -> &Arc<GraphSeats> {
        &self.seats
    }

    /// **The most calls this graph has had on the device at once** (ABI 67): two once a call was put on its way while
    /// another was still in flight.
    #[must_use]
    pub const fn in_flight_peak(&self) -> usize {
        self.in_flight_peak
    }

    /// The session and the graph back, for their release through the same source.
    #[must_use]
    pub fn into_parts(mut self) -> (GraphSession<'t>, LoadedGraph) {
        // a stranded call still holds the load: one more collect, so the release can go through
        let _collected = self.collect_stranded();
        (self.session, self.graph)
    }

    /// **Collects a call a collect could not reach**, its answers dropped and its seats given back. A graph that holds one
    /// refuses every other word until this succeeds: its load is `BUSY` to the device while the ticket lives.
    ///
    /// # Errors
    /// The collect's refusal; the call stays stranded where the refusal came before the plugin's collect.
    fn collect_stranded(&mut self) -> ServingResult<()> {
        // every stranded call is collected in its order; one the collect still cannot reach stays, with those after it
        while !self.stranded.is_empty() {
            let (call, seat) = self.stranded.remove(0);
            let current = match self.source.current() {
                Ok(current) => current,
                Err(refusal) => {
                    self.stranded.insert(0, (call, seat));
                    return Err(stranded_refusal(ServingRefusal::GraphSource(refusal)));
                }
            };
            match self.session.collect_many_on(&current, &self.graph, call) {
                Ok(_dropped) => {
                    self.in_flight = self.in_flight.saturating_sub(1);
                    drop(seat);
                }
                Err(CollectRefusal { refusal, in_flight }) => {
                    match in_flight {
                        Some(call) => self.stranded.insert(0, (*call, seat)),
                        None => self.in_flight = self.in_flight.saturating_sub(1),
                    }
                    return Err(stranded_refusal(run_refusal(
                        refusal,
                        self.session.execution.terminally_fenced(),
                    )));
                }
            }
        }
        Ok(())
    }
}

/// **What a graph deployment declares around its graph, as the two pins its catalog entry and its
/// served graph carry** (S4c2a D2; S4d E6, E8): the processor chain and the deployment's
/// configuration, each the SHA-256 of its canonical declaration text under its own schema. A
/// raw-tensor deployment declares no processor; a processor profile's deployment words (E8's
/// `pixel_format`) are part of the configuration text, so a changed declaration is a changed pin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphDeclaration {
    processors: ContentHash,
    configuration: ContentHash,
}

impl GraphDeclaration {
    /// The pins of `processors` and `configuration`, the canonical declaration texts.
    ///
    /// # Errors
    /// A schema identifier the content-hash vocabulary refuses (not reachable for these names).
    pub fn declared(processors: &str, configuration: &str) -> ServingResult<Self> {
        let pin = |schema: &str, text: &str| {
            use sha2::Digest as _;
            let schema = SchemaId::new(schema, 1).map_err(|_| ServingRefusal::GraphRunFault {
                subject: "a graph declaration schema",
            })?;
            Ok::<_, ServingRefusal>(ContentHash::new(
                schema,
                sha2::Sha256::digest(text.as_bytes()).into(),
            ))
        };
        Ok(Self {
            processors: pin("graph-processor-declaration", processors)?,
            configuration: pin("graph-deployment-configuration", configuration)?,
        })
    }

    /// The processor chain's pin.
    #[must_use]
    pub const fn processors(&self) -> &ContentHash {
        &self.processors
    }

    /// The deployment configuration's pin.
    #[must_use]
    pub const fn configuration(&self) -> &ContentHash {
        &self.configuration
    }
}

/// Maps a session refusal of an admitted run onto the entry's typed causes, keeping the plugin's
/// own refusal. An ordinary `BUSY` (the session not terminally fenced, ADR-0023) is retryable.
/// **A refusal while a call is stranded on the device**: never contention, since a retry would run into a load whose
/// ticket still lives; a fault keeps its own cause.
fn stranded_refusal(refusal: ServingRefusal) -> ServingRefusal {
    match refusal {
        ServingRefusal::GraphBusy(_)
        | ServingRefusal::GraphMemoryBusy(_)
        | ServingRefusal::GraphSeatsBusy { .. } => ServingRefusal::GraphRunFault {
            subject: "a graph call in flight not yet collected",
        },
        other => other,
    }
}

fn run_refusal(cause: GraphSessionRefusal, terminal: bool) -> ServingRefusal {
    match cause {
        GraphSessionRefusal::Plugin { refusal, .. } if is_busy(&refusal) && !terminal => {
            ServingRefusal::GraphBusy(refusal)
        }
        GraphSessionRefusal::Plugin { refusal, .. } => ServingRefusal::GraphRunRefused(refusal),
        // After admission the frame already fitted the ports: a `Request` here is the host's or
        // the plugin's protocol fault (slot, run operation, answered count, written length), not
        // the client's frame. It is a 500-class fault and the request stays counted.
        GraphSessionRefusal::Request(subject) => ServingRefusal::GraphRunFault { subject },
        // The run's transient did not fit beside what the account holds and reserves now: it
        // clears when another run or load gives its reservation back, and nothing was allocated.
        // A demand that would not fit even then is never told to retry (S4d review finding 1);
        // the load-time headroom makes it unreachable for an admitted graph.
        GraphSessionRefusal::HostTier(refusal) if refusal.exceeds_room() => {
            ServingRefusal::GraphRunFault {
                subject: "the run exceeds the graph account",
            }
        }
        GraphSessionRefusal::HostTier(refusal) => ServingRefusal::GraphMemoryBusy(refusal),
        // A closed account is the host's fault, never retryable (S4d round 3, F4).
        GraphSessionRefusal::AccountFaulted(fault) => ServingRefusal::GraphAccountFaulted(fault),
        // Load-time causes; `run` raises none of them. Named rather than wildcarded, and never
        // told to a client as its own fault.
        GraphSessionRefusal::Prepare(_)
        | GraphSessionRefusal::Build(_)
        | GraphSessionRefusal::Head(_)
        | GraphSessionRefusal::NoRealization { .. }
        | GraphSessionRefusal::Charge(_)
        | GraphSessionRefusal::Encoding { .. }
        | GraphSessionRefusal::Profile(_)
        | GraphSessionRefusal::Admission(_)
        | GraphSessionRefusal::Panicked { .. } => ServingRefusal::GraphModelMismatch {
            subject: "a load-time cause answered by a run",
        },
    }
}

impl<B> GraphModel for ServedGraph<'_, '_, B> {
    fn model(&self) -> &str {
        &self.model
    }

    fn owner(&self) -> TenantId {
        self.owner
    }

    fn current_versions(&self) -> &GraphPinnedVersions {
        &self.pins
    }

    fn admit_inputs(&self, frame: &TensorFrame<'_>) -> ServingResult<()> {
        let (inputs, count) = frame_inputs(frame);
        let inputs = inputs.get(..count).unwrap_or_default();
        match GraphSession::admit_inputs(&self.graph, inputs) {
            Ok(_) => Ok(()),
            Err(GraphSessionRefusal::Request(subject)) => {
                Err(ServingRefusal::GraphRequest { subject })
            }
            Err(GraphSessionRefusal::Plugin { .. }) => Err(ServingRefusal::GraphRequest {
                subject: "transport envelope",
            }),
            Err(other) => Err(run_refusal(other, false)),
        }
    }

    fn lease_seat(&mut self) -> ServingResult<GraphSeatLease> {
        self.seats.lease().ok_or(ServingRefusal::GraphSeatsBusy {
            seats: self.graph.seats,
        })
    }

    fn profile(&self) -> Option<&'static Profile> {
        self.graph.profile
    }

    fn input_element(&self) -> tenta_tensor_processors::InputElement {
        let bytes =
            self.graph.profile.is_some()
                && self.graph.inputs.first().is_some_and(|port| {
                    port.dtype == tenta_device::plugin::graph::GRAPH_DTYPE_BYTE
                });
        if bytes {
            tenta_tensor_processors::InputElement::Byte
        } else {
            tenta_tensor_processors::InputElement::F32
        }
    }

    fn ctc_pick_recognizer(&self) -> bool {
        let declared = GraphDeclaration::pick_recognizer(1, 1)
            .is_ok_and(|declared| declared.processors() == self.pins.processors());
        declared && pick_outputs(&self.graph.outputs)
    }

    fn frame_bound(&self) -> u64 {
        self.frame_bound
    }

    fn run(
        &mut self,
        seat: &GraphSeatLease,
        frame: &TensorFrame<'_>,
        body: Option<&TransientCharge>,
    ) -> ServingResult<GraphRun> {
        let mut runs = self.run_many(seat, std::slice::from_ref(frame), &[body])?;
        runs.pop().ok_or(ServingRefusal::GraphRunFault {
            subject: "an empty answer",
        })
    }

    fn run_width(&self) -> usize {
        self.graph.max_requests as usize
    }

    fn keeps_calls_in_flight(&self) -> bool {
        self.calls_in_flight
    }

    fn lease_call(&mut self, width: usize) -> ServingResult<GraphSeatLease> {
        let lease = if self.calls_in_flight {
            u32::try_from(width)
                .ok()
                .and_then(|width| self.seats.lease_set(width))
        } else {
            self.seats.lease()
        };
        lease.ok_or(ServingRefusal::GraphSeatsBusy {
            seats: self.graph.seats,
        })
    }

    fn submit_many(
        &mut self,
        seat: GraphSeatLease,
        frames: &[TensorFrame<'_>],
        bodies: &[Option<&TransientCharge>],
    ) -> crate::ports::PendingGraphRun {
        use crate::ports::{PendingGraphRun, PendingState};
        if let Err(refusal) = self.collect_stranded() {
            return PendingGraphRun::answered(Err(refusal));
        }
        if !self.calls_in_flight {
            let answered = self.run_many(&seat, frames, bodies);
            return PendingGraphRun::answered(answered);
        }
        if !seat.issued_by(&self.seats) {
            return PendingGraphRun::answered(Err(ServingRefusal::GraphRunFault {
                subject: "a seat of another graph",
            }));
        }
        let views: Vec<([FrameTensor<'_>; MAX_TENSORS], usize)> =
            frames.iter().map(frame_inputs).collect();
        let batch: Vec<(&[FrameTensor<'_>], Option<&TransientCharge>)> = views
            .iter()
            .zip(bodies)
            .map(|((inputs, count), body)| (inputs.get(..*count).unwrap_or_default(), *body))
            .collect();
        let current = match self.source.current() {
            Ok(current) => current,
            Err(refusal) => {
                return PendingGraphRun::answered(Err(ServingRefusal::GraphSource(refusal)));
            }
        };
        let ticket = self.next_ticket;
        self.next_ticket = self.next_ticket.wrapping_add(1).max(1);
        match self
            .session
            .enqueue_many_on(&current, &self.graph, seat.slot(), &batch, ticket)
        {
            Ok(call) => {
                self.in_flight += 1;
                self.in_flight_peak = self.in_flight_peak.max(self.in_flight);
                PendingGraphRun {
                    state: PendingState::InFlight(call),
                    seat: Some(seat),
                }
            }
            Err(cause) => PendingGraphRun::answered(Err(run_refusal(
                cause,
                self.session.execution.terminally_fenced(),
            ))),
        }
    }

    fn finished(&mut self, pending: &crate::ports::PendingGraphRun) -> bool {
        let crate::ports::PendingState::InFlight(call) = &pending.state else {
            return true;
        };
        // a poll that cannot be asked says finished: the settle that follows names the cause
        let Ok(current) = self.source.current() else {
            return true;
        };
        self.session
            .poll_many_on(&current, &self.graph, call)
            .unwrap_or(true)
    }

    fn settle(&mut self, pending: crate::ports::PendingGraphRun) -> ServingResult<Vec<GraphRun>> {
        use crate::ports::PendingState;
        let crate::ports::PendingGraphRun { state, seat } = pending;
        let call = match state {
            PendingState::Answered(answered) => return answered,
            PendingState::InFlight(call) => call,
        };
        let Some(seat) = seat else {
            return Err(ServingRefusal::GraphRunFault {
                subject: "a call in flight without its seats",
            });
        };
        let current = match self.source.current() {
            Ok(current) => current,
            Err(refusal) => {
                self.stranded.push((call, seat));
                return Err(stranded_refusal(ServingRefusal::GraphSource(refusal)));
            }
        };
        match self.session.collect_many_on(&current, &self.graph, call) {
            // the seats go back once the call is collected
            Ok(runs) => {
                self.in_flight = self.in_flight.saturating_sub(1);
                Ok(runs)
            }
            Err(CollectRefusal { refusal, in_flight }) => {
                let refusal = run_refusal(refusal, self.session.execution.terminally_fenced());
                if in_flight.is_none() {
                    self.in_flight = self.in_flight.saturating_sub(1);
                }
                match in_flight {
                    // the ticket is still on the device: the call and its seats are kept, and the requests are answered a
                    // fault, never contention a retry would run into a load still busy
                    Some(call) => {
                        self.stranded.push((*call, seat));
                        Err(stranded_refusal(refusal))
                    }
                    None => Err(refusal),
                }
            }
        }
    }

    fn run_many(
        &mut self,
        seat: &GraphSeatLease,
        frames: &[TensorFrame<'_>],
        bodies: &[Option<&TransientCharge>],
    ) -> ServingResult<Vec<GraphRun>> {
        if !seat.issued_by(&self.seats) {
            return Err(ServingRefusal::GraphRunFault {
                subject: "a seat of another graph",
            });
        }
        self.collect_stranded()?;
        let views: Vec<([FrameTensor<'_>; MAX_TENSORS], usize)> =
            frames.iter().map(frame_inputs).collect();
        let batch: Vec<(&[FrameTensor<'_>], Option<&TransientCharge>)> = views
            .iter()
            .zip(bodies)
            .map(|((inputs, count), body)| (inputs.get(..*count).unwrap_or_default(), *body))
            .collect();
        let current = self.source.current().map_err(ServingRefusal::GraphSource)?;
        self.session
            .run_many_on(&current, &self.graph, seat.slot(), &batch)
            .map_err(|cause| run_refusal(cause, self.session.execution.terminally_fenced()))
    }
}

#[cfg(test)]
mod tests {
    use super::Aligned;
    use super::{GraphSessionRefusal, GraphStep, is_invalid, run_refusal, sharing_declared};
    use crate::error::ServingRefusal;
    use tenta_device::plugin::Status;
    use tenta_device::plugin::error::{PluginRefusal, RefusalCode};
    use tenta_device::plugin::groups::GroupFunction;

    fn plugin(refusal: PluginRefusal) -> GraphSessionRefusal {
        GraphSessionRefusal::Plugin {
            step: GraphStep::Run,
            refusal,
        }
    }

    /// **An output's storage becomes its answer without a copy when the window starts the allocation, and by a copy when it does not; either way
    /// the answer is the first `written` bytes of the window and no more.**
    ///
    /// An answer that fills at least half of its storage keeps the whole of it, so it can go back to its graph's list; a smaller
    /// one is trimmed and never kept; an answer that leaves with its client is trimmed to its bytes
    /// ([`crate::ports::GraphRun::trimmed`]) and funded for them alone.
    ///
    /// **Mutation.** Return the whole window, return the allocation past the window's start, lose the shrink, keep a small
    /// answer's storage, trim a kept one, or lose the raw answer's trim: a case below differs.
    #[test]
    #[cfg(unix)]
    fn an_outputs_storage_becomes_its_answer_bytes() {
        let filled = || {
            let mut storage = Aligned::zeroed(64);
            for (at, byte) in storage.bytes_mut().iter_mut().enumerate() {
                *byte = at as u8 + 1;
            }
            storage
        };
        let want: Vec<u8> = (1..=40).collect();
        let storage = filled();
        let from = storage.storage.as_ptr();
        let aligned = storage.storage.as_ptr().align_offset(8) == 0;
        let answer = storage.into_bytes(40);
        assert_eq!(answer, want);
        assert!(
            answer.capacity() <= 48,
            "the allocation is trimmed to the answer"
        );
        if aligned {
            assert_eq!(
                answer.as_ptr(),
                from,
                "no copy when the window starts the allocation"
            );
            // the keep road: at least half of the window answered keeps the whole storage, less than half is trimmed
            let storage = filled();
            let from = storage.storage.as_ptr();
            let (answer, kept) = storage.into_kept_bytes(32);
            assert!(kept, "half of the window");
            assert_eq!(
                (answer.as_ptr(), answer.capacity()),
                (from, 72),
                "the whole storage"
            );
            assert_eq!(answer, want[..32]);
            let (small, kept) = filled().into_kept_bytes(31);
            assert!(!kept, "less than half");
            assert_eq!(small, want[..31]);
            assert!(small.capacity() <= 39, "trimmed to the answer");
            let account = std::sync::Arc::new(crate::graph_charges::GraphCharges::new(1 << 20));
            let run = crate::ports::GraphRun {
                outputs: vec![super::HostTensor {
                    dtype: 1,
                    dims: vec![8],
                    bytes: answer,
                }],
                alignment_copies: 0,
                run_wall: std::time::Duration::ZERO,
                funding: account.reserve_transient(4096).expect("a reservation"),
                kept: None,
            };
            let run = run.trimmed();
            assert_eq!(run.outputs[0].bytes, want[..32]);
            assert!(
                run.outputs[0].bytes.capacity() <= 40,
                "a raw answer is trimmed to its bytes"
            );
            assert_eq!(
                run.funding.bytes(),
                super::answer_transient_bytes(&run.outputs),
                "and funded for them"
            );
        }
        let shifted = Aligned {
            storage: (0..72).collect(),
            offset: 3,
            len: 64,
        };
        let answer = shifted.into_bytes(10);
        assert_eq!(answer, (3..13).collect::<Vec<u8>>());
        assert_eq!(Aligned::zeroed(16).into_bytes(0), Vec::<u8>::new());
    }

    /// **A graph keeps its output storage for its next runs, to its bound and no further**: the priced bytes are the seats times
    /// every port's storage; a buffer given back is the one the next take of its capacity answers, cleared of its stale bytes; a
    /// shelf never holds more than its seats times its ports; a buffer of any other capacity is dropped, not kept; a closed list
    /// keeps nothing.
    ///
    /// **Mutations.** Let `take` ignore the shelves, drop the bound on a shelf, keep a buffer by its length rather than its
    /// capacity, skip the clear, or let `close` keep the shelves: a case below differs.
    #[test]
    fn a_graph_keeps_its_output_storage_to_its_bound() {
        use super::KeptOutputs;
        // two ports of 16 bytes share a shelf, one of 40 has its own; three seats
        let (kept, bytes) = KeptOutputs::for_ports(&[16, 40, 16], 3).expect("the shelves");
        assert_eq!(
            bytes,
            3 * ((16 + 8) + (40 + 8) + (16 + 8)),
            "the bound, priced"
        );
        assert_eq!(kept.kept(), 0, "nothing is kept before a run");
        assert!(kept.take(24).is_none(), "an empty list: the run allocates");

        // a given-back buffer is the next take's, and its stale bytes are cleared
        let mut first = Aligned::zeroed(16);
        first.bytes_mut().fill(0xA5);
        let (answer, kept_whole) = first.into_kept_bytes(12);
        assert!(kept_whole);
        let pointer = answer.as_ptr();
        kept.give_back(answer);
        assert_eq!(kept.kept(), 1);
        let again = Aligned::cleared(kept.take(24).expect("the kept storage"), 16);
        assert_eq!(
            again.storage.as_ptr(),
            pointer,
            "the same storage, no allocation"
        );
        assert_eq!(again.bytes(), &[0_u8; 16], "no stale byte is visible");
        assert_eq!(
            again.storage.len(),
            24,
            "the whole window and its alignment"
        );
        assert_eq!(kept.kept(), 0);

        // the bound: three seats of two 16-byte ports, three of the 40-byte one
        for _ in 0..10 {
            kept.give_back(Aligned::zeroed(16).into_bytes(16));
            kept.give_back(Aligned::zeroed(40).into_kept_bytes(20).0);
        }
        assert_eq!(kept.kept(), 6 + 3, "never past the seats of each port");

        // another capacity is never kept, nor is a trimmed answer
        let before = kept.kept();
        for _ in 0..4 {
            kept.take(24);
        }
        let after_takes = kept.kept();
        assert_eq!(after_takes, before - 4);
        kept.give_back(Aligned::zeroed(17).into_bytes(17));
        kept.give_back(vec![0_u8; 24 - 1]);
        let (small, kept_whole) = Aligned::zeroed(16).into_kept_bytes(7);
        assert!(!kept_whole, "less than half of its port");
        kept.give_back(small);
        assert_eq!(kept.kept(), after_takes, "a capacity of no port is dropped");

        // a graph without a detection profile: no sets, nothing priced, nothing kept
        let (none, priced) = KeptOutputs::for_ports(&[16, 40], 0).expect("the shelves");
        assert_eq!(priced, 0);
        none.give_back(Aligned::zeroed(16).into_bytes(16));
        assert_eq!(none.kept(), 0, "a graph with no sets keeps nothing");
        assert!(none.take(24).is_none());

        // closed with the load's charge: nothing kept, nothing kept again
        kept.close();
        assert_eq!(kept.kept(), 0);
        kept.give_back(Aligned::zeroed(16).into_bytes(16));
        assert_eq!(kept.kept(), 0, "a closed list keeps nothing");
    }

    /// **A small answer from a large port is funded at its written bytes and never kept; a full one keeps its whole storage**
    /// (a dynamic-shape detector's small image): the call's answers cut an output that fills less than half of its storage to its
    /// bytes, funded for them alone, and that storage never reaches the list; an output that fills it is funded for the whole
    /// storage until its output half gives it back, and is kept.
    ///
    /// **Mutations.** Keep every answer's storage whole, fund the kept one at its bytes alone, or give a trimmed buffer back by its
    /// length: a figure below differs.
    #[test]
    fn a_small_answer_is_funded_at_its_bytes_and_never_kept() {
        use super::{GraphCallInFlight, GraphSession, KeptOutputs, answer_transient_bytes};
        let (kept, _) = KeptOutputs::for_ports(&[4096, 64], 1).expect("the shelves");
        let kept = std::sync::Arc::new(kept);
        let account = std::sync::Arc::new(crate::graph_charges::GraphCharges::new(1 << 30));
        let call = GraphCallInFlight {
            slot: 0,
            ticket: None,
            // a 4,096-byte port answered 100 bytes, a 64-byte port answered whole
            rows: vec![vec![(1, vec![25], 100), (1, vec![16], 64)]],
            output_storage: vec![vec![Aligned::zeroed(4096), Aligned::zeroed(64)]],
            alignment_copies: vec![0],
            fundings: vec![account.reserve_transient(1 << 20).expect("a reservation")],
            started: std::time::Instant::now(),
        };
        let mut runs = GraphSession::answers_of(&kept, call).expect("the answers");
        let run = runs.pop().expect("one run");
        let (small, full) = (&run.outputs[0], &run.outputs[1]);
        assert_eq!((small.bytes.len(), full.bytes.len()), (100, 64));
        assert!(small.bytes.capacity() <= 108, "the small answer is trimmed");
        let full_whole = full.bytes.capacity() as u64;
        assert_eq!(
            run.funding.bytes(),
            answer_transient_bytes(&run.outputs) + (full_whole - 64),
            "the small answer's bytes, the full one's whole storage"
        );
        assert_eq!(account.transient(), run.funding.bytes());
        let crate::ports::GraphRun {
            outputs, funding, ..
        } = run;
        for output in outputs {
            kept.give_back(output.bytes);
        }
        drop(funding);
        assert_eq!(kept.kept(), 1, "only the full answer's storage is kept");
        assert!(
            kept.take(4096 + 8).is_none(),
            "the small answer's storage is not"
        );
        assert!(kept.take(64 + 8).is_some());
        assert_eq!(account.transient(), 0);
    }

    /// **A graph that keeps nothing answers as it always did**: a load bound to no detection (the OCR recognizer, a speech graph,
    /// a `/v1/tensors` graph) has shelves of no room, so even a full answer is trimmed and funded at its own bytes.
    ///
    /// **Mutation.** Take the keep road whatever the shelves' room: the full answer keeps its storage's whole capacity and its
    /// funding counts it, and the assertions below fail.
    #[test]
    fn a_graph_that_keeps_nothing_funds_its_answers_at_their_bytes() {
        use super::{GraphCallInFlight, GraphSession, KeptOutputs, answer_transient_bytes};
        let (kept, priced) = KeptOutputs::for_ports(&[4096], 0).expect("the shelves");
        assert_eq!(priced, 0);
        let kept = std::sync::Arc::new(kept);
        let account = std::sync::Arc::new(crate::graph_charges::GraphCharges::new(1 << 30));
        let call = GraphCallInFlight {
            slot: 0,
            ticket: None,
            // a 4,096-byte port answered 4,000 bytes: past half, so a keeping graph would keep it whole
            rows: vec![vec![(1, vec![1000], 4000)]],
            output_storage: vec![vec![Aligned::zeroed(4096)]],
            alignment_copies: vec![0],
            fundings: vec![account.reserve_transient(1 << 20).expect("a reservation")],
            started: std::time::Instant::now(),
        };
        let mut runs = GraphSession::answers_of(&kept, call).expect("the answers");
        let run = runs.pop().expect("one run");
        assert_eq!(run.outputs[0].bytes.len(), 4000);
        assert!(
            run.outputs[0].bytes.capacity() <= 4000 + 8,
            "the answer is trimmed"
        );
        assert_eq!(run.funding.bytes(), answer_transient_bytes(&run.outputs));
        let crate::ports::GraphRun {
            outputs, funding, ..
        } = run;
        for output in outputs {
            kept.give_back(output.bytes);
        }
        drop(funding);
        assert_eq!(kept.kept(), 0);
        assert_eq!(account.transient(), 0);
    }

    /// **A graph file is known by its class**: every detection profile serves a class of [`GRAPH_CLASSES`], no two the same
    /// class, and a file that is no graph, or a graph of no class, names no profile (ADR-0070 extended to `onnx-graph`).
    ///
    /// **Mutation.** Give a profile a class no rule lists, two profiles one class, or answer the first profile for any file: an
    /// assertion below fails.
    ///
    /// [`GRAPH_CLASSES`]: tenta_tensor_processors::graph_classes::GRAPH_CLASSES
    #[test]
    fn a_graph_file_names_its_detection_profile_by_its_class() {
        use tenta_tensor_processors::graph_classes::GRAPH_CLASSES;
        for (index, profile) in super::DETECTION_PROFILES.iter().enumerate() {
            assert!(
                GRAPH_CLASSES.iter().any(|rule| rule.class == profile.class),
                "{}",
                profile.name
            );
            assert!(
                super::DETECTION_PROFILES[..index]
                    .iter()
                    .all(|earlier| earlier.class != profile.class),
                "{}",
                profile.name
            );
        }
        assert_eq!(
            super::recognised(b"a graph file no profile lists"),
            Ok(super::Recognised::Raw(None))
        );
    }

    /// YuNet's pinned staging (one seat) plus its geometry blocks: the host part without a queue.
    const YUNET_HOST_PART: u64 = 5_476_800;
    /// The AMD queue's host bytes: 8 MiB ring, 4 KiB descriptor, 4 KiB signal, the context-save area.
    const AMD_QUEUE: u64 = (8 << 20) + 8192 + 30_765_056;

    fn yunet_program() -> tenta_schedule::graph::GraphProgram {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../reference/tests/fixtures/s3-onnx/heads/yunet.bin"
        ))
        .expect("the YuNet head");
        let (descriptor, _) = super::profile().expect("profile");
        let (head, _) =
            super::decode_onnx_graph_head(&bytes, &descriptor, &super::OnnxGraphParseLimits::FIXED)
                .expect("a decoded head");
        tenta_schedule::graph::admit(1, &head, &tenta_schedule::graph::GPU_F32_REALIZATIONS, 1)
            .expect("an admitted program")
    }

    /// **A graph family loads with its table's seats and call width, cut to what the admission
    /// allows** (G1): NVIDIA, AMD and the Apple GPU take their rows of the measured table (and
    /// NVIDIA recognition at 8 seats); the CPU keeps one seat and widens only the recognition
    /// call; a file no family lists keeps one of each. The table is an upper bound: a call wider than
    /// `GRAPH_WORK_CAP / work_per_request` is cut to that figure and the seats to two calls in flight of that
    /// figure (a seat adds no work to a call), a request for one is left alone, and a head the shared admission does not plan keeps
    /// what was asked.
    ///
    /// **Mutation.** Take the table for every backend, drop the width's cut, cut the seats, or cut a (1, 1) load: a
    /// figure below changes.
    #[test]
    fn a_family_loads_with_its_table_cut_to_what_the_admission_allows() {
        use super::Recognised;
        use tenta_tensor_processors::{Form, Profiled, YUNET};
        let export = |profile: &'static super::Profile| {
            Recognised::Detector(Profiled {
                profile,
                form: Form::Export,
            })
        };
        let picked = Recognised::Recognizer { picked: true };
        let nvidia = super::NVIDIA_REALIZATION_ID;
        let amd = super::AMD_REALIZATION_ID;
        assert_eq!(super::family_of(picked, nvidia), (8, 8));
        assert_eq!(super::family_of(picked, amd), (1, 8));
        // each backend's own detectors, and every row's names are profiles
        let wide = |realization: &str| -> Vec<&str> {
            super::DETECTION_PROFILES
                .iter()
                .filter(|profile| super::family_of(export(profile), realization) == (4, 4))
                .map(|profile| profile.name)
                .collect()
        };
        assert_eq!(
            wide(nvidia),
            [
                "yunet-v1",
                "yolox-v1",
                "ppocr-det-v1",
                "yolo-face-v1",
                "yolo-pose-v1",
                "movenet-v1",
                "mediapipe-palm-v1",
                "mediapipe-hand-v1"
            ]
        );
        assert_eq!(
            wide(amd),
            [
                "yolox-v1",
                "yolo-face-v1",
                "yolo-pose-v1",
                "hsemotion-v1",
                "movenet-v1",
                "mediapipe-palm-v1",
                "mediapipe-hand-v1"
            ]
        );
        let apple = super::APPLE_GPU_REALIZATION_ID;
        assert_eq!(wide(apple), ["yunet-v1", "scrfd-v1", "yolo-pose-v1"]);
        let eight: Vec<&str> = super::DETECTION_PROFILES
            .iter()
            .filter(|profile| super::family_of(export(profile), apple) == (8, 8))
            .map(|profile| profile.name)
            .collect();
        assert_eq!(
            eight,
            [
                "yolox-v1",
                "yolo-face-v1",
                "hsemotion-v1",
                "mediapipe-palm-v1",
                "mediapipe-hand-v1"
            ]
        );
        assert_eq!(super::family_of(picked, apple), (1, 8));
        for (index, (realization, width, names)) in super::OVERLAPPED_DETECTORS.iter().enumerate() {
            assert!((2..=8).contains(width), "{realization}");
            for name in *names {
                // one row a detector on a backend
                assert!(
                    super::OVERLAPPED_DETECTORS[..index]
                        .iter()
                        .all(|(other, _, earlier)| other != realization || !earlier.contains(name)),
                    "{realization} {name}"
                );
                assert!(
                    super::DETECTION_PROFILES
                        .iter()
                        .any(|profile| profile.name == *name),
                    "{name}"
                );
            }
        }
        let cpu = super::CPU_REALIZATION_ID;
        for profile in super::DETECTION_PROFILES {
            assert_eq!(
                super::family_of(export(profile), cpu),
                (1, 1),
                "{}",
                profile.name
            );
        }
        assert_eq!(super::family_of(export(&super::PPOCR_DET), apple), (1, 1));
        for realization in [nvidia, amd, apple] {
            assert_eq!(super::family_of(Recognised::Raw(None), realization), (1, 1));
        }
        assert_eq!(super::family_of(picked, cpu), (1, 8));
        assert_eq!(super::family_of(export(&YUNET), cpu), (1, 1));
        // the cut, on the YuNet head
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../reference/tests/fixtures/s3-onnx/heads/yunet.bin"
        ))
        .expect("the YuNet head");
        let (descriptor, _) = super::profile().expect("profile");
        let (head, _) =
            super::decode_onnx_graph_head(&bytes, &descriptor, &super::OnnxGraphParseLimits::FIXED)
                .expect("a decoded head");
        let work = yunet_program().work_per_request;
        assert!(work > 0);
        let most = u32::try_from(tenta_schedule::graph::GRAPH_WORK_CAP / work)
            .unwrap_or(u32::MAX)
            .max(1);
        assert_eq!(
            super::admitted_width(&head, 1, 1, "any"),
            (1, 1),
            "one is never touched"
        );
        assert_eq!(
            super::admitted_width(&head, 4, 4, "any"),
            (4.min(2 * most), 4.min(most))
        );
        assert_eq!(
            super::admitted_width(&head, 2 * most, u32::MAX, "any"),
            (2 * most, most),
            "the width is cut to the cap, the seats to two calls of it"
        );
        assert_eq!(
            super::admitted_width(&head, u32::MAX, 2, "any"),
            (2 * most, 2.min(most)),
            "the seats are cut to two calls at the cap"
        );
        assert!(
            u64::from(most) * work <= tenta_schedule::graph::GRAPH_WORK_CAP,
            "the cut width keeps a call inside the bound"
        );
    }

    /// **The queue's host bytes join the two-tier host formula by backend kind** (S6-AMD-2 PM
    /// decision): an AMD load holds its queue's bytes more than the CPU or Apple figure, which stay at
    /// the pinned staging and geometry; the reservation refunds whole on release, and a host
    /// limit one byte under the AMD figure refuses by the host tier naming it. NVIDIA, which stages
    /// nothing on the host, is charged no host bytes.
    ///
    /// **Mutation.** Drop the constant, charge it to every backend, share it across envelopes,
    /// stop sharing it on AMD, or charge NVIDIA the staging: a figure below changes.
    #[test]
    fn an_amd_load_charges_its_queue_host_bytes_and_refunds_them() {
        use crate::graph_charges::{GraphAccountLimits, GraphCharges, GraphTier};
        use std::sync::Arc;
        let program = yunet_program();
        let amd = super::two_tier_host_bytes(&program, 1, "amd-gfx1201").expect("figure");
        assert_eq!(amd, YUNET_HOST_PART + AMD_QUEUE);
        for other in ["cpu", "apple-gpu"] {
            assert_eq!(
                super::two_tier_host_bytes(&program, 1, other),
                Some(YUNET_HOST_PART),
                "{other}"
            );
        }
        // NVIDIA's ports live inside the seat's device buffer: no host staging is charged for them
        assert_eq!(
            super::two_tier_host_bytes(&program, 1, "nvidia-cuda"),
            Some(0)
        );
        let limited = |host| {
            Arc::new(GraphCharges::of_limits(GraphAccountLimits {
                host,
                device: Some(1 << 40),
            }))
        };
        // Held and refunded.
        let charges = limited(amd);
        let charge = charges.check_and_charge(amd, 0).expect("fits exactly");
        assert_eq!(charges.charged(), amd);
        assert!(charges.refund(charge).is_ok());
        assert_eq!(charges.charged(), 0);
        // **One queue per envelope** (ADR-0039 amendment of 2026-11-02): eleven AMD loads of one
        // envelope, as the Supertonic voice makes, hold the queue once; a second envelope holds
        // its own; the CPU and Apple GPU share nothing, so each of their loads keeps its figure.
        let envelope = |tenant| super::SecurityEnvelope {
            security_context: 7,
            tenant,
        };
        assert_eq!(super::shared_queue_of("cpu", envelope(1)), None);
        assert_eq!(super::shared_queue_of("apple-gpu", envelope(1)), None);
        let (key, queue) = super::shared_queue_of("amd-gfx1201", envelope(1)).expect("shared");
        assert_eq!(queue, AMD_QUEUE);
        let (other_key, _) = super::shared_queue_of("amd-gfx1201", envelope(2)).expect("shared");
        assert_ne!(key, other_key);
        let voice = limited(1 << 40);
        let loads: Vec<_> = (0..11)
            .map(|_| {
                let mut charge = voice
                    .reserve_transient(amd)
                    .expect("pinned")
                    .into_held(0, 0)
                    .map_err(|(refusal, _)| refusal)
                    .expect("fits");
                assert!(voice.hold_queue(&mut charge, key, queue));
                charge
            })
            .collect();
        assert_eq!(voice.charged(), 11 * YUNET_HOST_PART + AMD_QUEUE);
        assert_eq!(voice.transient(), 0);
        let mut stranger = voice
            .reserve_transient(amd)
            .expect("pinned")
            .into_held(0, 0)
            .map_err(|(refusal, _)| refusal)
            .expect("fits");
        assert!(voice.hold_queue(&mut stranger, other_key, queue));
        assert_eq!(voice.charged(), 12 * YUNET_HOST_PART + 2 * AMD_QUEUE);
        assert!(voice.refund(stranger).is_ok());
        for charge in loads {
            assert!(voice.refund(charge).is_ok());
        }
        assert_eq!((voice.charged(), voice.fault()), (0, None));
        // One byte short refuses by name; the CPU figure would have fit.
        let short = limited(amd - 1);
        let refusal = short
            .reserve_transient(amd)
            .map(drop)
            .expect_err("too small");
        assert_eq!(
            (refusal.tier, refusal.demand, refusal.limit),
            (GraphTier::Host, amd, amd - 1)
        );
        assert!(refusal.exceeds_room());
        assert_eq!((short.charged(), short.transient()), (0, 0));
        assert!(short.reserve_transient(YUNET_HOST_PART).is_ok());
    }

    /// **The worker pool is charged once, as held memory** (slice C): the charge is the
    /// process-wide pool's held bytes, refunded whole; an account too small for them refuses, and
    /// a second call finds the same pool (the same bytes, nothing new created).
    ///
    /// **Mutations.** Charge nothing, or charge it as a transient: the held figure differs.
    #[test]
    fn the_worker_pool_is_charged_once_as_held_memory() {
        let account = crate::graph_charges::GraphCharges::new(1 << 40);
        let (pool, charge) = super::charge_worker_pool(&account).expect("fits");
        let held = pool.held_bytes() as u64;
        assert!(pool.stats().workers >= 1 && held > 0, "{pool:?}");
        assert_eq!(account.charged(), held);
        assert_eq!(account.transient(), 0);
        assert!(std::ptr::eq(pool, tenta_cpu_simd::WorkerPool::global()));
        assert!(account.refund(charge).is_ok());
        assert_eq!(account.charged(), 0);
        let small = crate::graph_charges::GraphCharges::new(held - 1);
        let refused = super::charge_worker_pool(&small).expect_err("does not fit");
        assert!(refused.exceeds_room(), "{refused:?}");
        assert_eq!(small.charged(), 0);
    }

    /// **The construction is funded per field and per materialized byte** (S4d construction
    /// review, rounds 1–3), literally: every derived limit is in proportion to the pre-scanned
    /// fields; the pre-scan counts the messages the reader reads and not the payload bytes that
    /// merely parse; the materialized term is the bound of the scanned values; a 110 MB document
    /// with the largest real structure fits a 1 GiB graph quota beside its own held weights, at
    /// under a third of the measured envelope it replaces (`8 × document + 16 MiB`); nothing
    /// overflows.
    ///
    /// **Mutation.** Drop the per-field or the materialized term, or let a derived limit drift
    /// from its ratio: a literal below changes.
    #[test]
    fn the_construction_is_funded_per_field_and_per_materialized_byte() {
        use super::{
            construction_allowance, construction_bytes, construction_scan,
            construction_transient_bytes,
        };
        let small = construction_allowance(1_000, 5_000);
        assert_eq!(
            (small.fields, small.head_bytes, small.materialized_bytes),
            (1_000, 128_000 + 65_536, 5_000)
        );
        assert_eq!(
            (
                small.construction.objects,
                small.construction.text_bytes,
                small.construction.shape_slots,
                small.construction.work
            ),
            (
                4_000 + 4_096,
                64_000 + 65_536,
                2_000 + 4_096,
                tenta_graph::ConstructionBudget::DEFAULT_LIMITS.work
            )
        );
        assert_eq!(
            construction_bytes(1_000, 5_000),
            1_048_576 + 1_024_000 + 5_000
        );
        // The pre-scan counts the document's own fields: a one-field model; a graph holding a
        // one-field node; an initializer whose four `raw_data` bytes read as two fields are one
        // field and four raw bytes.
        assert_eq!(construction_scan(&[0x08, 0x01]).fields, 1);
        assert_eq!(
            construction_scan(&[0x3a, 0x04, 0x0a, 0x02, 0x08, 0x01]).fields,
            3
        );
        let raw = construction_scan(&[0x3a, 0x08, 0x2a, 0x06, 0x4a, 0x04, 0x08, 0x01, 0x10, 0x02]);
        assert_eq!((raw.fields, raw.raw_bytes), (3, 4));
        assert_eq!(
            construction_transient_bytes(&[0x08, 0x01]),
            1_048_576 + 1_024
        );
        assert_eq!(
            construction_transient_bytes(&[
                0x3a, 0x08, 0x2a, 0x06, 0x4a, 0x04, 0x08, 0x01, 0x10, 0x02
            ]),
            1_048_576 + 3 * 1_024 + 4
        );
        let document = 110_000_000_u64;
        let fields = 62_614;
        assert!(construction_bytes(fields, document) + document < 1 << 30);
        assert!(8 * document + (16 << 20) > 3 * construction_bytes(fields, document));
        assert_eq!(construction_bytes(u64::MAX, 0), u64::MAX);
        assert_eq!(construction_allowance(u64::MAX, 0).head_bytes, u64::MAX);
    }

    /// A run's reservation refused by contention is retryable; one that could not fit even with
    /// every transient given back is never told to retry (S4d review finding 1); a faulted
    /// account's refusal is its own kind (round 3, F4).
    ///
    /// **Mutation.** Drop the `exceeds_room` arm: the permanent case answers 429. Map a faulted
    /// account to `HostTier`: the closed case answers `GraphMemoryBusy`.
    #[test]
    fn only_contention_for_run_memory_is_retryable() {
        use crate::graph_charges::HostTierRefusal;
        let contended = HostTierRefusal {
            demand: 10,
            charged: 95,
            held: 80,
            limit: 100,
            fault: None,
            tier: crate::graph_charges::GraphTier::Host,
        };
        let permanent = HostTierRefusal {
            demand: 21,
            charged: 80,
            held: 80,
            limit: 100,
            fault: None,
            tier: crate::graph_charges::GraphTier::Host,
        };
        let busy = run_refusal(GraphSessionRefusal::HostTier(contended), false);
        assert_eq!(busy, ServingRefusal::GraphMemoryBusy(contended));
        assert_eq!(
            (busy.http_status(), busy.retry_after_seconds()),
            (429, Some(1))
        );
        let fault = run_refusal(GraphSessionRefusal::HostTier(permanent), false);
        assert!(
            matches!(fault, ServingRefusal::GraphRunFault { .. }),
            "{fault:?}"
        );
        assert_eq!(
            (fault.http_status(), fault.retry_after_seconds()),
            (500, None)
        );
        // A faulted account's refusal is its own kind, at the session and at the entry (S4d
        // round 3, F4): never a capacity refusal, never retryable.
        let double = crate::graph_charges::AccountFault {
            which: "transient",
            figure: 20,
            bytes: 25,
        };
        let closed = HostTierRefusal {
            fault: Some(double),
            ..contended
        };
        assert!(matches!(
            GraphSessionRefusal::account(closed),
            GraphSessionRefusal::AccountFaulted(fault) if fault == double
        ));
        assert!(matches!(
            GraphSessionRefusal::account(contended),
            GraphSessionRefusal::HostTier(refusal) if refusal == contended
        ));
        let refused = run_refusal(GraphSessionRefusal::account(closed), false);
        assert_eq!(refused, ServingRefusal::GraphAccountFaulted(double));
        assert_eq!(
            (refused.http_status(), refused.retry_after_seconds()),
            (500, None)
        );
    }

    /// **The outputs of the pick recognizer are `int64` then `f32`, each `[batch, steps, 1]`**; swapped types, another rank, a last extent that is not 1, one output or
    /// three are not.
    ///
    /// **Mutation.** Drop any one clause of `pick_outputs`: the case that clause refuses is accepted.
    #[test]
    fn the_pick_outputs_are_int64_then_f32_of_batch_steps_one() {
        use super::{GRAPH_DTYPE_F32 as F32, GRAPH_DTYPE_I64 as I64, GraphPortRepr, pick_outputs};
        let port = |dtype: u32, rank: u32, last: u64| {
            let mut port = GraphPortRepr {
                struct_size: std::mem::size_of::<GraphPortRepr>(),
                role: 1,
                pair: 0,
                dtype,
                rank,
                min: [1; 8],
                max: [160; 8],
                symbol: [0; 8],
                value_dependent: 0,
                reserved: 0,
            };
            port.min[2] = last;
            port.max[2] = last;
            port
        };
        let (ids, values) = (port(I64, 3, 1), port(F32, 3, 1));
        assert!(pick_outputs(&[ids, values]));
        assert!(!pick_outputs(&[values, ids]), "swapped");
        assert!(!pick_outputs(&[port(I64, 2, 1), values]), "rank of the ids");
        assert!(!pick_outputs(&[ids, port(F32, 4, 1)]), "rank of the values");
        assert!(
            !pick_outputs(&[port(I64, 3, 2), values]),
            "last extent of the ids"
        );
        assert!(
            !pick_outputs(&[ids, port(F32, 3, 18385)]),
            "last extent of the values (the softmax)"
        );
        assert!(
            !pick_outputs(&[values]) && !pick_outputs(&[]),
            "one output or none"
        );
        assert!(!pick_outputs(&[ids, values, values]), "three outputs");
    }

    /// **A listed detector is loaded with a byte input where its backend's row names it, once, and stays its profile's**
    /// (ADR-0045 amendment of 2026-11-30, decision 8): YuNet's file comes back edited for AMD (a port of bytes, the structure its
    /// profile lists) and as it was read for a backend with no row; the edited file is not edited again; its family's seats
    /// and its profile are the source file's. Every row names a backend whose admission table
    /// takes a port of bytes and profiles that exist.
    ///
    /// **Mutation.** Give every backend the row, edit an edited file again, or name a backend whose table refuses the port:
    /// an assertion fails.
    #[test]
    fn a_listed_detector_takes_a_byte_input_by_its_backends_row() {
        use super::Recognised;
        use tenta_tensor_processors::{Form, Profiled, YUNET};
        let yunet = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../model-runtime/tests/fixtures/models/face_detection_yunet_2023mar.onnx"
        ))
        .expect("the YuNet file");
        let (amd, nvidia, apple) = (
            "amd-gfx1201",
            super::NVIDIA_REALIZATION_ID,
            super::APPLE_GPU_REALIZATION_ID,
        );
        let account = std::sync::Arc::new(super::GraphCharges::new(1 << 40));
        let file = |bytes: &Vec<u8>, realization: &str| {
            super::graph_file(bytes.clone(), realization, &account).expect("read")
        };
        let read = file(&yunet, amd);
        let edited = read.bytes.clone();
        assert!(!read.picked);
        assert_eq!(read.profile, Some("yunet-v1"));
        let served = |form| {
            Recognised::Detector(Profiled {
                profile: &YUNET,
                form,
            })
        };
        assert_eq!(super::recognised(&edited), Ok(served(Form::Bytes)));
        assert_eq!(super::recognised(&yunet), Ok(served(Form::Export)));
        assert_eq!(
            file(&edited, amd),
            read,
            "an edited file is not edited again, and is the source's family and profile"
        );
        assert_eq!(
            file(&yunet, nvidia).bytes,
            edited,
            "a second backend's row writes the same file"
        );
        assert_eq!(
            file(&yunet, apple).bytes,
            edited,
            "a third backend's row writes the same file"
        );
        assert_eq!(file(&yunet, "cpu").bytes, yunet, "a backend with no row");
        for realization in [amd, nvidia, apple, "cpu"] {
            assert_eq!(
                file(&edited, realization).family,
                file(&yunet, realization).family,
                "{realization}"
            );
        }
        assert_eq!(
            (account.transient(), account.charged()),
            (0, 0),
            "each read's reservation is given back"
        );
        let nvidias = super::BYTE_INPUT_DETECTORS
            .iter()
            .find(|(backend, _)| *backend == nvidia)
            .expect("NVIDIA's row")
            .1;
        assert_eq!(
            nvidias,
            [
                "ppocr-det-v1",
                "yolo-pose-v1",
                "yolo-face-v1",
                "yolox-v1",
                "yunet-v1",
                "scrfd-v1",
                "movenet-v1",
                "mediapipe-hand-v1"
            ],
            "the detectors measured on sm_86, and MoveNet's and the hand landmarks' cuts on the GB10"
        );
        // the Apple GPU's row: the graphs it measured faster; YOLOX-tiny did not and keeps the tensor
        let by_bytes = |realization: &str| -> Vec<&str> {
            super::DETECTION_PROFILES
                .iter()
                .filter(|profile| super::takes_byte_input(profile, realization))
                .map(|profile| profile.name)
                .collect()
        };
        assert_eq!(
            by_bytes(super::APPLE_GPU_REALIZATION_ID),
            [
                "yunet-v1",
                "scrfd-v1",
                "ppocr-det-v1",
                "yolo-face-v1",
                "yolo-pose-v1",
                "hsemotion-v1",
                "mediapipe-palm-v1",
                "mediapipe-hand-v1"
            ]
        );
        // AMD's row: every detector it measured, MoveNet's cut file included (its served cells, 2026-12-01)
        for name in ["movenet-v1", "mediapipe-palm-v1", "mediapipe-hand-v1"] {
            assert!(
                by_bytes(super::AMD_REALIZATION_ID).contains(&name),
                "{name}"
            );
        }
        // NVIDIA's row: MoveNet's and the hand landmarks' cut files by the GB10's served cells (2026-12-01); the palm detector's gained
        // nothing there (its four seats did) and keeps the tensor
        for name in ["movenet-v1", "mediapipe-hand-v1"] {
            assert!(
                by_bytes(super::NVIDIA_REALIZATION_ID).contains(&name),
                "{name}"
            );
        }
        assert!(!by_bytes(super::NVIDIA_REALIZATION_ID).contains(&"mediapipe-palm-v1"));
        assert_eq!(by_bytes("cpu"), [""; 0]);
        for (backend, names) in super::BYTE_INPUT_DETECTORS {
            assert!(
                tenta_schedule::graph::backend_realizations(backend)
                    .port_dtypes
                    .contains(&tenta_device::plugin::graph::GRAPH_DTYPE_BYTE),
                "{backend}: its table takes a port of bytes"
            );
            for name in names {
                // a row's profile lists the byte form, so the row is what the backend is given
                assert!(
                    super::DETECTION_PROFILES
                        .iter()
                        .any(|profile| profile.name == *name && profile.byte_structure.is_some()),
                    "{backend} {name}"
                );
            }
        }
    }

    /// **A classifier is a detection profile with its own rows** (ADR-0045 amendment of 2026-11-30, a classifier's answer): HSEmotion's export and
    /// its byte form are both `hsemotion-v1`; a load of either binds the free batch symbol to 1, one image a run; AMD and the Apple GPU load it
    /// with four seats and a call as wide, a backend with no row with one; and every name a row of the three tables lists is a listed profile.
    ///
    /// **Mutations.** Take `hsemotion-v1` out of `DETECTION_PROFILES`, out of `PROFILE_SYMBOLS`, or out of AMD's row of
    /// `OVERLAPPED_DETECTORS` or `BYTE_INPUT_DETECTORS`; bind the batch symbol to the frame side.
    #[test]
    fn a_classifier_is_a_detection_profile_with_its_own_rows() {
        let profile = &tenta_tensor_processors::HSEMOTION;
        let amd = super::AMD_REALIZATION_ID;
        for form in [
            tenta_tensor_processors::Form::Export,
            tenta_tensor_processors::Form::Bytes,
        ] {
            let what =
                super::Recognised::Detector(tenta_tensor_processors::Profiled { profile, form });
            assert_eq!(super::family_of(what, amd), (4, 4));
            assert_eq!(super::family_of(what, "cpu"), (1, 1));
        }
        assert_eq!(
            super::profile_bindings(profile),
            [("batch_size".to_owned(), 1)]
        );
        assert!(super::takes_byte_input(profile, amd));
        assert!(!super::takes_byte_input(profile, "cpu"));
        let listed = |name: &str| {
            super::DETECTION_PROFILES
                .iter()
                .any(|profile| profile.name == name)
        };
        for (name, _) in super::PROFILE_SYMBOLS {
            assert!(listed(name), "{name}");
        }
        for (backend, _, names) in super::OVERLAPPED_DETECTORS {
            for name in names {
                assert!(listed(name), "{backend} {name}");
            }
        }
        for (backend, names) in super::BYTE_INPUT_DETECTORS {
            for name in names {
                assert!(listed(name), "{backend} {name}");
            }
        }
    }

    /// **A file that is not the pinned recognizer is loaded as it was read, and is not the pick recognizer**: a different recognition export (here a
    /// tiny model) comes back byte for byte with `picked` false, so its deployment is the raw one and `/v1/vision/ocr` refuses it by name.
    ///
    /// **Mutation.** Take the class recognition out of `graph_file`: the stub is handed to `with_device_pick`, which refuses it, and the `expect` fails.
    #[test]
    fn a_file_that_is_not_the_pinned_recognizer_is_loaded_as_it_was_read() {
        let export = vec![0x08, 0x06, 0x3a, 0x02, 0x0a, 0x00];
        let account = std::sync::Arc::new(super::GraphCharges::new(1 << 40));
        let read =
            super::graph_file(export.clone(), "amd-gfx1201", &account).expect("any other file");
        assert_eq!(
            (read.bytes, read.picked, read.profile),
            (export, false, None)
        );
        assert_eq!(
            super::pick_recognizer_symbols(),
            [
                ("DynamicDimension.0".to_owned(), 1),
                ("DynamicDimension.1".to_owned(), 1280)
            ]
        );
    }

    /// The fixed per-tensor bound of a run's reservation covers the real layouts of every
    /// per-tensor entry the run allocates (S4d).
    #[test]
    fn the_bookkeeping_bound_covers_every_per_tensor_entry() {
        use super::{Aligned, HostTensor, RUN_BOOKKEEPING_PER_TENSOR};
        use std::mem::size_of;
        use tenta_device::plugin::graph::{GraphOutput, GraphTensor};
        let input =
            size_of::<u64>() + size_of::<Option<Aligned>>() + size_of::<GraphTensor<'static>>();
        let output = size_of::<u64>()
            + size_of::<Aligned>()
            + size_of::<GraphOutput<'static>>()
            + size_of::<HostTensor>()
            + size_of::<[u64; 8]>();
        assert!(input as u64 <= RUN_BOOKKEEPING_PER_TENSOR, "input {input}");
        assert!(
            output as u64 <= RUN_BOOKKEEPING_PER_TENSOR,
            "output {output}"
        );
    }

    /// The run's demand is the sum of its parts, and an overflowing one is `None`.
    #[test]
    fn a_run_demand_counts_copies_outputs_answers_and_bookkeeping() {
        use super::{
            RUN_BOOKKEEPING_PER_TENSOR, RunGraphSizes, run_graph_host_staging, run_transient_bytes,
        };
        use crate::tensor_frame::FrameTensor;
        use tenta_device::plugin::hosting::HostingMode;
        let buffer = [0_u8; 48];
        let offset = buffer.as_ptr().align_offset(8);
        let aligned = &buffer[offset..offset + 17];
        let input = |bytes| FrameTensor {
            port: 0,
            dtype: 66,
            rank: 1,
            shape: [0; 8],
            bytes,
        };
        let sizes = |inputs: &[u64], capacities: &[u64]| RunGraphSizes {
            inputs: inputs.to_vec(),
            capacities: capacities.to_vec(),
        };
        let here = HostingMode::InProcess;
        // The adapter's own host bookkeeping, as `tenta-device` derives it from type sizes for
        // one request of one input and two outputs (S4d E2 review): 720 B in both modes (the
        // record clone, the ranges and the sizes), plus 656 B of lent descriptors, capacities
        // and answers in process.
        let adapter_in_process = 720 + 656;
        let own = (2 * 100 + 8) + (2 * 4 + 8) + 3 * RUN_BOOKKEEPING_PER_TENSOR + adapter_in_process;
        assert_eq!(
            run_transient_bytes(here, &[input(&aligned[..16])], &sizes(&[16], &[100, 4])),
            Some(own)
        );
        // Through a worker the bridge's staging joins it. Request: opcode, seat (72) and count
        // (84), the request's two counts (16), the input's 84 descriptor bytes and its 16 bytes,
        // two outputs of 16: 232. Reply at capacity: disposition, answered and count (20), the
        // request's count (8), two outputs of 84 descriptor bytes and their 104 bytes: 300. The
        // larger, plus the client's 64 B per request and 96 B per output: 556.
        assert_eq!(
            run_transient_bytes(
                HostingMode::WorkerProcess,
                &[input(&aligned[..16])],
                &sizes(&[16], &[100, 4])
            ),
            Some(own - adapter_in_process + 720 + 556)
        );
        assert_eq!(
            run_transient_bytes(here, &[input(&aligned[1..17])], &sizes(&[16], &[100])),
            // One output: 2 ports, 2 ranges, sizes of 2 entries (480 + 48 + 64) and in process
            // 152 + 104 + 200.
            Some(
                (16 + 8)
                    + (2 * 100 + 8)
                    + 2 * RUN_BOOKKEEPING_PER_TENSOR
                    + (2 * 192 + 2 * 24 + 48 + 2 * 8)
                    + (152 + 104 + 200)
            ),
            "a misaligned input adds its aligned copy"
        );
        assert_eq!(
            run_transient_bytes(here, &[], &sizes(&[], &[u64::MAX / 2])),
            None
        );
        // The worst run of an f32 `[4]` input and an f32 `[2]` output carries the same adapter
        // bookkeeping: 2 ports, 2 ranges and the sizes (384 + 48 + 64) in both modes, and in
        // process 152 + 104 + 200 more (S4d E2 review).
        let port = |max: u64| tenta_device::plugin::repr::GraphPortRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::GraphPortRepr>(),
            role: 0,
            pair: 0,
            dtype: 66,
            rank: 1,
            min: [max, 0, 0, 0, 0, 0, 0, 0],
            max: [max, 0, 0, 0, 0, 0, 0, 0],
            symbol: [0; 8],
            value_dependent: 0,
            reserved: 0,
        };
        // S4d E4: the worst request also holds its received frame, named with the longest name:
        // a 288-byte prefix, one 88-byte descriptor and the 16-byte payload.
        let body = 288 + 88 + 16;
        assert_eq!(
            super::frame_body_bound(super::MAX_FRAME_MODEL_NAME_BYTES, &[port(4)]),
            Some(body)
        );
        assert_eq!(
            super::frame_body_bound(5, &[port(4), port(3)]),
            Some(32 + 8 + 2 * 88 + 16 + 16),
            "a 25-byte head padded to 32, the count words, and a 12-byte payload padded to 16"
        );
        let worst_own = (16 + 8) + (2 * 8 + 8) + 2 * RUN_BOOKKEEPING_PER_TENSOR + body;
        assert_eq!(
            super::worst_run_transient_bytes(here, &[port(4)], &[port(2)]),
            Some(worst_own + 496 + 456)
        );
        assert_eq!(
            super::worst_run_transient_bytes(HostingMode::WorkerProcess, &[port(4)], &[port(2)])
                .map(|bytes| bytes - worst_own),
            run_graph_host_staging(HostingMode::WorkerProcess, &[sizes(&[16], &[8])])
                .map(|staging| staging + 496)
        );
    }

    /// **A deployment's declaration is its pins** (S4d E6, E8): the same texts give the same
    /// pins; a changed processor text or a changed configuration word (a pixel format) changes
    /// only its own pin; the two pins are hashed under different schemas.
    #[test]
    fn a_graph_declaration_pins_its_texts() {
        use super::GraphDeclaration;
        let raw = GraphDeclaration::declared("p/1 none", "c/1 seats=1").expect("pins");
        assert_eq!(
            raw,
            GraphDeclaration::declared("p/1 none", "c/1 seats=1").expect("pins")
        );
        let rgb =
            GraphDeclaration::declared("p/1 none", "c/1 seats=1 pixel_format=rgb8").expect("pins");
        let bgr =
            GraphDeclaration::declared("p/1 none", "c/1 seats=1 pixel_format=bgr8").expect("pins");
        assert_eq!(rgb.processors(), raw.processors());
        assert_ne!(rgb.configuration(), raw.configuration());
        assert_ne!(rgb.configuration(), bgr.configuration());
        let same = GraphDeclaration::declared("x", "x").expect("pins");
        assert_ne!(
            same.processors(),
            same.configuration(),
            "one text, two schemas"
        );
        let profiled = GraphDeclaration::declared("p/1 yunet-v1", "c/1 seats=1").expect("pins");
        assert_ne!(profiled.processors(), raw.processors());
        assert_eq!(profiled.configuration(), raw.configuration());
    }

    /// **The word is asked only where both predicates are declared, and only an `INVALID` refusal
    /// falls back to an unshared load** (ABI 39): a lost device, a panic or a busy plugin ends the
    /// load.
    ///
    /// **Mutation.** Let `sharing_declared` ignore bit 39, or `is_invalid` accept `DEVICE_LOST`:
    /// an undeclared backend is asked, or a fenced device is streamed to.
    #[test]
    fn the_share_word_needs_both_predicates_and_only_invalid_falls_back() {
        use tenta_device::plugin::groups::CapabilityPredicate;
        let mask = |predicates: &[CapabilityPredicate]| {
            predicates
                .iter()
                .fold(0_u64, |mask, predicate| mask | (1_u64 << predicate.bit()))
        };
        assert!(sharing_declared(mask(&[
            CapabilityPredicate::TensorGraph,
            CapabilityPredicate::SharedGraphWeights,
        ])));
        assert!(!sharing_declared(mask(&[CapabilityPredicate::TensorGraph])));
        assert!(!sharing_declared(mask(&[
            CapabilityPredicate::SharedGraphWeights
        ])));
        assert!(!sharing_declared(0));
        assert!(is_invalid(&PluginRefusal::PluginRefused {
            function: GroupFunction::ShareGraphWeights,
            status: Status::INVALID,
        }));
        assert!(is_invalid(&PluginRefusal::Bridged {
            code: RefusalCode(0),
            status: Status::INVALID,
        }));
        for status in [
            Status::BUSY,
            Status::DEVICE_LOST,
            Status::PANIC,
            Status::DENIED,
        ] {
            assert!(!is_invalid(&PluginRefusal::PluginRefused {
                function: GroupFunction::ShareGraphWeights,
                status,
            }));
        }
        assert!(!is_invalid(&PluginRefusal::PluginPanicked {
            function: GroupFunction::ShareGraphWeights,
        }));
    }

    /// **ADR-0023 at the graph port**: `BUSY`, in-process or bridged, is retryable only while the
    /// session is not terminally fenced; any other status, or a terminal `BUSY`, keeps its cause.
    ///
    /// **Mutation.** Drop `!terminal` from the first arm: the terminal case becomes `GraphBusy`.
    #[test]
    fn only_an_ordinary_busy_is_retryable() {
        let in_process = PluginRefusal::PluginRefused {
            function: GroupFunction::RunGraph,
            status: Status::BUSY,
        };
        let bridged = PluginRefusal::Bridged {
            code: RefusalCode(0),
            status: Status::BUSY,
        };
        let invalid = PluginRefusal::PluginRefused {
            function: GroupFunction::RunGraph,
            status: Status::INVALID,
        };
        for busy in [in_process, bridged] {
            assert_eq!(
                run_refusal(plugin(busy.clone()), false),
                ServingRefusal::GraphBusy(busy.clone())
            );
            assert_eq!(
                run_refusal(plugin(busy.clone()), true),
                ServingRefusal::GraphRunRefused(busy)
            );
        }
        assert_eq!(
            run_refusal(plugin(invalid.clone()), false),
            ServingRefusal::GraphRunRefused(invalid)
        );
        assert_eq!(
            run_refusal(GraphSessionRefusal::Request("answered count"), false),
            ServingRefusal::GraphRunFault {
                subject: "answered count"
            }
        );
        assert_eq!(
            ServingRefusal::GraphRunFault { subject: "slot" }.http_status(),
            500
        );
    }
}
