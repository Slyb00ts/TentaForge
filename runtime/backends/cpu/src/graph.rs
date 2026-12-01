// =============================================================================
// File: graph.rs
// Description: The CPU backend's graph loads (TF-P02-080 S3, contract section 6): group 13 for an
//              onnx-graph v1 head, group 21's begin_graph_load and run_graph, the graph memory
//              budget, verified weight writes, arenas allocated at the seal, and runs on claimed
//              slots outside the backend lock.
// Example: let answer = graph::begin(&mut backend, device, &context, &artifact, bytes, &load, ..)?;
// =============================================================================

//! **The order of a load is the contract's** (6.2): sizes and ranges, the profile, the artifact's
//! identity and the snapshot, the parse, the signature, admission, the plan, then the memory —
//! reserved before anything is allocated — and only then the weights region. The seats' arenas are
//! allocated at `seal_model`, after the host has re-checked its tier with the answered arena and
//! charged it (decision S3-4, review M-3). Both allocations are fallible (`try_reserve_exact`), so
//! a machine that cannot give the memory answers `BUSY` instead of aborting the process (review
//! N-2).
//!
//! **A run holds its slot, not the lock.** `run_graph` claims a free slot under the backend lock,
//! clones the program and the weights (`Arc`), takes the slot's arena out of the record and
//! releases the lock. It computes, then puts the arena back. While a slot is claimed, a release of
//! the model or the workspace answers `BUSY` and changes nothing, so the budget never counts
//! memory as free while a run still holds it (review M-7).
//!
//! **A run's nodes run on a pool lease** (TF-P02-092 CG2). `run_graph` takes one lease of the
//! process-wide [`tenta_cpu_simd::WorkerPool`] — at most [`GRAPH_PARTICIPANTS`] participants, the caller included,
//! fewer under load by the pool's own policy — and keeps it for every node of every request of the
//! call. A node whose work is worth it is cut into cells (blocks of output planes × bands of rows,
//! [`Grid`]) and its cells run on the participants; each cell computes its elements in the same
//! order as one whole call, so the bits do not depend on the cut or on the number of
//! participants. A small node runs on the caller alone ([`INLINE_WORK`]). Each participant stages
//! into its own scratch slot, which the seat's workspace holds for the first [`MAX_PARTICIPANTS`]
//! participants (only a direct convolution stages; it runs on at most that many, every other node on all of them) and the host charges with it, so a run allocates no scratch. The pool's own
//! memory (its threads' stacks) is the process's, not a load's: the serving process that owns
//! the pool charges it once at start-up (`tenta_serving::graph::charge_worker_pool`), so this
//! backend's ledger holds only its loads.
//!
//! **`UNSUPPORTED` only at load** (the card's invariant): admission's "this backend cannot run
//! this graph" refusals and the words this backend does not serve. A run answers `INVALID`,
//! `BUSY` or `PANIC`, never `UNSUPPORTED`; [`CpuGraphError::status`] is the single mapping and
//! `run_graph_never_answers_unsupported` checks it over every run refusal.

use crate::executor::CpuBackend;
use crate::graph_kernels::{self as kernels, AddKind, ConvParams, Dims};
use crate::graph_simd::{self as simd, GraphKernelRefusal};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_cpu_simd::pool::MAX_PARTICIPANTS;

/// The most participants one graph run may be granted, the caller included: a graph's cells are claimed one at a time from a
/// shared counter, so a slow core takes fewer of them, and a run draws its helpers from every L3 domain
/// ([`tenta_cpu_simd::WorkerPool::lease_spanning`]) when the machine has more cores than one domain. The seat workspace holds a
/// staging scratch slot for each.
pub const GRAPH_PARTICIPANTS: usize = 24;
use tenta_cpu_simd::{Cell, Grid, Isa, Lease, PlaneSplit};
use tenta_device::plugin::graph::{graph_signature_hash, graph_snapshot_hash};
use tenta_device::plugin::refusal::{BackendRefusal, ReasonRule, RefusalClass, names_word};
use tenta_device::plugin::repr::{
    ContentHashRepr, DeviceHandle, GraphLoadAnswerRepr, GraphLoadRepr, GraphOutputRepr,
    GraphPortRepr, GraphTensorRepr, ModelArtifactLoadCapabilityRepr, ModelHandle,
    ModelLoadContextRepr, ModelLoadHandle, ProfileRefRepr, SeatContextRepr, SecurityEnvelope,
    WorkspaceHandle,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{
    ExecutionManifest, LeafLedger, LeafRefusal, OnnxGraphHead, OnnxGraphParseLimits,
    ProfileDescriptor, decode_onnx_graph_head, onnx_graph_body_hash, onnx_graph_dtype_width,
    onnx_graph_identity,
};
use tenta_schedule::graph::{
    ArenaPlan, GraphNode, GraphOp, GraphProgram, GraphRefusal, RealizationTable, ValueLocation,
    admit, plan,
};

/// **The CPU's graph memory budget** (decision S3-3): the weights span, the packed convolution weights (once a span of
/// one layout) plus `seats × arena` of every live graph load, page-charged. A **policy cap, not a machine limit**: a
/// graph whose demand exceeds it is refused on any machine, and raising it is a written change with a measured need.
/// **1 GiB**, kept by the owner's decision of 2026-11-17 (ADR-0016 amendment of that date). The Supertonic-3 commit of
/// 2026-11-03 (9b8821a90) wrote "2 GiB since 2026-11-03" here (the eight graphs of the speech road measured 1.11 GB beside
/// the span-shared weights and packed regions; NVIDIA's cap is 2 GiB for the same voice, ADR-0045 amendment of 2026-11-01),
/// but the constant was never raised: a raise is still a written change with that measured need. A class quota inside the
/// device's one measured ledger, not another bank: its charges are that ledger's, and every growth is held to `MemAvailable`
/// less the resident reserve beside the models'.
pub const CPU_GRAPH_MEMORY_BYTES: u64 = 1 << 30;

/// What the CPU computes (contract 2.2): the same set the reference implements, each entry with the first `onnx-graph` profile
/// version that admits it. Mul is f32 only (the oracle computes no integer product); Concat and Slice copy bytes. The table is at
/// the latest profile version; [`RealizationTable::at`] narrows it to an older one, which `admit` does for the head it admits.
pub const CPU_GRAPH_REALIZATIONS: RealizationTable = RealizationTable {
    entries: &[
        ("Add", &[66, 80, 98], 1),
        ("ArgMax", &[66], 7),
        ("AveragePool", &[66], 4),
        ("BatchNormalization", &[66], 3),
        ("Cast", &[66, 100], 6),
        ("Clip", &[66], 6),
        ("Concat", &[66, 80, 98, 100], 2),
        ("Constant", &[66], 7),
        ("ConstantOfShape", &[66], 7),
        ("Conv", &[66], 1),
        ("ConvTranspose", &[66], 3),
        ("Cos", &[66], 6),
        ("Div", &[66], 4),
        ("Equal", &[66], 6),
        ("Erf", &[66], 6),
        ("Exp", &[66], 6),
        ("Expand", &[66], 7),
        ("Gather", &[66], 7),
        ("Gemm", &[66], 7),
        ("GlobalAveragePool", &[66], 3),
        ("HardSigmoid", &[66], 3),
        ("LayerNormalization", &[66], 7),
        ("MatMul", &[66], 4),
        ("MaxPool", &[66], 1),
        ("Mul", &[66], 2),
        ("PRelu", &[66], 6),
        ("Pad", &[66], 7),
        ("Pow", &[66], 4),
        ("ReduceMean", &[66], 4),
        ("ReduceMax", &[66], 7),
        ("ReduceSum", &[66], 7),
        ("Reciprocal", &[66], 6),
        ("Relu", &[66], 1),
        ("Sigmoid", &[66], 1),
        ("Sin", &[66], 6),
        ("Slice", &[66, 80, 98, 100], 2),
        ("Softmax", &[66], 4),
        ("Softplus", &[66], 6),
        ("Split", &[66, 80, 98, 100], 5),
        ("Sqrt", &[66], 4),
        ("Squeeze", &[66], 4),
        ("Sub", &[66], 4),
        ("Tanh", &[66], 6),
        ("Tile", &[66], 7),
        ("Unsqueeze", &[66], 4),
        ("Where", &[66], 6),
        ("Reshape", &[66, 80, 98, 100], 1),
        ("Transpose", &[66, 80, 98, 100], 1),
        ("Identity", &[66, 80, 98, 100], 1),
        ("Resize", &[66, 80, 98, 100], 1),
    ],
    weight_dtypes: &[66, 80, 98, 100],
    port_dtypes: &[66, 80, 98, 100],
    profile: 8,
};

/// Weight encodings advertised (contract 2.2): fixed code 0 (`f32`) and the registry codes 80
/// (`int32`), 98 (`int64`), 100 (`uint8`). Bit `b` of word `w` is code `64 + 64·w + b`.
const REGISTRY_ENCODINGS: [u64; 8] = [
    (1 << (80 - 64)) | (1 << (98 - 64)) | (1 << (100 - 64)),
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// Why a graph call is refused, and the status it crosses as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuGraphError {
    /// A malformed call or artifact.
    Invalid(&'static str),
    /// Something this backend does not do — only ever at load.
    Unsupported(&'static str),
    /// Ordinary and retryable: a busy slot, a full budget, a release while a run holds a slot.
    Busy(&'static str),
    /// A handle of another context or incarnation.
    Denied,
    /// A handle released twice.
    AlreadyReleased,
    /// The head's admission or plan refusal.
    Admission(GraphRefusal),
    /// A weights write the leaf ledger refused.
    Leaf(LeafRefusal),
    /// The backend is draining.
    Draining,
}

impl CpuGraphError {
    /// The one mapping to a class (ADR-0069 step 1).
    #[must_use]
    pub const fn refusal_class(self) -> RefusalClass {
        match self {
            Self::Invalid(_) | Self::Leaf(_) => RefusalClass::Invalid,
            Self::Unsupported(_) => RefusalClass::Unsupported,
            Self::Busy(_) => RefusalClass::Busy,
            Self::Denied => RefusalClass::Denied,
            Self::AlreadyReleased => RefusalClass::AlreadyReleased,
            Self::Draining => RefusalClass::Draining,
            Self::Admission(refusal) => {
                if refusal.is_unsupported() {
                    RefusalClass::Unsupported
                } else {
                    RefusalClass::Invalid
                }
            }
        }
    }

    /// Its class's status.
    #[must_use]
    pub const fn status(self) -> Status {
        self.refusal_class().status()
    }
}

/// **Whether a graph `BUSY` is the caller's timing**, which leaves the record as it was: a run holds the slot or the
/// weights are shared with another load. Every other `BUSY` is the device's memory (a budget it cannot reserve, growth
/// past the resident reserve, an allocation refused), as AMD's graph refusals read.
fn a_run_in_the_way(why: &str) -> bool {
    matches!(
        why,
        "a run holds a slot" | "the slot is running" | "weights are shared"
    )
}

/// **A graph refusal in the shared layer** (ADR-0069 step 1, AMD's `CardGraphError` rules where the CPU has the case): a
/// caller's error (another context, a handle released twice, a draining backend, a run in the way) records nothing; the
/// device's memory records `memory`; a load this backend never holds (`Unsupported("budget")`) `memory`, any other
/// `other`; an admission refusal its encoding or format where it names one.
impl BackendRefusal for CpuGraphError {
    fn class(&self) -> RefusalClass {
        self.refusal_class()
    }

    fn reason_rule(&self) -> ReasonRule {
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        use tenta_schedule::graph::GraphRefusal as G;
        match self {
            Self::Denied | Self::AlreadyReleased | Self::Draining => ReasonRule::NoRecord,
            Self::Busy(why) if a_run_in_the_way(why) => ReasonRule::NoRecord,
            Self::Busy(why) if why.starts_with("fault injection") => {
                ReasonRule::Fixed(Reason::OTHER)
            }
            Self::Busy(_) => ReasonRule::Fixed(Reason::MEMORY),
            // a load the class's budget can never hold, or whose budget overflows, is memory
            Self::Unsupported(what) if *what == "budget" || names_word(what, "can never hold") => {
                ReasonRule::Fixed(Reason::MEMORY)
            }
            Self::Unsupported(_) | Self::Invalid(_) | Self::Leaf(_) => {
                ReasonRule::Fixed(Reason::OTHER)
            }
            Self::Admission(refusal) => ReasonRule::Fixed(match refusal {
                G::WeightEncoding { .. } => Reason::UNSUPPORTED_ENCODING,
                G::DtypeNotRealized { .. } | G::DtypeMismatch { .. } => Reason::UNSUPPORTED_FORMAT,
                _ => Reason::OTHER,
            }),
        }
    }

    fn write_detail(&self, out: &mut dyn std::fmt::Write) -> std::fmt::Result {
        match self {
            // a caller's error records nothing, so its sentence is never asked for
            Self::Denied | Self::AlreadyReleased | Self::Draining => Ok(()),
            Self::Busy(why) => write!(out, "the graph load has no room: {why}"),
            Self::Unsupported(what) => write!(out, "the graph load is not run here: {what}"),
            Self::Invalid(what) => write!(out, "the graph call is malformed: {what}"),
            Self::Admission(refusal) => {
                write!(out, "the graph's admission refused it: {refusal:?}")
            }
            Self::Leaf(refusal) => {
                write!(out, "the graph's weights write was refused: {refusal:?}")
            }
        }
    }
}

/// One seat's arena.
#[derive(Debug)]
enum Slot {
    Unallocated,
    Free(Vec<u8>),
    Claimed,
}

/// What a deferred begin owes (see [`GraphLoad::deferred`]).
#[derive(Clone, Copy, Debug)]
struct Deferred {
    span: usize,
    weights: u64,
    packed: u64,
}

/// One graph load, from `begin_graph_load` to the release of both its handles.
#[derive(Debug)]
struct GraphLoad {
    device: u64,
    security: SecurityEnvelope,
    incarnation: u64,
    workspace: u64,
    model: Option<u64>,
    program: Arc<GraphProgram>,
    plan: Arc<ArenaPlan>,
    seats: u32,
    max_requests: u32,
    /// One seat's workspace: the plan's arena, then the staging scratch.
    arena: u64,
    /// The plan's arena at the front of each seat's workspace, then the packed weights' bytes
    /// (TF-P02-092 CG1); the staging scratch is the rest.
    plan_arena: u64,
    packed: u64,
    /// One participant's staging scratch; the seat holds [`MAX_PARTICIPANTS`] of them after the
    /// packed weights (TF-P02-092 CG2).
    scratch_per_participant: u64,
    /// Per program node, the kernel that runs it and where its packed weights are.
    kernels: Arc<Vec<NodeKernel>>,
    /// The page-charged weights span, reserved until the model is released.
    reserved_weights: u64,
    /// `seats × charged(arena)`, reserved until the workspace is released.
    reserved_arenas: u64,
    /// The packed convolution weights, read-only and one copy for every seat of the load (and, through
    /// `share_graph_weights`, for every load of equal packed layout over one span): empty until the seal.
    packed_region: Arc<Vec<u8>>,
    /// The load that packed the region this load reads; its page charge sits on one of the loads with one
    /// `packed_owner` (see [`hand_over_packed`]).
    packed_owner: u64,
    /// The page-charged packed region, reserved until the model is released (zero once shared).
    reserved_packed: u64,
    /// A begin beside a live sealed load of an equal span root hash takes no span and no packed region (ABI 39): the
    /// span's length and the two page charges it would have taken, owed at its first chunk (`write_chunk`) or, for
    /// the packed region alone, at a `share_graph_weights` that cannot share it. `None` once taken or never deferred.
    deferred: Option<Deferred>,
    weights: Arc<Vec<u8>>,
    /// The load that allocated the weights span this load reads (its own raw unless it shares, ABI 39): loads with
    /// one `span_owner` hold one span, and its page charge sits on one of them (see [`hand_over_charge`]).
    span_owner: u64,
    /// The manifest's span root hash: what `share_graph_weights` compares (ABI 39).
    root: Option<ContentHash>,
    /// Whether a chunk was written (ABI 39: a load that wrote cannot share).
    written: bool,
    /// Whether the load took a reference on another load's span (ABI 39): its leaves count as verified.
    shared: bool,
    /// Per weight value, its `(offset, length)` in the span the load reads (the compacted span after the seal of a load
    /// that dropped what its packed region replaces).
    weight_ranges: Vec<(usize, usize)>,
    /// The ranges the manifest gives in the whole span, and the span's length: what two loads sharing a span must agree on.
    original_ranges: Vec<(usize, usize)>,
    span_len: usize,
    /// The page size this load's charges were rounded to.
    page: u64,
    /// After a seal that compacted the span: which weight values it still holds (the others live only in the packed
    /// region). `None` for a span held whole.
    kept: Option<Arc<Vec<bool>>>,
    ledger: LeafLedger,
    sealed: bool,
    slots: Vec<Slot>,
    workspace_released: bool,
    model_released: bool,
}

impl GraphLoad {
    fn claimed(&self) -> bool {
        self.slots.iter().any(|slot| matches!(slot, Slot::Claimed))
    }
}

/// Every graph load of the backend, under the backend's lock.
#[derive(Debug, Default)]
pub struct GraphState {
    loads: BTreeMap<u64, GraphLoad>,
    /// Model handle raw → load raw.
    models: BTreeMap<u64, u64>,
    /// Workspace handle raw → load raw.
    workspaces: BTreeMap<u64, u64>,
    /// Arena bytes currently allocated (control C14 reads it: an aborted load allocated none).
    arena_bytes_allocated: u64,
}

impl GraphState {
    /// Arena bytes currently allocated.
    #[must_use]
    pub const fn arena_bytes_allocated(&self) -> u64 {
        self.arena_bytes_allocated
    }

    /// Whether any graph load of this device is still held.
    #[must_use]
    pub fn device_holds_loads(&self, device: u64) -> bool {
        self.loads.values().any(|load| load.device == device)
    }
}

/// The arena bytes the plugin in this process holds now (control C14 reads it: an aborted load
/// allocated none).
#[must_use]
pub fn arena_bytes_allocated() -> u64 {
    crate::executor::backend().graphs().arena_bytes_allocated()
}

/// What the graph budget still has free, read from the live backend (ABI 39 controls read it before and after a
/// shared span is taken and given back).
#[must_use]
pub fn budget_free() -> u64 {
    crate::executor::backend().graph_memory().0
}

/// The graph budget this plugin's process has reserved now (controls C10, C13).
#[must_use]
pub fn budget_reserved() -> u64 {
    crate::executor::backend().graph_memory().1
}

fn hash_repr(hash: &ContentHash) -> Result<ContentHashRepr, CpuGraphError> {
    ContentHashRepr::of(hash).map_err(|_| CpuGraphError::Invalid("content hash"))
}

/// The profile of `version` this backend implements: `onnx-graph` with the S2 grammar and the schema table of version 1, or
/// of version 2 (Concat, Mul and Slice added; ADR-0045 amendment of 2026-11-01).
fn profile_of(version: u32) -> Result<(ProfileDescriptor, ProfileRefRepr), CpuGraphError> {
    let digest = tenta_device::plugin::conformance::onnx_graph_schema_table_digest(version)
        .ok_or(CpuGraphError::Unsupported("profile version"))?;
    let descriptor = ProfileDescriptor {
        name: "onnx-graph".into(),
        version,
        body_hash: onnx_graph_body_hash().map_err(|_| CpuGraphError::Invalid("body hash"))?,
        schema_ref: ContentHash::new(
            SchemaId::new("onnx-schema-table", version)
                .map_err(|_| CpuGraphError::Invalid("schema"))?,
            digest,
        ),
    };
    let repr = ProfileRefRepr::new(
        &descriptor.name,
        descriptor.version,
        hash_repr(&descriptor.body_hash)?,
        hash_repr(&descriptor.schema_ref)?,
    )
    .map_err(|_| CpuGraphError::Invalid("profile"))?;
    Ok((descriptor, repr))
}

/// The profile version (1 or 2) `requested` names, if it names one this backend implements.
fn profile_version(requested: &ProfileRefRepr) -> Option<u32> {
    [1, 2, 3, 4, 5, 6, 7, 8]
        .into_iter()
        .find(|version| profile_of(*version).is_ok_and(|(_, own)| own == *requested))
}

fn port_repr(row: &tenta_execution_artifact::OnnxGraphPortRow) -> GraphPortRepr {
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

const fn page_charged(bytes: u64, page: u64) -> Option<u64> {
    match bytes.checked_add(page - 1) {
        Some(v) => Some(v / page * page),
        None => None,
    }
}

/// `get_model_load_capability`: the onnx-graph v1 row, or `UNSUPPORTED` for any other profile.
///
/// # Errors
/// `UNSUPPORTED` for another profile; an unknown device.
pub fn capability(
    backend: &CpuBackend,
    device: DeviceHandle,
    requested: &ProfileRefRepr,
) -> Result<ModelArtifactLoadCapabilityRepr, CpuGraphError> {
    backend
        .device_raw_for_graph(device)
        .map_err(|_| CpuGraphError::Invalid("device"))?;
    let version = profile_version(requested).ok_or(CpuGraphError::Unsupported("profile"))?;
    let (_, own) = profile_of(version)?;
    Ok(ModelArtifactLoadCapabilityRepr {
        struct_size: std::mem::size_of::<ModelArtifactLoadCapabilityRepr>(),
        profile: own,
        manifest_version: ModelArtifactLoadCapabilityRepr::MANIFEST_VERSION,
        supported_encodings: 1,
        supported_schedule_classes: 1,
        max_chunk_bytes: ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES,
        supported_registry_encodings: REGISTRY_ENCODINGS,

        // ABI 36: the plugin declares the group, so every row states the figures (the host holds the two equal)
        max_in_flight: 1,
        max_in_flight_per_seat: 1,
    })
}

fn own_device(
    backend: &CpuBackend,
    device: DeviceHandle,
    context: &ModelLoadContextRepr,
) -> Result<u64, CpuGraphError> {
    let raw = backend
        .device_raw_for_graph(device)
        .map_err(|_| CpuGraphError::Invalid("device"))?;
    let security = backend
        .device_security_for_graph(raw)
        .map_err(|_| CpuGraphError::Invalid("device"))?;
    if security != context.security || context.device_incarnation != device.generation() {
        return Err(CpuGraphError::Denied);
    }
    Ok(raw)
}

/// `begin_graph_load` (contract 6.2), steps 1–9.
#[allow(clippy::too_many_arguments)]
///
/// # Errors
/// The first step that refuses.
pub fn begin(
    backend: &mut CpuBackend,
    device: DeviceHandle,
    context: &ModelLoadContextRepr,
    artifact_hash: &ContentHashRepr,
    artifact_bytes: &[u8],
    load: &GraphLoadRepr,
    inputs: &[GraphPortRepr],
    outputs: &[GraphPortRepr],
    page: u64,
) -> Result<GraphLoadAnswerRepr, CpuGraphError> {
    backend
        .admit_graph_call(tenta_device::plugin::groups::GroupFunction::BeginGraphLoad)
        .map_err(|_| CpuGraphError::Draining)?;
    let device_raw = own_device(backend, device, context)?;
    // The process-wide worker pool starts here, at load time, so that no run ever creates it
    // (thread spawns, allocations and start-up sleeps stay out of `run_graph`). The backend
    // charges nothing for it: the serving process charges the pool once (JPEG evidence §10.6).
    let _ = tenta_cpu_simd::WorkerPool::global();
    // 1. Sizes, reserved words, ranges.
    if load.struct_size != std::mem::size_of::<GraphLoadRepr>()
        || load.reserved != 0
        || !(1..=tenta_device::plugin::graph::GRAPH_MAX_SEATS).contains(&load.seats)
        || !(1..=tenta_device::plugin::graph::GRAPH_MAX_REQUESTS).contains(&load.max_requests)
        || inputs.iter().chain(outputs).any(|port| {
            port.struct_size != std::mem::size_of::<GraphPortRepr>() || port.reserved != 0
        })
    {
        return Err(CpuGraphError::Invalid("graph load"));
    }
    // 2. The profile.
    let version = profile_version(&load.profile).ok_or(CpuGraphError::Unsupported("profile"))?;
    let (descriptor, own) = profile_of(version)?;
    if load.profile != own {
        return Err(CpuGraphError::Unsupported("profile"));
    }
    // 3. The artifact's identity and the snapshot, recomputed here.
    let identity = hash_repr(
        &onnx_graph_identity(artifact_bytes).map_err(|_| CpuGraphError::Invalid("identity"))?,
    )?;
    if *artifact_hash != identity
        || load.source_artifact_hash != identity
        || load.source_artifact_length != artifact_bytes.len() as u64
    {
        return Err(CpuGraphError::Invalid("artifact identity"));
    }
    let signature = graph_signature_hash(inputs, outputs);
    if signature != load.signature_hash
        || graph_snapshot_hash(&identity, load.source_artifact_length, &own, &signature)
            != load.snapshot_hash
    {
        return Err(CpuGraphError::Invalid("snapshot"));
    }
    // 4. The parse (the S2 mapping: any parse refusal is INVALID).
    let (head, _) =
        decode_onnx_graph_head(artifact_bytes, &descriptor, &OnnxGraphParseLimits::FIXED)
            .map_err(|_| CpuGraphError::Invalid("parse"))?;
    // 5. The received ports are the head's ports.
    let head_inputs: Vec<GraphPortRepr> = head.inputs.iter().map(port_repr).collect();
    let head_outputs: Vec<GraphPortRepr> =
        head.outputs.iter().map(|(row, _)| port_repr(row)).collect();
    if hash_repr(&head.signature)? != signature
        || graph_signature_hash(&head_inputs, &head_outputs) != signature
    {
        return Err(CpuGraphError::Invalid("signature"));
    }
    // 6. Admission, 7. the plan.
    let program = admit(version, &head, &CPU_GRAPH_REALIZATIONS, load.max_requests)
        .map_err(CpuGraphError::Admission)?;
    let arena_plan = plan(&program, |_| 0).map_err(CpuGraphError::Admission)?;
    let manifest = ExecutionManifest::decode(&head.manifest)
        .map_err(|_| CpuGraphError::Invalid("manifest"))?;
    let ledger =
        LeafLedger::of_span(&manifest, 0).map_err(|_| CpuGraphError::Invalid("manifest"))?;
    let root = manifest
        .spans
        .iter()
        .find(|span| span.ordinal == 0)
        .map(|span| span.hash.clone());
    let weight_ranges = weight_ranges(&head, &manifest)?;
    // The kernels, and the packed weights every seat's workspace holds beside its arena (CG1).
    let (node_kernels, packed, scratch) = node_kernels(&program, &arena_plan, &weight_ranges)?;
    // 8. Memory, charged before it is taken.
    let span = ledger.span_length();
    let plan_arena = arena_plan.arena_bytes_per_seat;
    let arena = seat_workspace(plan_arena, scratch).ok_or(CpuGraphError::Unsupported("budget"))?;
    let reserved_weights = page_charged(span, page).ok_or(CpuGraphError::Unsupported("budget"))?;
    let reserved_packed = page_charged(packed, page).ok_or(CpuGraphError::Unsupported("budget"))?;
    let reserved_arenas = page_charged(arena, page)
        .and_then(|a| a.checked_mul(u64::from(load.seats)))
        .ok_or(CpuGraphError::Unsupported("budget"))?;
    let demand = reserved_weights
        .checked_add(reserved_packed)
        .and_then(|d| d.checked_add(reserved_arenas))
        .ok_or(CpuGraphError::Unsupported("budget"))?;
    if demand > CPU_GRAPH_MEMORY_BYTES {
        return Err(CpuGraphError::Unsupported(
            "ArenaCap: the graph budget can never hold this load",
        ));
    }
    // A begin beside a live sealed load that holds an equal span (the same device and envelope) takes no span and no
    // packed region now: the host will share them (ABI 39), and a transient full span a sharing load would refuse the
    // load the budget holds twice over. What it owes is taken at its first chunk, if it writes one.
    let deferred = root.as_ref().is_some_and(|root| {
        backend.graphs().loads.values().any(|other| {
            other.sealed
                && !other.model_released
                && other.device == device_raw
                && other.security == context.security
                && other.incarnation == context.device_incarnation
                && other.span_len > 0
                && other.root.as_ref() == Some(root)
        })
    });
    let size = usize::try_from(span).map_err(|_| CpuGraphError::Busy("span"))?;
    let owed = Deferred {
        span: size,
        weights: reserved_weights,
        packed: reserved_packed,
    };
    let (reserved_weights, reserved_packed, demand) = if deferred {
        (0, 0, reserved_arenas)
    } else {
        (reserved_weights, reserved_packed, demand)
    };
    // The class quota and the device's room both precede fallible growth.
    let reservation = reserve(backend, demand)?;
    let mut weights = Vec::new();
    if !deferred && weights.try_reserve_exact(size).is_err() {
        backend
            .refund_memory(GRAPH, reservation, 0)
            .map_err(|_| CpuGraphError::Invalid("CPU refund ledger"))?;
        return Err(CpuGraphError::Busy(
            "the weights region could not be allocated",
        ));
    }
    if !deferred {
        weights.resize(size, 0);
    }
    backend
        .back_memory(GRAPH, reserved_weights)
        .map_err(|_| CpuGraphError::Invalid("CPU backing ledger"))?;
    let (raw, generation) = backend.raw_for_graph();
    let (workspace, _) = backend.raw_for_graph();
    let graphs = backend.graphs_mut();
    graphs.workspaces.insert(workspace, raw);
    graphs.loads.insert(
        raw,
        GraphLoad {
            device: device_raw,
            security: context.security,
            incarnation: context.device_incarnation,
            workspace,
            model: None,
            program: Arc::new(program),
            plan: Arc::new(arena_plan),
            seats: load.seats,
            max_requests: load.max_requests,
            arena,
            plan_arena,
            packed,
            scratch_per_participant: scratch,
            kernels: Arc::new(node_kernels),
            reserved_weights,
            reserved_arenas,
            packed_region: Arc::new(Vec::new()),
            packed_owner: raw,
            reserved_packed,
            deferred: deferred.then_some(owed),
            weights: Arc::new(weights),
            span_owner: raw,
            root,
            written: false,
            shared: false,
            original_ranges: weight_ranges.clone(),
            span_len: size,
            page,
            kept: None,
            weight_ranges,
            ledger,
            sealed: false,
            slots: (0..load.seats).map(|_| Slot::Unallocated).collect(),
            workspace_released: false,
            model_released: false,
        },
    );
    Ok(GraphLoadAnswerRepr {
        struct_size: std::mem::size_of::<GraphLoadAnswerRepr>(),
        load: ModelLoadHandle::new(raw, generation),
        workspace: WorkspaceHandle::new(workspace, generation),
        arena_bytes_per_seat: arena,
        reserved: 0,
    })
}

/// The device ledger's account every graph charge is made on.
const GRAPH: crate::memory_budget::ChargeClass = crate::memory_budget::ChargeClass::Graph;

/// **Requests `demand` page-charged bytes of the graph class** (the device ledger's graph account, under
/// [`CPU_GRAPH_MEMORY_BYTES`]): `BUSY` naming its quota where other loads hold it, the device's room where the
/// machine does not hold it; nothing taken either way.
fn reserve(backend: &mut CpuBackend, demand: u64) -> Result<u64, CpuGraphError> {
    backend.reserve_graph_memory(demand).map_err(|why| {
        if why == tenta_cache::one_budget::ShortOf::ClassCap {
            CpuGraphError::Busy("the graph budget is held by other loads")
        } else {
            CpuGraphError::Busy("the unified CPU budget is held")
        }
    })
}

/// Each weight value's `(offset, length)` in the span, from the manifest tensor its binding names.
fn weight_ranges(
    head: &OnnxGraphHead,
    manifest: &ExecutionManifest,
) -> Result<Vec<(usize, usize)>, CpuGraphError> {
    let mut ranges = vec![(0, 0); usize::try_from(head.weight_count).unwrap_or(0)];
    for binding in &head.bindings {
        let weight = binding
            .value
            .checked_sub(head.input_count)
            .and_then(|w| usize::try_from(w).ok())
            .ok_or(CpuGraphError::Invalid("binding"))?;
        let tensor = usize::try_from(binding.tensor)
            .ok()
            .and_then(|t| manifest.tensors.get(t))
            .ok_or(CpuGraphError::Invalid("binding"))?;
        let slot = ranges
            .get_mut(weight)
            .ok_or(CpuGraphError::Invalid("binding"))?;
        *slot = (
            usize::try_from(tensor.offset).map_err(|_| CpuGraphError::Invalid("offset"))?,
            usize::try_from(tensor.length).map_err(|_| CpuGraphError::Invalid("length"))?,
        );
    }
    Ok(ranges)
}

fn load_of_handle(
    backend: &CpuBackend,
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
) -> Result<u64, CpuGraphError> {
    if load.generation() != backend.generation_for_graph() {
        return Err(CpuGraphError::Denied);
    }
    let record = backend
        .graphs()
        .loads
        .get(&load.0.raw)
        .ok_or(CpuGraphError::Invalid("load handle"))?;
    if record.security != context.security || record.incarnation != context.device_incarnation {
        return Err(CpuGraphError::Denied);
    }
    Ok(load.0.raw)
}

/// Whether a load handle is a graph load of this backend (the decoder words answer otherwise).
#[must_use]
pub fn is_graph_load(backend: &CpuBackend, load: ModelLoadHandle) -> bool {
    backend.graphs().loads.contains_key(&load.0.raw)
}

/// `write_model_chunk` for a graph load (contract 6.3).
///
/// # Errors
/// Component past 0, a range off the leaves, a rewrite, a bad hash; a sealed load.
pub fn write_chunk(
    backend: &mut CpuBackend,
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
    component: u32,
    offset: u64,
    bytes: &[u8],
    hash: &ContentHashRepr,
) -> Result<(), CpuGraphError> {
    backend
        .admit_graph_call(tenta_device::plugin::groups::GroupFunction::WriteModelChunk)
        .map_err(|_| CpuGraphError::Draining)?;
    let raw = load_of_handle(backend, load, context)?;
    let record = backend
        .graphs_mut()
        .loads
        .get_mut(&raw)
        .ok_or(CpuGraphError::Invalid("load handle"))?;
    if record.sealed {
        return Err(CpuGraphError::Invalid("the load is sealed"));
    }
    if component != 0 {
        return Err(CpuGraphError::Invalid(
            "an onnx-graph load has only component 0",
        ));
    }
    if bytes.len() as u64 > ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES {
        return Err(CpuGraphError::Invalid("chunk past 16 MiB"));
    }
    let range = record
        .ledger
        .locate(offset, bytes.len() as u64)
        .map_err(CpuGraphError::Leaf)?;
    let chunk_hash = chunk_hash_of(hash)?;
    record
        .ledger
        .verify(range, bytes, &chunk_hash)
        .map_err(CpuGraphError::Leaf)?;
    let start = usize::try_from(offset).map_err(|_| CpuGraphError::Invalid("offset"))?;
    let deferred = record.deferred.filter(|_| !record.shared);
    if let Some(owed) = deferred {
        // A deferred begin that writes its own span owes it now: the budget, the ledger and the allocation, each
        // fallible, before the chunk lands.
        let demand = owed.weights + owed.packed;
        let reservation = reserve(backend, demand)?;
        let mut weights = Vec::new();
        if weights.try_reserve_exact(owed.span).is_err() {
            backend
                .refund_memory(GRAPH, reservation, 0)
                .map_err(|_| CpuGraphError::Invalid("CPU refund ledger"))?;
            return Err(CpuGraphError::Busy(
                "the weights region could not be allocated",
            ));
        }
        weights.resize(owed.span, 0);
        backend
            .back_memory(GRAPH, owed.weights)
            .map_err(|_| CpuGraphError::Invalid("CPU backing ledger"))?;
        let graphs = backend.graphs_mut();
        let record = graphs
            .loads
            .get_mut(&raw)
            .ok_or(CpuGraphError::Invalid("load handle"))?;
        record.deferred = None;
        record.weights = Arc::new(weights);
        record.reserved_weights = owed.weights;
        record.reserved_packed = owed.packed;
    }
    let record = backend
        .graphs_mut()
        .loads
        .get_mut(&raw)
        .ok_or(CpuGraphError::Invalid("load handle"))?;
    // A load that shares another's span has its chunk verified above and not written: a running kernel never sees
    // the bytes of a span it reads rewritten (ABI 39).
    if !record.shared {
        let weights =
            Arc::get_mut(&mut record.weights).ok_or(CpuGraphError::Busy("weights are shared"))?;
        weights
            .get_mut(start..start + bytes.len())
            .ok_or(CpuGraphError::Invalid("range"))?
            .copy_from_slice(bytes);
    }
    record.ledger.mark(range);
    record.written = true;
    Ok(())
}

/// `share_graph_weights` (ABI 39): the load, which has written nothing, takes a reference on the weights span of a
/// sealed graph model of the same device and gives back the span it allocated at its begin (its page charge is
/// refunded; the shared span stays charged once, on the load that allocated it). The span root hashes of the two
/// manifests must be equal; every leaf then counts as verified, and a chunk written anyway is verified and not
/// written.
///
/// # Errors
/// `weights-not-graph` (a model that is no graph's, or one released or unsealed), `weights-other-device` (another
/// device or envelope), `weights-empty` (a span of no bytes), `weights-differ` (another span root hash),
/// `weights-after-write` (a chunk was written, or the load already shares): all `INVALID`, with no effect.
pub fn share_weights(
    backend: &mut CpuBackend,
    load: ModelLoadHandle,
    from: ModelHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), CpuGraphError> {
    backend
        .admit_graph_call(tenta_device::plugin::groups::GroupFunction::ShareGraphWeights)
        .map_err(|_| CpuGraphError::Draining)?;
    let raw = load_of_handle(backend, load, context)?;
    if from.generation() != backend.generation_for_graph() {
        return Err(CpuGraphError::Denied);
    }
    // The source first, by value: the target is borrowed mutably next.
    let (weights, owner, root, device, packed_from, compacted) = {
        let graphs = backend.graphs();
        let source_raw = *graphs
            .models
            .get(&from.0.raw)
            .ok_or(CpuGraphError::Invalid("weights-not-graph"))?;
        let source = graphs
            .loads
            .get(&source_raw)
            .ok_or(CpuGraphError::Invalid("weights-not-graph"))?;
        if source.security != context.security || source.incarnation != context.device_incarnation {
            return Err(CpuGraphError::Invalid("weights-other-device"));
        }
        if !source.sealed || source.model_released {
            return Err(CpuGraphError::Invalid("weights-not-graph"));
        }
        if source.span_len == 0 {
            return Err(CpuGraphError::Invalid("weights-empty"));
        }
        (
            Arc::clone(&source.weights),
            source.span_owner,
            source.root.clone(),
            source.device,
            (
                Arc::clone(&source.packed_region),
                source.packed_owner,
                packed_signature(&source.kernels),
            ),
            (
                source.kept.clone(),
                source.weight_ranges.clone(),
                source.original_ranges.clone(),
                source.span_len,
            ),
        )
    };
    let (region, region_owner, signature) = packed_from;
    let shares_packed = !region.is_empty() && {
        let target = backend
            .graphs()
            .loads
            .get(&raw)
            .ok_or(CpuGraphError::Invalid("load handle"))?;
        let own = packed_signature(&target.kernels);
        !own.is_empty() && own == signature
    };
    let graphs = backend.graphs_mut();
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CpuGraphError::Invalid("load handle"))?;
    if record.sealed || record.written || record.shared {
        return Err(CpuGraphError::Invalid("weights-after-write"));
    }
    if record.device != device {
        return Err(CpuGraphError::Invalid("weights-other-device"));
    }
    if record.span_len == 0 {
        return Err(CpuGraphError::Invalid("weights-empty"));
    }
    if root.is_none() || record.root != root {
        return Err(CpuGraphError::Invalid("weights-differ"));
    }
    // A span the source compacted holds the weights its packed region does not replace: this load must read the same
    // ranges of the whole span and need only what is still held.
    let (kept, ranges, original_ranges, span_len) = compacted;
    if let Some(kept) = &kept {
        let needed = needed_weights(&record.program, &record.plan, &record.kernels);
        if record.original_ranges != original_ranges
            || record.span_len != span_len
            || needed
                .iter()
                .zip(kept.iter().chain(std::iter::repeat(&false)))
                .any(|(need, held)| *need && !*held)
        {
            return Err(CpuGraphError::Invalid("weights-differ"));
        }
    }
    // A deferred begin that cannot share the packed region owes its charge now (before any effect).
    let owed_packed = match record.deferred {
        Some(owed) if !shares_packed => owed.packed,
        _ => 0,
    };
    if owed_packed > 0 {
        reserve(backend, owed_packed)?;
    }
    let graphs = backend.graphs_mut();
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CpuGraphError::Invalid("load handle"))?;
    record.deferred = None;
    record.reserved_packed = owed_packed;
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CpuGraphError::Invalid("load handle"))?;
    // The allocation this load made at its begin was never written: it goes back with its charge.
    let refund = record.reserved_weights;
    record.reserved_weights = 0;
    record.weights = weights;
    if kept.is_some() {
        record.weight_ranges = ranges;
        record.kept = kept;
    }
    record.span_owner = owner;
    record.shared = true;
    // The packed region too, when the two loads pack the same convolutions to the same offsets: the weights are
    // equal, so the bytes are (a bucket changes the shapes around the convolutions, not their weights). Never
    // packed yet, or another layout, and the load keeps (and later packs) its own.
    let mut packed_refund = 0;
    if shares_packed {
        packed_refund = record.reserved_packed;
        record.reserved_packed = 0;
        record.packed_region = region;
        record.packed_owner = region_owner;
    }
    backend
        .refund_memory(GRAPH, refund + packed_refund, refund)
        .map_err(|_| CpuGraphError::Invalid("CPU refund ledger"))?;
    Ok(())
}

/// What a load that gives its weights span back refunds (ABI 39). The span is charged once, on the load that
/// allocated it; if that load goes while another live load still reads the span, the charge moves to the other and
/// nothing is refunded, so the span is refunded with its last holder, in any order.
fn hand_over_charge(graphs: &mut GraphState, raw: u64, owner: u64, charge: u64) -> u64 {
    if charge == 0 {
        return 0;
    }
    match graphs
        .loads
        .iter_mut()
        .find(|(other, load)| **other != raw && load.span_owner == owner && !load.model_released)
    {
        Some((_, holder)) => {
            holder.reserved_weights = holder.reserved_weights.saturating_add(charge);
            0
        }
        None => charge,
    }
}

/// The weight values a load's kernels read from the span: every operand of a node that is a weight, but the weight
/// and the bias a vector convolution reads packed, and every weight the run copies straight to an output.
fn needed_weights(program: &GraphProgram, plan: &ArenaPlan, kernels: &[NodeKernel]) -> Vec<bool> {
    let mut needed = vec![false; plan.locations.len()];
    for (index, node) in program.nodes.iter().enumerate() {
        let packed = match kernels.get(index) {
            Some(NodeKernel::Pointwise(p) | NodeKernel::Direct(p)) => Some(*p),
            _ => None,
        };
        for operand in &node.operands {
            if let Some(ValueLocation::Weight(k)) = plan.locations.get(*operand as usize) {
                let replaced = packed.is_some_and(|p| p.weight == *k || p.bias == Some(*k));
                if !replaced {
                    if *k >= needed.len() {
                        needed.resize(*k + 1, false);
                    }
                    needed[*k] = true;
                }
            }
        }
    }
    // A weight the run copies straight into an output after the last node is read from the span too.
    for (_, value) in &plan.copies {
        if let Ok(Source::Weight(k)) = source_of(plan, *value) {
            if k >= needed.len() {
                needed.resize(k + 1, false);
            }
            needed[k] = true;
        }
    }
    needed
}

/// The weight values the vector convolutions' packed regions replace.
fn packed_weights(kernels: &[NodeKernel]) -> Vec<usize> {
    kernels
        .iter()
        .filter_map(|kernel| match kernel {
            NodeKernel::Pointwise(p) | NodeKernel::Direct(p) => Some([Some(p.weight), p.bias]),
            NodeKernel::General => None,
        })
        .flatten()
        .flatten()
        .collect()
}

/// A compacted span: its bytes, the weight values' new ranges, and which values it holds.
type CompactSpan = (Vec<u8>, Vec<(usize, usize)>, Vec<bool>);

/// The range of a weight value the compacted span no longer holds.
const DROPPED_RANGE: (usize, usize) = (usize::MAX >> 1, 0);

/// The span cut down to the weights still read from it (each on a 64-byte boundary), their new ranges, and which values
/// are held. A dropped value's range lies outside the span, so a read of it fails closed.
fn compact_span(
    weights: &[u8],
    ranges: &[(usize, usize)],
    needed: &[bool],
    replaced: &[usize],
) -> Result<CompactSpan, CpuGraphError> {
    let short = CpuGraphError::Invalid("compacted weights");
    let mut held = vec![false; ranges.len()];
    let mut total = 0_usize;
    for (k, (_, length)) in ranges.iter().enumerate() {
        if needed.get(k).copied().unwrap_or(false) || !replaced.contains(&k) {
            held[k] = true;
            total = total
                .checked_next_multiple_of(64)
                .and_then(|t| t.checked_add(*length))
                .ok_or(short)?;
        }
    }
    let mut compact = Vec::new();
    compact
        .try_reserve_exact(total)
        .map_err(|_| CpuGraphError::Busy("the compacted weights could not be allocated"))?;
    compact.resize(total, 0);
    let mut out = vec![DROPPED_RANGE; ranges.len()];
    let mut at = 0_usize;
    for (k, (offset, length)) in ranges.iter().enumerate() {
        if !held[k] {
            continue;
        }
        at = at.checked_next_multiple_of(64).ok_or(short)?;
        compact
            .get_mut(at..at + length)
            .ok_or(short)?
            .copy_from_slice(weights.get(*offset..offset + length).ok_or(short)?);
        out[k] = (at, *length);
        at += length;
    }
    Ok((compact, out, held))
}

/// What a load's packed region is made of: each vector convolution's kind and packed geometry (its scratch is
/// the run's, not the region's). Equal signatures over equal weights give equal regions.
fn packed_signature(kernels: &[NodeKernel]) -> Vec<(bool, Packed)> {
    kernels
        .iter()
        .filter_map(|kernel| match kernel {
            NodeKernel::General => None,
            NodeKernel::Pointwise(p) => Some((true, Packed { scratch: 0, ..*p })),
            NodeKernel::Direct(p) => Some((false, Packed { scratch: 0, ..*p })),
        })
        .collect()
}

/// What a load that gives its packed region back refunds: the charge moves to another live load that reads the
/// region, and is refunded with the last (the same rule as [`hand_over_charge`]).
fn hand_over_packed(graphs: &mut GraphState, raw: u64, owner: u64, charge: u64) -> u64 {
    if charge == 0 {
        return 0;
    }
    match graphs
        .loads
        .iter_mut()
        .find(|(other, load)| **other != raw && load.packed_owner == owner && !load.model_released)
    {
        Some((_, holder)) => {
            holder.reserved_packed = holder.reserved_packed.saturating_add(charge);
            0
        }
        None => charge,
    }
}

fn chunk_hash_of(repr: &ContentHashRepr) -> Result<ContentHash, CpuGraphError> {
    let name = repr
        .schema_name
        .get(..repr.schema_name_len as usize)
        .and_then(|n| std::str::from_utf8(n).ok())
        .ok_or(CpuGraphError::Invalid("chunk hash"))?;
    Ok(ContentHash::new(
        SchemaId::new(name, repr.schema_version)
            .map_err(|_| CpuGraphError::Invalid("chunk hash"))?,
        repr.digest,
    ))
}

/// `seal_model` for a graph load: every leaf verified, then the arenas (fallible).
///
/// # Errors
/// An unverified leaf; `BUSY` when an arena cannot be allocated (the reservation stays).
pub fn seal(
    backend: &mut CpuBackend,
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<ModelHandle, CpuGraphError> {
    backend
        .admit_graph_call(tenta_device::plugin::groups::GroupFunction::SealModel)
        .map_err(|_| CpuGraphError::Draining)?;
    let raw = load_of_handle(backend, load, context)?;
    backend
        .admit_memory_growth()
        .map_err(|_| CpuGraphError::Busy("physical CPU backing is held"))?;
    let generation = backend.generation_for_graph();
    let (model, _) = backend.raw_for_graph();
    let graphs = backend.graphs_mut();
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CpuGraphError::Invalid("load handle"))?;
    if record.workspace != workspace.0.raw || workspace.generation() != generation {
        return Err(CpuGraphError::Denied);
    }
    if record.sealed {
        return Err(CpuGraphError::Invalid("already sealed"));
    }
    if !record.shared && !record.ledger.is_complete() {
        return Err(CpuGraphError::Invalid("a weight leaf was not written"));
    }
    let size = usize::try_from(record.arena).map_err(|_| CpuGraphError::Busy("arena"))?;
    let packed_size = usize::try_from(record.packed).map_err(|_| CpuGraphError::Busy("arena"))?;
    // The packed region, once per span of one layout (a shared load took its source's at `share_graph_weights`).
    let own_packed = if record.packed_region.is_empty() && packed_size > 0 {
        let mut region = Vec::new();
        region
            .try_reserve_exact(packed_size)
            .map_err(|_| CpuGraphError::Busy("the packed weights could not be allocated"))?;
        region.resize(packed_size, 0);
        Some(region)
    } else {
        None
    };
    let mut arenas: Vec<Vec<u8>> = Vec::with_capacity(record.slots.len());
    for _ in 0..record.slots.len() {
        let mut arena = Vec::new();
        arena
            .try_reserve_exact(size)
            .map_err(|_| CpuGraphError::Busy("an arena could not be allocated"))?;
        arena.resize(size, 0);
        arenas.push(arena);
    }
    // The packed weights, from the verified leaves (CG1): packed once, read by every seat.
    let mut packed_backed = 0;
    let mut shrunk = 0;
    if let Some(mut region) = own_packed {
        pack_weights(
            &record.kernels,
            &record.weights,
            &record.weight_ranges,
            &mut region,
        )?;
        record.packed_region = Arc::new(region);
        record.packed_owner = raw;
        packed_backed = record.reserved_packed;
        // The raw bytes of the convolution weights that now live packed are held twice: drop them (the span keeps
        // what the other kernels read) and give the difference back.
        let needed = needed_weights(&record.program, &record.plan, &record.kernels);
        let replaced = packed_weights(&record.kernels);
        if replaced
            .iter()
            .any(|k| !needed.get(*k).copied().unwrap_or(false))
        {
            let (compact, ranges, held) =
                compact_span(&record.weights, &record.weight_ranges, &needed, &replaced)?;
            let charge = page_charged(compact.len() as u64, record.page)
                .ok_or(CpuGraphError::Invalid("budget"))?;
            let given = record.reserved_weights.saturating_sub(charge);
            record.weights = Arc::new(compact);
            record.weight_ranges = ranges;
            record.kept = Some(Arc::new(held));
            record.reserved_weights = charge;
            shrunk = given;
        }
    }
    let allocated = record.arena.saturating_mul(u64::from(record.seats));
    let backed = record.reserved_arenas + packed_backed;
    record.slots = arenas.into_iter().map(Slot::Free).collect();
    record.sealed = true;
    record.model = Some(model);
    graphs.arena_bytes_allocated = graphs.arena_bytes_allocated.saturating_add(allocated);
    graphs.models.insert(model, raw);
    backend
        .back_memory(GRAPH, backed)
        .map_err(|_| CpuGraphError::Invalid("CPU backing ledger"))?;
    if shrunk > 0 {
        backend
            .refund_memory(GRAPH, shrunk, shrunk)
            .map_err(|_| CpuGraphError::Invalid("CPU refund ledger"))?;
    }
    Ok(ModelHandle::new(model, generation))
}

/// `abort_model_load` for a graph load: everything released and refunded.
///
/// # Errors
/// A foreign or sealed load.
pub fn abort(
    backend: &mut CpuBackend,
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), CpuGraphError> {
    if backend.take_graph_busy(true) {
        return Err(CpuGraphError::Busy("fault injection: abort"));
    }
    let raw = load_of_handle(backend, load, context)?;
    let graphs = backend.graphs_mut();
    let record = graphs
        .loads
        .get(&raw)
        .ok_or(CpuGraphError::Invalid("load handle"))?;
    if record.workspace != workspace.0.raw {
        return Err(CpuGraphError::Denied);
    }
    if record.sealed {
        return Err(CpuGraphError::Invalid(
            "a sealed load is released, not aborted",
        ));
    }
    if let Some(record) = graphs.loads.remove(&raw) {
        graphs.workspaces.remove(&record.workspace);
        let reservation = record.reserved_weights + record.reserved_packed + record.reserved_arenas;
        let backed = record.reserved_weights;
        drop(record);
        backend
            .refund_memory(GRAPH, reservation, backed)
            .map_err(|_| CpuGraphError::Invalid("CPU refund ledger"))?;
    }
    Ok(())
}

/// Whether a model handle is a graph model of this backend.
#[must_use]
pub fn is_graph_model(backend: &CpuBackend, model: ModelHandle) -> bool {
    backend.graphs().models.contains_key(&model.0.raw)
}

/// Whether a workspace handle is a graph workspace of this backend.
#[must_use]
pub fn is_graph_workspace(backend: &CpuBackend, workspace: WorkspaceHandle) -> bool {
    backend.graphs().workspaces.contains_key(&workspace.0.raw)
}

fn check_owner(
    record: &GraphLoad,
    context: &ModelLoadContextRepr,
    generation: u64,
    handle_generation: u64,
) -> Result<(), CpuGraphError> {
    if handle_generation != generation
        || record.security != context.security
        || record.incarnation != context.device_incarnation
    {
        return Err(CpuGraphError::Denied);
    }
    Ok(())
}

fn retire(graphs: &mut GraphState, raw: u64) {
    let done = graphs
        .loads
        .get(&raw)
        .is_some_and(|record| record.model_released && record.workspace_released);
    if done && let Some(record) = graphs.loads.remove(&raw) {
        graphs.workspaces.remove(&record.workspace);
        if let Some(model) = record.model {
            graphs.models.remove(&model);
        }
    }
}

/// `release_model`: `BUSY` while a slot is claimed; otherwise the weights are freed and their
/// reservation refunded in the same locked step (review M-7).
///
/// # Errors
/// `BUSY`, a foreign handle, a second release.
pub fn release_model(
    backend: &mut CpuBackend,
    model: ModelHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), CpuGraphError> {
    if backend.take_graph_busy(false) {
        return Err(CpuGraphError::Busy("fault injection: release_model"));
    }
    let generation = backend.generation_for_graph();
    let graphs = backend.graphs_mut();
    let raw = *graphs
        .models
        .get(&model.0.raw)
        .ok_or(CpuGraphError::Invalid("model handle"))?;
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CpuGraphError::Invalid("model"))?;
    check_owner(record, context, generation, model.generation())?;
    if record.model_released {
        return Err(CpuGraphError::AlreadyReleased);
    }
    if record.claimed() {
        return Err(CpuGraphError::Busy("a run holds a slot"));
    }
    record.model_released = true;
    record.weights = Arc::new(Vec::new());
    let (charge, owner) = (record.reserved_weights, record.span_owner);
    record.reserved_weights = 0;
    // The span outlives this load while another one still reads it, and its charge moves with it.
    let refund = hand_over_charge(graphs, raw, owner, charge);
    let (packed_charge, packed_owner) = match graphs.loads.get_mut(&raw) {
        Some(record) => {
            record.packed_region = Arc::new(Vec::new());
            (
                std::mem::take(&mut record.reserved_packed),
                record.packed_owner,
            )
        }
        None => (0, raw),
    };
    let packed_refund = hand_over_packed(graphs, raw, packed_owner, packed_charge);
    retire(graphs, raw);
    backend
        .refund_memory(GRAPH, refund + packed_refund, refund + packed_refund)
        .map_err(|_| CpuGraphError::Invalid("CPU refund ledger"))?;
    Ok(())
}

/// `release_workspace`: `BUSY` while a slot is claimed; otherwise the arenas are freed and their
/// reservation refunded in the same locked step (review M-7).
///
/// # Errors
/// `BUSY`, a foreign handle, a second release, an unsealed load (it is aborted instead).
pub fn release_workspace(
    backend: &mut CpuBackend,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), CpuGraphError> {
    let generation = backend.generation_for_graph();
    let graphs = backend.graphs_mut();
    let raw = *graphs
        .workspaces
        .get(&workspace.0.raw)
        .ok_or(CpuGraphError::Invalid("workspace handle"))?;
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CpuGraphError::Invalid("workspace"))?;
    check_owner(record, context, generation, workspace.generation())?;
    if record.workspace_released {
        return Err(CpuGraphError::AlreadyReleased);
    }
    if !record.sealed {
        return Err(CpuGraphError::Invalid(
            "an unsealed load is aborted, not released",
        ));
    }
    if record.claimed() {
        return Err(CpuGraphError::Busy("a run holds a slot"));
    }
    record.workspace_released = true;
    let freed = record.arena.saturating_mul(u64::from(record.seats));
    record.slots = (0..record.seats).map(|_| Slot::Unallocated).collect();
    let refund = record.reserved_arenas;
    record.reserved_arenas = 0;
    graphs.arena_bytes_allocated = graphs.arena_bytes_allocated.saturating_sub(freed);
    retire(graphs, raw);
    backend
        .refund_memory(GRAPH, refund, refund)
        .map_err(|_| CpuGraphError::Invalid("CPU refund ledger"))?;
    Ok(())
}

/// What a run took from the record: everything it needs without the lock.
pub struct ClaimedRun {
    load: u64,
    slot: usize,
    program: Arc<GraphProgram>,
    plan: Arc<ArenaPlan>,
    weights: Arc<Vec<u8>>,
    weight_ranges: Vec<(usize, usize)>,
    max_requests: u32,
    plan_arena: usize,
    packed: Arc<Vec<u8>>,
    scratch_per_participant: usize,
    kernels: Arc<Vec<NodeKernel>>,
    arena: Vec<u8>,
}

/// Claims a slot for a run (under the lock).
///
/// # Errors
/// A seat context that is not this load's; a slot past the seats; `BUSY` for a claimed slot.
pub fn claim(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
) -> Result<ClaimedRun, CpuGraphError> {
    backend
        .admit_graph_call(tenta_device::plugin::groups::GroupFunction::RunGraph)
        .map_err(|_| CpuGraphError::Draining)?;
    let generation = backend.generation_for_graph();
    let graphs = backend.graphs_mut();
    let raw = *graphs
        .workspaces
        .get(&seat.workspace.0.raw)
        .ok_or(CpuGraphError::Invalid("workspace"))?;
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CpuGraphError::Invalid("workspace"))?;
    if seat.workspace.generation() != generation
        || seat.model.generation() != generation
        || record.model != Some(seat.model.0.raw)
        || record.security != seat.security
        || record.incarnation != seat.device_incarnation
    {
        return Err(CpuGraphError::Denied);
    }
    if !record.sealed || record.model_released || record.workspace_released {
        return Err(CpuGraphError::Invalid("the load is not runnable"));
    }
    let slot = usize::try_from(seat.slot).map_err(|_| CpuGraphError::Invalid("slot"))?;
    let plan_arena =
        usize::try_from(record.plan_arena).map_err(|_| CpuGraphError::Invalid("arena"))?;
    let scratch_per_participant = usize::try_from(record.scratch_per_participant)
        .map_err(|_| CpuGraphError::Invalid("arena"))?;
    let entry = record
        .slots
        .get_mut(slot)
        .ok_or(CpuGraphError::Invalid("slot past the seats"))?;
    let arena = match std::mem::replace(entry, Slot::Claimed) {
        Slot::Free(arena) => arena,
        other => {
            *entry = other;
            return Err(CpuGraphError::Busy("the slot is running"));
        }
    };
    Ok(ClaimedRun {
        load: raw,
        slot,
        program: Arc::clone(&record.program),
        plan: Arc::clone(&record.plan),
        weights: Arc::clone(&record.weights),
        weight_ranges: record.weight_ranges.clone(),
        max_requests: record.max_requests,
        plan_arena,
        packed: Arc::clone(&record.packed_region),
        scratch_per_participant,
        kernels: Arc::clone(&record.kernels),
        arena,
    })
}

impl ClaimedRun {
    /// The load's `max_requests`, for the FFI layer's bound on the request array.
    #[must_use]
    pub fn max_requests(&self) -> usize {
        self.max_requests as usize
    }
}

/// Returns a claimed slot's arena (under the lock).
pub fn unclaim(backend: &mut CpuBackend, run: ClaimedRun) {
    if let Some(entry) = backend
        .graphs_mut()
        .loads
        .get_mut(&run.load)
        .and_then(|record| record.slots.get_mut(run.slot))
    {
        *entry = Slot::Free(run.arena);
    }
}

/// One request's borrowed tensors, as the FFI layer lends them.
pub struct RequestIo<'a> {
    pub inputs: Vec<(GraphTensorRepr, &'a [u8])>,
    pub outputs: Vec<(GraphOutputRepr, &'a mut [u8])>,
}

/// What a request answered per output: `(rank, shape, written)`.
pub type OutputAnswer = (u32, [u64; 8], u64);

/// Runs every request of a call on a claimed slot, all or nothing (contract 5.6, 6.4): every
/// request is checked before any node runs.
///
/// # Errors
/// `INVALID` for a request the second line refuses; never `UNSUPPORTED`.
pub fn run(
    run: &mut ClaimedRun,
    requests: &mut [&mut RequestIo<'_>],
) -> Result<Vec<Vec<OutputAnswer>>, CpuGraphError> {
    if requests.is_empty() || requests.len() > run.max_requests as usize {
        return Err(CpuGraphError::Invalid("request count"));
    }
    let program = Arc::clone(&run.program);
    let mut symbols_of = Vec::with_capacity(requests.len());
    for request in requests.iter() {
        symbols_of.push(check_request(&program, request)?);
    }
    // One lease for the whole call: every node of every request runs on it (CG2).
    let pool = controls::pool();
    let mut lease = pool.lease_spanning(controls::max_participants(pool));
    LAST_PARTICIPANTS.store(lease.participants(), Ordering::Relaxed);
    let mut answers = Vec::with_capacity(requests.len());
    for (request, symbols) in requests.iter_mut().zip(&symbols_of) {
        answers.push(execute(run, request, symbols, &mut lease)?);
    }
    Ok(answers)
}

/// The participants the last `run_graph` of this process was granted (diagnostics and controls).
static LAST_PARTICIPANTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The participants the last `run_graph` of this process was granted: `0` before any run.
#[must_use]
pub fn last_run_participants() -> usize {
    LAST_PARTICIPANTS.load(Ordering::Relaxed)
}

type Symbols = BTreeMap<u32, (u64, u64)>;

fn check_request(
    program: &GraphProgram,
    request: &RequestIo<'_>,
) -> Result<Symbols, CpuGraphError> {
    let invalid = CpuGraphError::Invalid("request");
    if request.inputs.len() != program.input_count as usize
        || request.outputs.len() != program.outputs.len()
    {
        return Err(invalid);
    }
    let mut shapes: Vec<&[u64]> = Vec::with_capacity(request.inputs.len());
    for (port, (tensor, bytes)) in request.inputs.iter().enumerate() {
        let dtype = *program.dtypes.get(port).ok_or(invalid)?;
        let rank = program.dims.get(port).map_or(0, Vec::len);
        if tensor.port as usize != port
            || tensor.dtype != dtype
            || tensor.rank as usize != rank
            || tensor.reserved != 0
        {
            return Err(invalid);
        }
        let shape = tensor.shape.get(..rank).ok_or(invalid)?;
        shapes.push(shape);
        let width = onnx_graph_dtype_width(dtype).ok_or(invalid)?;
        let expected = shape
            .iter()
            .try_fold(width, |a, d| a.checked_mul(*d))
            .ok_or(invalid)?;
        if bytes.len() as u64 != expected {
            return Err(invalid);
        }
    }
    let symbols = program.bind(&shapes).ok_or(invalid)?;
    // Static input dimensions must equal the head's.
    for (port, shape) in shapes.iter().enumerate() {
        let dims = program
            .dims_with(u32::try_from(port).map_err(|_| invalid)?, &symbols)
            .ok_or(invalid)?;
        if dims.as_slice() != *shape {
            return Err(invalid);
        }
    }
    for (port, (descriptor, bytes)) in request.outputs.iter().enumerate() {
        let value = *program.outputs.get(port).ok_or(invalid)?;
        let dtype = *program.dtypes.get(value as usize).ok_or(invalid)?;
        let need = program.bytes_with(value, &symbols).ok_or(invalid)?;
        if descriptor.port as usize != port
            || descriptor.dtype != dtype
            || descriptor.reserved != 0
            || (bytes.len() as u64) < need
        {
            return Err(invalid);
        }
    }
    Ok(symbols)
}

fn dims_of(program: &GraphProgram, value: u32, symbols: &Symbols) -> Result<Dims, CpuGraphError> {
    program
        .dims_with(value, symbols)
        .and_then(|d| Dims::of(&d))
        .ok_or(CpuGraphError::Invalid("dims"))
}

fn bytes_len(
    program: &GraphProgram,
    value: u32,
    symbols: &Symbols,
) -> Result<usize, CpuGraphError> {
    program
        .bytes_with(value, symbols)
        .and_then(|b| usize::try_from(b).ok())
        .ok_or(CpuGraphError::Invalid("bytes"))
}

/// Where an operand's bytes are, given that the result is written elsewhere.
enum Source {
    Input(usize),
    Weight(usize),
    Arena(usize),
    Output(usize),
}

fn source_of(plan: &ArenaPlan, value: u32) -> Result<Source, CpuGraphError> {
    match plan.locations.get(value as usize) {
        Some(ValueLocation::Input(k)) => Ok(Source::Input(*k)),
        Some(ValueLocation::Weight(k)) => Ok(Source::Weight(*k)),
        Some(ValueLocation::Arena(offset)) => Ok(Source::Arena(
            usize::try_from(*offset).map_err(|_| CpuGraphError::Invalid("offset"))?,
        )),
        Some(ValueLocation::Output(port)) => Ok(Source::Output(*port)),
        _ => Err(CpuGraphError::Invalid("an operand has no location")),
    }
}

fn execute(
    run: &mut ClaimedRun,
    request: &mut RequestIo<'_>,
    symbols: &Symbols,
    lease: &mut Lease<'_>,
) -> Result<Vec<OutputAnswer>, CpuGraphError> {
    let program = Arc::clone(&run.program);
    let plan = Arc::clone(&run.plan);
    let weights = Arc::clone(&run.weights);
    let node_kernels = Arc::clone(&run.kernels);
    let isa = Isa::configured();
    let inputs: Vec<&[u8]> = request.inputs.iter().map(|(_, b)| *b).collect();
    // The seat's workspace: the plan's arena, then each
    // participant's staging scratch.
    let front = run.plan_arena.min(run.arena.len());
    let (arena, rest) = run.arena.split_at_mut(front);
    let scratch = rest;
    let packed: &[u8] = &run.packed;
    let mut workers = Workers::new(lease, scratch, run.scratch_per_participant);
    #[cfg(feature = "graph-node-profile")]
    let run_started = std::time::Instant::now();
    for (index, node) in program.nodes.iter().enumerate() {
        #[cfg(feature = "graph-node-profile")]
        let node_started = std::time::Instant::now();
        let kernel = node_kernels
            .get(index)
            .copied()
            .unwrap_or(NodeKernel::General);
        let result_len = bytes_len(&program, node.result, symbols)?;
        let mut operands: Vec<(Source, usize)> = Vec::with_capacity(node.operands.len());
        for operand in &node.operands {
            operands.push((
                source_of(&plan, *operand)?,
                bytes_len(&program, *operand, symbols)?,
            ));
        }
        let target = plan
            .locations
            .get(node.result as usize)
            .copied()
            .ok_or(CpuGraphError::Invalid("result"))?;
        match target {
            ValueLocation::Arena(offset) => {
                let offset =
                    usize::try_from(offset).map_err(|_| CpuGraphError::Invalid("offset"))?;
                let arena_len = arena.len();
                let (low, rest) = arena.split_at_mut(offset.min(arena_len));
                let (result, high) = rest.split_at_mut(result_len.min(rest.len()));
                if result.len() != result_len {
                    return Err(CpuGraphError::Invalid("arena"));
                }
                let outputs: Vec<&[u8]> = request.outputs.iter().map(|(_, b)| &**b).collect();
                let reads = resolve(
                    &operands,
                    &inputs,
                    &weights,
                    &run.weight_ranges,
                    &outputs,
                    None,
                    Some((&*low, offset, &*high, offset + result_len)),
                )?;
                compute(
                    &program,
                    node,
                    &reads,
                    result,
                    symbols,
                    kernel,
                    packed,
                    &mut workers,
                    isa,
                )?;
            }
            ValueLocation::Output(port) => {
                let outputs_len = request.outputs.len();
                let (before, rest) = request.outputs.split_at_mut(port.min(outputs_len));
                let ((_, target), after) = rest
                    .split_first_mut()
                    .ok_or(CpuGraphError::Invalid("output"))?;
                let result = target
                    .get_mut(..result_len)
                    .ok_or(CpuGraphError::Invalid("capacity"))?;
                let others: Vec<&[u8]> = before
                    .iter()
                    .map(|(_, b)| &**b)
                    .chain(std::iter::once(&[][..]))
                    .chain(after.iter().map(|(_, b)| &**b))
                    .collect();
                let reads = resolve(
                    &operands,
                    &inputs,
                    &weights,
                    &run.weight_ranges,
                    &others,
                    Some(port),
                    Some((&*arena, 0, &[][..], usize::MAX)),
                )?;
                compute(
                    &program,
                    node,
                    &reads,
                    result,
                    symbols,
                    kernel,
                    packed,
                    &mut workers,
                    isa,
                )?;
            }
            _ => {
                // A result nobody reads and no port names has a slot in v1 (it is never planned
                // as unused); reaching here is a program defect.
                return Err(CpuGraphError::Invalid("a result has no location"));
            }
        }
        #[cfg(feature = "graph-node-profile")]
        profile_node(index, node, kernel, isa, node_started, result_len);
    }
    #[cfg(feature = "graph-node-profile")]
    {
        let stats = controls::pool().stats();
        eprintln!(
            "graph-node-profile run_us={:.1} level={} participants={} parks={} parallel_steps={}",
            run_started.elapsed().as_secs_f64() * 1e6,
            isa.level().name(),
            workers.participants(),
            stats.worker_parks,
            stats.parallel_steps
        );
    }
    // Copies after the last node, then the answers. Each copy goes straight from its source into
    // the caller's buffer: no temporary (review of the S3 implementation, E3-6). An input, a weight
    // or an arena slot is never the caller's output buffer, and an output-to-output copy splits the
    // output list so the two buffers are borrowed apart.
    for (port, value) in &plan.copies {
        let len = bytes_len(&program, *value, symbols)?;
        let source = source_of(&plan, *value)?;
        let short = CpuGraphError::Invalid("copy");
        if let Source::Output(from) = source {
            if from == *port {
                continue;
            }
            let (low, high) = request.outputs.split_at_mut(from.max(*port));
            let (source_bytes, target_bytes) = if from < *port {
                (
                    &low.get(from).ok_or(short)?.1,
                    &mut high.first_mut().ok_or(short)?.1,
                )
            } else {
                let source_bytes = &high.first().ok_or(short)?.1;
                let target_bytes = &mut low.get_mut(*port).ok_or(short)?.1;
                (source_bytes, target_bytes)
            };
            target_bytes
                .get_mut(..len)
                .ok_or(short)?
                .copy_from_slice(source_bytes.get(..len).ok_or(short)?);
            continue;
        }
        let bytes: &[u8] = match source {
            Source::Input(k) => inputs.get(k).and_then(|b| b.get(..len)),
            Source::Weight(k) => {
                weight_slice(&weights, &run.weight_ranges, k).and_then(|b| b.get(..len))
            }
            Source::Arena(offset) => arena.get(offset..offset + len),
            Source::Output(_) => None,
        }
        .ok_or(short)?;
        let (_, target) = request.outputs.get_mut(*port).ok_or(short)?;
        target
            .get_mut(..len)
            .ok_or(CpuGraphError::Invalid("capacity"))?
            .copy_from_slice(bytes);
    }
    let mut answers = Vec::with_capacity(program.outputs.len());
    for value in &program.outputs {
        let dims = program
            .dims_with(*value, symbols)
            .ok_or(CpuGraphError::Invalid("dims"))?;
        let mut shape = [0_u64; 8];
        for (slot, d) in shape.iter_mut().zip(&dims) {
            *slot = *d;
        }
        answers.push((
            u32::try_from(dims.len()).unwrap_or(0),
            shape,
            program
                .bytes_with(*value, symbols)
                .ok_or(CpuGraphError::Invalid("bytes"))?,
        ));
    }
    Ok(answers)
}

fn weight_slice<'a>(weights: &'a [u8], ranges: &[(usize, usize)], k: usize) -> Option<&'a [u8]> {
    let (offset, length) = *ranges.get(k)?;
    weights.get(offset..offset + length)
}

/// The operands' bytes. `arena` is `(low, low_base, high, high_base)`: the arena split around the
/// result's slot, so a read can never alias the write.
#[allow(clippy::too_many_arguments)]
fn resolve<'a>(
    operands: &[(Source, usize)],
    inputs: &[&'a [u8]],
    weights: &'a [u8],
    ranges: &[(usize, usize)],
    outputs: &[&'a [u8]],
    writing_port: Option<usize>,
    arena: Option<(&'a [u8], usize, &'a [u8], usize)>,
) -> Result<Vec<&'a [u8]>, CpuGraphError> {
    let alias = CpuGraphError::Invalid("an operand aliases the result");
    let mut reads = Vec::with_capacity(operands.len());
    for (source, len) in operands {
        let bytes = match source {
            Source::Input(k) => inputs.get(*k).and_then(|b| b.get(..*len)),
            // A weight the span dropped (its convolution reads the packed region) is an empty operand: the vector kernel
            // never reads it, and a kernel that would (the general road) is held to its shape and refuses.
            Source::Weight(k) if ranges.get(*k).is_some_and(|r| *r == DROPPED_RANGE) => {
                Some(&[][..])
            }
            Source::Weight(k) => weight_slice(weights, ranges, *k).and_then(|b| b.get(..*len)),
            Source::Output(port) => {
                if Some(*port) == writing_port {
                    return Err(alias);
                }
                outputs.get(*port).and_then(|b| b.get(..*len))
            }
            Source::Arena(offset) => {
                let (low, _low_base, high, high_base) = arena.ok_or(alias)?;
                if offset + len <= low.len() {
                    low.get(*offset..offset + len)
                } else if *offset >= high_base {
                    high.get(offset - high_base..offset - high_base + len)
                } else {
                    return Err(alias);
                }
            }
        }
        .ok_or(CpuGraphError::Invalid("operand bytes"))?;
        reads.push(bytes);
    }
    Ok(reads)
}

// ---- CG2: the run's participants (TF-P02-092) ---------------------------------------------------

/// A node whose work (multiply-adds, window reads or elements) is below this runs on the caller
/// alone: cutting it would cost more in the step's hand-off than its cells save. Measured on the
/// YuNet run at 8 participants (CG2 evidence §3): run_graph p50 was flat from 0 to 16 Ki (the
/// pool's workers spin between the nodes of one run, so a step costs a few hundred nanoseconds)
/// and rose by about 50 µs at 64 Ki and 0.3 ms at 256 Ki; 16 Ki keeps the tiny nodes (a few
/// microseconds of work: the 3×3 score heads, Sigmoid, the small Transposes) on the caller.
pub const INLINE_WORK: usize = 16 * 1024;

/// Cells per participant a cut node aims at: more cells than participants even out the cells'
/// unequal costs (edge tiles, halo rows) and a participant that starts late. Measured (CG2
/// evidence §3): 2 beat 4 by about 80 µs at 8 participants, and 1 to 4 were within noise at 2 and 4.
pub const CELLS_PER_PARTICIPANT: usize = 16;

/// The work (multiply-adds, window reads or elements) one participant of a cut node must have to be worth its wake-up: a node
/// is cut over `work / PER_PARTICIPANT_WORK` participants at most (and never over more than the run's lease).
pub const PER_PARTICIPANT_WORK: usize = 128 * 1024;

/// How many times cheaper than a multiply-add one element of a broadcast Add, Sub, Mul or Div is (a load pair, one operation, a
/// store): such a node is cut only from `INLINE_WORK * BINARY_CHEAPNESS` elements. Measured on the Supertonic estimator (240 Mul
/// nodes a run): cutting every node over 16 Ki elements cost more in hand-offs than it saved.
const BINARY_CHEAPNESS: usize = 16;

/// How many multiply-adds one element of a node that walks coordinates (Pad, Where, Slice) costs.
const COORDINATE_COST: usize = 16;

/// As [`COORDINATE_COST`] for an element of a LayerNormalization row (three passes, a division and a square root a row).
const ROW_COST: usize = 16;

/// As [`COORDINATE_COST`] for an element of a Softmax row (a binary64 exponential and a division).
const SOFTMAX_COST: usize = 64;

/// As [`BINARY_CHEAPNESS`] for a Transpose (a strided copy an element).
const TRANSPOSE_CHEAPNESS: usize = 8;

/// The seat's workspace: the plan's arena, then [`MAX_PARTICIPANTS`] staging
/// scratch slots of `scratch_per_participant` each (CG2: one per staging participant the seat can be
/// granted, so a run never allocates scratch, whatever its lease).
fn seat_workspace(plan_arena: u64, scratch_per_participant: u64) -> Option<u64> {
    plan_arena.checked_add(scratch_per_participant.checked_mul(MAX_PARTICIPANTS as u64)?)
}

/// A run's participants: the lease taken once per `run_graph` and each participant's staging
/// scratch slot of the seat.
struct Workers<'l, 'p, 's> {
    lease: &'l mut Lease<'p>,
    scratch: [&'s mut [u8]; GRAPH_PARTICIPANTS],
}

impl<'l, 'p, 's> Workers<'l, 'p, 's> {
    fn new(lease: &'l mut Lease<'p>, scratch: &'s mut [u8], per: usize) -> Self {
        let mut slots: [&'s mut [u8]; GRAPH_PARTICIPANTS] = Default::default();
        if per > 0 {
            for (slot, part) in slots.iter_mut().zip(scratch.chunks_mut(per)) {
                *slot = part;
            }
        }
        Workers {
            lease,
            scratch: slots,
        }
    }

    fn participants(&self) -> usize {
        self.lease.participants().min(GRAPH_PARTICIPANTS)
    }

    /// The cells a node of `work` aims at: one (the caller alone) for a small node or a lease of
    /// one participant.
    fn wanted(&self, work: usize) -> usize {
        self.wanted_by(work, GRAPH_PARTICIPANTS)
    }

    /// [`Workers::wanted`] for a node that stages into scratch slots: at most [`MAX_PARTICIPANTS`] take part.
    fn wanted_staged(&self, work: usize) -> usize {
        self.wanted_by(work, MAX_PARTICIPANTS)
    }

    fn wanted_by(&self, work: usize, limit: usize) -> usize {
        let participants = self.participants().min(limit);
        if participants <= 1 || work < inline_work() {
            1
        } else {
            // A helper that is woken for a step costs the caller a wake-up whether or not the step is worth it, so a node
            // asks for as many participants as its work pays for.
            let paid = if forced_cut() {
                participants
            } else {
                (work / PER_PARTICIPANT_WORK).clamp(1, participants)
            };
            if paid <= 1 {
                1
            } else {
                paid * CELLS_PER_PARTICIPANT
            }
        }
    }

    /// Runs `body` on every cell of `grid` over `out`: on the caller alone for one cell or one
    /// participant, otherwise as one step of the lease, participant `p` with scratch slot `p`.
    /// A cell whose body refuses fails the node; a panic in a cell is resumed here once every
    /// participant has stopped (the pool's rule), and the plugin answers `PANIC`.
    fn cells(
        &mut self,
        grid: Option<Grid>,
        out: &mut [u8],
        body: &(dyn Fn(&mut Cell<'_>, &mut [u8]) -> simd::GraphKernelResult + Sync),
    ) -> Result<(), CpuGraphError> {
        self.cells_by(grid, out, GRAPH_PARTICIPANTS, body)
    }

    /// [`Workers::cells`] for a body that stages into its scratch slot: the first [`MAX_PARTICIPANTS`] participants only.
    fn cells_staged(
        &mut self,
        grid: Option<Grid>,
        out: &mut [u8],
        body: &(dyn Fn(&mut Cell<'_>, &mut [u8]) -> simd::GraphKernelResult + Sync),
    ) -> Result<(), CpuGraphError> {
        self.cells_by(grid, out, MAX_PARTICIPANTS, body)
    }

    fn cells_by(
        &mut self,
        grid: Option<Grid>,
        out: &mut [u8],
        limit: usize,
        body: &(dyn Fn(&mut Cell<'_>, &mut [u8]) -> simd::GraphKernelResult + Sync),
    ) -> Result<(), CpuGraphError> {
        let failure = shortfall(GraphKernelRefusal::Shortfall);
        let grid = grid.ok_or(failure)?;
        let cells = grid.cells();
        if cells == 0 {
            return Ok(());
        }
        let split = PlaneSplit::new(out, grid).map_err(|_| failure)?;
        let participants = self.participants().min(limit).min(cells);
        if participants <= 1 {
            let [scratch, ..] = &mut self.scratch;
            for index in 0..cells {
                fault::cell(index);
                let mut cell = split.claim(index).ok_or(failure)?;
                body(&mut cell, scratch).map_err(shortfall)?;
            }
            return Ok(());
        }
        // The first refusal's kind: 0 none, 1 a shortfall, 2 a misaligned cell.
        let failed = AtomicU8::new(0);
        let slots = self.scratch.get_mut(..participants).ok_or(failure)?;
        self.lease
            .run_with_scratch(cells, slots, &|task, scratch| {
                if failed.load(Ordering::Relaxed) != 0 {
                    return;
                }
                fault::cell(task);
                let outcome = split
                    .claim(task)
                    .ok_or(GraphKernelRefusal::Shortfall)
                    .and_then(|mut cell| body(&mut cell, scratch));
                if let Err(refusal) = outcome {
                    let kind = match refusal {
                        GraphKernelRefusal::Shortfall => 1,
                        GraphKernelRefusal::Misaligned => 2,
                    };
                    let _ = failed.compare_exchange(0, kind, Ordering::Relaxed, Ordering::Relaxed);
                }
            })
            .map_err(|_| failure)?;
        match failed.into_inner() {
            0 => {}
            2 => return Err(shortfall(GraphKernelRefusal::Misaligned)),
            _ => return Err(failure),
        }
        Ok(())
    }
}

/// True when a test control forces the cut threshold (`fault-injection` only): the node then asks for every participant of the lease
/// whatever its work, so a tiny node is still cut into the cells the control exists to reach (one panic or one count per cell).
fn forced_cut() -> bool {
    #[cfg(feature = "fault-injection")]
    {
        controls::inline_work().is_some()
    }
    #[cfg(not(feature = "fault-injection"))]
    false
}

/// [`INLINE_WORK`], or what a test's controls set (`fault-injection` only). A constant: the threshold is measured by
/// a build with another value, never read from the environment.
fn inline_work() -> usize {
    #[cfg(feature = "fault-injection")]
    if let Some(work) = controls::inline_work() {
        return work;
    }
    INLINE_WORK
}

/// What the controls set (`fault-injection` only): another pool than the process-wide one, a lower
/// participant ceiling, and another inline threshold, so one test process can run the same graph
/// at 1, 2, 3 and 8 participants with every node cut. Without the feature: the global pool, its
/// own ceiling and [`INLINE_WORK`].
pub mod controls {
    use tenta_cpu_simd::WorkerPool;

    #[cfg(feature = "fault-injection")]
    use std::sync::Mutex;
    #[cfg(feature = "fault-injection")]
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg(feature = "fault-injection")]
    static POOL: Mutex<Option<&'static WorkerPool>> = Mutex::new(None);
    #[cfg(feature = "fault-injection")]
    static PARTICIPANTS: AtomicUsize = AtomicUsize::new(0);
    #[cfg(feature = "fault-injection")]
    static INLINE: AtomicUsize = AtomicUsize::new(usize::MAX);

    /// Runs graphs on `pool` instead of the process-wide pool (`None`: the global one again).
    #[cfg(feature = "fault-injection")]
    pub fn use_pool(pool: Option<&'static WorkerPool>) {
        *POOL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = pool;
    }

    /// Caps the participants a run asks for (`None`: the pool's own ceiling).
    #[cfg(feature = "fault-injection")]
    pub fn limit_participants(participants: Option<usize>) {
        PARTICIPANTS.store(participants.unwrap_or(0), Ordering::SeqCst);
    }

    /// Cuts every node whose work is at least `work` (`None`: [`super::INLINE_WORK`]).
    #[cfg(feature = "fault-injection")]
    pub fn cut_from(work: Option<usize>) {
        INLINE.store(work.unwrap_or(usize::MAX), Ordering::SeqCst);
    }

    #[cfg(feature = "fault-injection")]
    pub(super) fn inline_work() -> Option<usize> {
        let work = INLINE.load(Ordering::Relaxed);
        (work != usize::MAX).then_some(work)
    }

    pub(super) fn pool() -> &'static WorkerPool {
        #[cfg(feature = "fault-injection")]
        if let Some(pool) = *POOL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return pool;
        }
        WorkerPool::global()
    }

    pub(super) fn max_participants(pool: &WorkerPool) -> usize {
        #[cfg(feature = "fault-injection")]
        {
            let cap = PARTICIPANTS.load(Ordering::Relaxed);
            if cap > 0 {
                return cap.min(super::GRAPH_PARTICIPANTS);
            }
        }
        // A pool capped below the lease ceiling (`--cpu-participants`) keeps its cap.
        if pool.max_participants() < super::MAX_PARTICIPANTS {
            pool.max_participants()
        } else {
            super::GRAPH_PARTICIPANTS
        }
    }
}

/// Deliberate misbehaviour for the refusal controls (`fault-injection` only): a panic inside one
/// cell of the next cut node, on whichever participant runs it.
pub mod fault {
    #[cfg(feature = "fault-injection")]
    static PANIC_IN_CELL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// Arms a panic in cell `cell` of the next node that runs that cell (`None` disarms).
    #[cfg(feature = "fault-injection")]
    pub fn panic_in_cell(cell: Option<usize>) {
        PANIC_IN_CELL.store(
            cell.map_or(0, |c| c + 1),
            std::sync::atomic::Ordering::SeqCst,
        );
    }

    #[inline(always)]
    #[allow(clippy::missing_const_for_fn)]
    pub(super) fn cell(_index: usize) {
        #[cfg(feature = "fault-injection")]
        if _index + 1 == PANIC_IN_CELL.load(std::sync::atomic::Ordering::Relaxed)
            && PANIC_IN_CELL
                .compare_exchange(
                    _index + 1,
                    0,
                    std::sync::atomic::Ordering::SeqCst,
                    std::sync::atomic::Ordering::SeqCst,
                )
                .is_ok()
        {
            injected();
        }
    }

    #[cfg(feature = "fault-injection")]
    #[allow(clippy::panic)]
    fn injected() -> ! {
        panic!("the CPU backend was told to panic inside a graph cell")
    }
}

#[allow(clippy::too_many_arguments)]
fn compute(
    program: &GraphProgram,
    node: &GraphNode,
    reads: &[&[u8]],
    out: &mut [u8],
    symbols: &Symbols,
    node_kernel: NodeKernel,
    packed: &[u8],
    workers: &mut Workers<'_, '_, '_>,
    isa: Isa,
) -> Result<(), CpuGraphError> {
    let operand = |i: usize| -> Result<(&[u8], Dims), CpuGraphError> {
        let value = *node
            .operands
            .get(i)
            .ok_or(CpuGraphError::Invalid("operand"))?;
        Ok((
            reads
                .get(i)
                .copied()
                .ok_or(CpuGraphError::Invalid("operand"))?,
            dims_of(program, value, symbols)?,
        ))
    };
    let od = dims_of(program, node.result, symbols)?;
    let width = onnx_graph_dtype_width(node.dtype)
        .and_then(|w| usize::try_from(w).ok())
        .ok_or(CpuGraphError::Invalid("dtype"))?;
    let count = od
        .count()
        .and_then(|c| usize::try_from(c).ok())
        .ok_or(CpuGraphError::Invalid("count"))?;
    let short = CpuGraphError::Invalid("a kernel operand is shorter than its shape");
    // An elementwise f32 node over `count` elements, cut into bands of one plane.
    let elementwise_work =
        |workers: &mut Workers<'_, '_, '_>,
         out: &mut [u8],
         work: usize,
         body: &(dyn Fn(std::ops::Range<usize>, &mut [u8]) -> simd::GraphKernelResult + Sync)|
         -> Result<(), CpuGraphError> {
            let bytes = count.checked_mul(4).ok_or(short)?;
            let grid = simd::elementwise_grid(bytes, workers.wanted(work));
            workers.cells(grid, out.get_mut(..bytes).ok_or(short)?, &|cell, _| {
                let span = cell.span();
                simd::check_cut(&span, simd::ELEMENTWISE_UNIT, bytes)?;
                body(
                    span,
                    cell.plane_mut(0).ok_or(GraphKernelRefusal::Shortfall)?,
                )
            })
        };
    // `cheapness`: how many times cheaper than a multiply-add an element is, so a node of one operation an element needs that
    // many times the elements before a cut pays for its hand-off
    let elementwise_cheap =
        |workers: &mut Workers<'_, '_, '_>,
         out: &mut [u8],
         cheapness: usize,
         body: &(dyn Fn(std::ops::Range<usize>, &mut [u8]) -> simd::GraphKernelResult + Sync)|
         -> Result<(), CpuGraphError> {
            elementwise_work(workers, out, count / cheapness.max(1), body)
        };
    let elementwise = |workers: &mut Workers<'_, '_, '_>,
                       out: &mut [u8],
                       body: &(
                            dyn Fn(std::ops::Range<usize>, &mut [u8]) -> simd::GraphKernelResult
                                + Sync
                        )| { elementwise_cheap(workers, out, 1, body) };
    // A node of `rows` independent rows of `row_elements` f32, cut into blocks of whole rows.
    let rows_cut = |workers: &mut Workers<'_, '_, '_>,
                    out: &mut [u8],
                    rows: usize,
                    row_elements: usize,
                    work: usize,
                    body: &(dyn Fn(usize, &mut [u8]) + Sync)|
     -> Result<(), CpuGraphError> {
        let row_bytes = row_elements.checked_mul(4).ok_or(short)?;
        let bytes = rows.checked_mul(row_bytes).ok_or(short)?;
        if bytes == 0 {
            return Ok(());
        }
        let grid = simd::rows_grid(rows, row_bytes, workers.wanted(work));
        workers.cells(grid, out.get_mut(..bytes).ok_or(short)?, &|cell, _| {
            for row in cell.planes() {
                body(
                    row,
                    cell.plane_mut(row).ok_or(GraphKernelRefusal::Shortfall)?,
                );
            }
            Ok(())
        })
    };
    match &node.op {
        GraphOp::Conv {
            group,
            kernel,
            pads,
            strides,
            dilations,
        } => {
            let (x, xd) = operand(0)?;
            let (w, wd) = operand(1)?;
            let bias = if node.operands.len() == 3 {
                Some(operand(2)?.0)
            } else {
                None
            };
            let params = ConvParams {
                group: *group,
                kernel: *kernel,
                pads: *pads,
                strides: *strides,
                dilations: *dilations,
            };
            // the vector kernels read a window of the kernel's own extent: a dilated Conv takes the general kernel
            if *dilations != [1, 1]
                || !conv_fast(
                    node_kernel,
                    x,
                    xd,
                    wd,
                    params,
                    out,
                    od,
                    packed,
                    workers,
                    isa,
                )?
            {
                // the general kernel's planes (batch item × output channel) are independent
                let plane_bytes = usize::try_from(od.get(2) * od.get(3))
                    .ok()
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(short)?;
                let planes = usize::try_from(xd.get(0) * wd.get(0)).map_err(|_| short)?;
                let taps = usize::try_from(wd.get(1) * params.kernel[0] * params.kernel[1])
                    .map_err(|_| short)?;
                rows_cut(
                    workers,
                    out,
                    planes,
                    plane_bytes / 4,
                    count.saturating_mul(taps),
                    &|plane, out| {
                        kernels::conv_plane_f32(x, xd, w, wd, bias, params, od, plane, out);
                    },
                )?;
            }
        }
        GraphOp::MaxPool {
            kernel,
            pads,
            strides,
        } => {
            let (x, xd) = operand(0)?;
            if !maxpool_fast(x, xd, *kernel, *pads, *strides, out, od, workers, isa)? {
                kernels::maxpool_f32(x, xd, *kernel, *pads, *strides, out, od);
            }
        }
        GraphOp::Resize {
            scales,
            linear: true,
        } => {
            let (x, xd) = operand(0)?;
            if !kernels::resize_linear_f32(x, xd, scales, out, od) {
                return Err(shortfall(GraphKernelRefusal::Shortfall));
            }
        }
        GraphOp::Resize {
            scales,
            linear: false,
        } => {
            let (x, xd) = operand(0)?;
            match simd::resize_rows(od, width) {
                Some((_, row_bytes)) if row_bytes > 0 => {
                    let grid = simd::resize_grid(od, width, workers.wanted(count));
                    workers.cells(grid, out, &|cell, _| {
                        let span = cell.span();
                        let rows = span.start / row_bytes..span.end / row_bytes;
                        let target = cell.plane_mut(0).ok_or(GraphKernelRefusal::Shortfall)?;
                        simd::resize_nearest_rows(x, xd, scales, width, target, od, rows)
                    })?;
                }
                _ => simd::resize_nearest(x, xd, scales, width, out, od).map_err(shortfall)?,
            }
        }
        GraphOp::Add => {
            let (a, ad) = operand(0)?;
            let (b, bd) = operand(1)?;
            let kind = match node.dtype {
                66 => AddKind::F32,
                80 => AddKind::I32,
                98 => AddKind::I64,
                _ => return Err(CpuGraphError::Invalid("add dtype")),
            };
            if kind == AddKind::F32 && ad == od && bd == od {
                elementwise(workers, out, &|span, out| {
                    simd::add_same(
                        isa,
                        simd::AddSame {
                            a: a.get(span.clone()).ok_or(GraphKernelRefusal::Shortfall)?,
                            b: b.get(span.clone()).ok_or(GraphKernelRefusal::Shortfall)?,
                            out,
                            count: span.len() / 4,
                        },
                    )
                })?;
            } else if kind == AddKind::F32 {
                elementwise_cheap(workers, out, BINARY_CHEAPNESS, &|span, out| {
                    kernels::add_f32_range(a, ad, b, bd, out, od, span.start / 4, span.len() / 4);
                    Ok(())
                })?;
            } else {
                kernels::add(kind, a, ad, b, bd, out, od);
            }
        }
        GraphOp::Relu => {
            let x = operand(0)?.0;
            elementwise(workers, out, &|span, out| {
                simd::relu(
                    isa,
                    simd::Relu {
                        x: x.get(span.clone()).ok_or(GraphKernelRefusal::Shortfall)?,
                        out,
                        count: span.len() / 4,
                    },
                )
            })?;
        }
        GraphOp::Sigmoid => {
            let x = operand(0)?.0;
            elementwise(workers, out, &|span, out| {
                let x = x.get(span.clone()).ok_or(GraphKernelRefusal::Shortfall)?;
                kernels::sigmoid_f32(x, out, span.len() / 4);
                Ok(())
            })?;
        }
        GraphOp::Transpose { perm } => {
            let (x, xd) = operand(0)?;
            if xd.rank == 4 && width == 4 && perm.as_slice() == [0, 2, 3, 1] {
                let grid = simd::transpose_grid(xd, workers.wanted(count));
                workers.cells(grid, out, &|cell, _| {
                    simd::transpose_to_channels_last_band(x, xd, cell)
                })?;
            } else {
                // any other permutation: cut by output elements, the source offset stepped along the last axis
                let bytes = count.checked_mul(width).ok_or(short)?;
                let grid =
                    simd::elementwise_grid(bytes, workers.wanted(count / TRANSPOSE_CHEAPNESS));
                workers.cells(grid, out.get_mut(..bytes).ok_or(short)?, &|cell, _| {
                    let span = cell.span();
                    kernels::transpose_range(
                        x,
                        xd,
                        perm,
                        width,
                        cell.plane_mut(0).ok_or(GraphKernelRefusal::Shortfall)?,
                        od,
                        span.start / width,
                        span.len() / width,
                    );
                    Ok(())
                })?;
            }
        }
        GraphOp::Reshape | GraphOp::Identity => {
            kernels::copy(operand(0)?.0, out, count * width);
        }
        GraphOp::Mul => {
            let (a, ad) = operand(0)?;
            let (b, bd) = operand(1)?;
            elementwise_cheap(workers, out, BINARY_CHEAPNESS, &|span, out| {
                kernels::mul_f32_range(a, ad, b, bd, out, od, span.start / 4, span.len() / 4);
                Ok(())
            })?;
        }
        GraphOp::BatchNormalization { epsilon } => {
            let (x, xd) = operand(0)?;
            kernels::batchnorm_f32(
                x,
                xd,
                operand(1)?.0,
                operand(2)?.0,
                operand(3)?.0,
                operand(4)?.0,
                f32::from_bits(*epsilon),
                out,
            );
        }
        GraphOp::GlobalAveragePool => {
            let (x, xd) = operand(0)?;
            kernels::global_average_pool_f32(x, xd, out);
        }
        GraphOp::HardSigmoid { alpha, beta } => {
            let x = operand(0)?.0;
            kernels::hardsigmoid_f32(x, f32::from_bits(*alpha), f32::from_bits(*beta), out, count);
        }
        GraphOp::ConvTranspose { kernel } => {
            let (x, xd) = operand(0)?;
            let (w, wd) = operand(1)?;
            let bias = if node.operands.len() == 3 {
                Some(operand(2)?.0)
            } else {
                None
            };
            kernels::conv_transpose_f32(x, xd, w, wd, bias, *kernel, out, od);
        }
        GraphOp::Sub => {
            let (a, ad) = operand(0)?;
            let (b, bd) = operand(1)?;
            elementwise_cheap(workers, out, BINARY_CHEAPNESS, &|span, out| {
                kernels::sub_f32_range(a, ad, b, bd, out, od, span.start / 4, span.len() / 4);
                Ok(())
            })?;
        }
        GraphOp::Div => {
            let (a, ad) = operand(0)?;
            let (b, bd) = operand(1)?;
            elementwise_cheap(workers, out, BINARY_CHEAPNESS, &|span, out| {
                kernels::div_f32_range(a, ad, b, bd, out, od, span.start / 4, span.len() / 4);
                Ok(())
            })?;
        }
        GraphOp::Sqrt => kernels::sqrt_f32(operand(0)?.0, out, count),
        GraphOp::Erf => {
            let x = operand(0)?.0;
            elementwise(workers, out, &|span, out| {
                let x = x.get(span.clone()).ok_or(GraphKernelRefusal::Shortfall)?;
                kernels::erf_f32_lanes(x, out, span.len() / 4);
                Ok(())
            })?;
        }
        GraphOp::Tanh => kernels::tanh_f32(operand(0)?.0, out, count),
        GraphOp::Sin => kernels::sin_f32(operand(0)?.0, out, count),
        GraphOp::Cos => kernels::cos_f32(operand(0)?.0, out, count),
        GraphOp::Exp => kernels::exp_f32(operand(0)?.0, out, count),
        GraphOp::Softplus => kernels::softplus_f32(operand(0)?.0, out, count),
        GraphOp::Reciprocal => kernels::reciprocal_f32(operand(0)?.0, out, count),
        GraphOp::Clip { lo, hi } => kernels::clip_f32(operand(0)?.0, *lo, *hi, out, count),
        GraphOp::PRelu => {
            let (x, xd) = operand(0)?;
            let (slope, sd) = operand(1)?;
            kernels::prelu_f32(x, xd, slope, sd, out, od);
        }
        GraphOp::Equal => {
            let (a, ad) = operand(0)?;
            let (b, bd) = operand(1)?;
            kernels::equal_f32(a, ad, b, bd, out, od);
        }
        GraphOp::Where => {
            let (c, cd) = operand(0)?;
            let (x, xd) = operand(1)?;
            let (y, yd) = operand(2)?;
            elementwise_work(workers, out, count * COORDINATE_COST, &|span, out| {
                kernels::where_f32_range(
                    c,
                    cd,
                    x,
                    xd,
                    y,
                    yd,
                    out,
                    od,
                    span.start / 4,
                    span.len() / 4,
                );
                Ok(())
            })?;
        }
        GraphOp::Cast { from, to } => kernels::cast_f32_u8(operand(0)?.0, *from, *to, out, count),
        GraphOp::Pow => kernels::square_f32(operand(0)?.0, out, count),
        GraphOp::ReduceMean => {
            let (x, xd) = operand(0)?;
            kernels::reduce_mean_last_f32(x, xd, out);
        }
        GraphOp::ReduceSum => {
            let (x, xd) = operand(0)?;
            kernels::reduce_sum_last_f32(x, xd, out);
        }
        GraphOp::ArgMax => {
            let (x, xd) = operand(0)?;
            kernels::arg_max_last_f32(x, xd, out);
        }
        GraphOp::ReduceMax => {
            let (x, xd) = operand(0)?;
            kernels::reduce_max_last_f32(x, xd, out);
        }
        GraphOp::LayerNorm { epsilon } => {
            let (x, xd) = operand(0)?;
            let (scale, _) = operand(1)?;
            let bias = if node.operands.len() == 3 {
                Some(operand(2)?.0)
            } else {
                None
            };
            let n = usize::try_from(xd.get(xd.rank.saturating_sub(1))).map_err(|_| short)?;
            let rows = count / n.max(1);
            rows_cut(workers, out, rows, n, count * ROW_COST, &|row, out| {
                kernels::layer_norm_row(x, n, row, scale, bias, *epsilon, out);
            })?;
        }
        GraphOp::Squeeze { .. } | GraphOp::Unsqueeze { .. } => {
            kernels::copy(operand(0)?.0, out, count * width);
        }
        GraphOp::Expand { .. } => {
            let (x, xd) = operand(0)?;
            kernels::expand_f32(x, xd, out, od);
        }
        GraphOp::Tile { .. } => {
            let (x, xd) = operand(0)?;
            kernels::tile_f32(x, xd, out, od);
        }
        GraphOp::Pad { pads, edge, value } => {
            let (x, xd) = operand(0)?;
            elementwise_work(workers, out, count * COORDINATE_COST, &|span, out| {
                kernels::pad_f32_range(
                    x,
                    xd,
                    pads,
                    *edge,
                    *value,
                    out,
                    od,
                    span.start / 4,
                    span.len() / 4,
                );
                Ok(())
            })?;
        }
        GraphOp::Fill { value, .. } => kernels::fill_f32(*value, out, count),
        GraphOp::ConstantList { values, .. } => kernels::constant_list_f32(values, out),
        GraphOp::Embedding => {
            let (table, td) = operand(0)?;
            let (ids, _) = operand(1)?;
            let rows = td.extent[0];
            let row = td.extent[1];
            kernels::embedding_f32(
                table,
                rows,
                usize::try_from(row).map_err(|_| CpuGraphError::Invalid("row"))?,
                ids,
                out,
            );
        }
        GraphOp::MatMul => {
            let (a, ad) = operand(0)?;
            let (b, bd) = operand(1)?;
            match kernels::MatMulPlan::new(a, ad, b, bd, out.len(), od) {
                Some(plan) if plan.n > 0 && plan.rows() > 0 => {
                    // cut by output rows, four to a block: each element is the scalar sequence whatever the cut
                    let bytes = plan
                        .rows()
                        .checked_mul(plan.n * 4)
                        .ok_or(CpuGraphError::Invalid("count"))?;
                    let grid = simd::matmul_grid(plan.rows(), plan.n, workers.wanted(plan.work()));
                    workers.cells(grid, out.get_mut(..bytes).ok_or(short)?, &|cell, _| {
                        let planes = cell.planes();
                        let mut row = planes.start;
                        while row < planes.end {
                            let rows = plan.group_rows(row).min(planes.end - row);
                            let mut outs = cell
                                .planes_mut::<{ kernels::MM_ROWS }>(row, rows)
                                .ok_or(GraphKernelRefusal::Shortfall)?;
                            plan.group(a, b, row, rows, &mut outs);
                            row += rows;
                        }
                        Ok(())
                    })?;
                }
                _ => kernels::matmul_f32(a, ad, b, bd, out, od),
            }
        }
        GraphOp::Softmax => {
            let (x, xd) = operand(0)?;
            let n = usize::try_from(xd.get(xd.rank.saturating_sub(1))).map_err(|_| short)?;
            let rows = count / n.max(1);
            rows_cut(workers, out, rows, n, count * SOFTMAX_COST, &|row, out| {
                kernels::softmax_row(x, n, row, out);
            })?;
        }
        GraphOp::AveragePool { kernel, strides } => {
            let (x, xd) = operand(0)?;
            kernels::averagepool_f32(x, xd, *kernel, *strides, out, od);
        }
        GraphOp::Concat { axis } => {
            let rank = i64::try_from(od.rank).map_err(|_| CpuGraphError::Invalid("rank"))?;
            if *axis < -rank || *axis >= rank {
                return Err(CpuGraphError::Invalid("concat axis"));
            }
            let axis = usize::try_from(if *axis < 0 { *axis + rank } else { *axis })
                .map_err(|_| CpuGraphError::Invalid("concat axis"))?;
            let operands = (0..node.operands.len())
                .map(&operand)
                .collect::<Result<Vec<_>, _>>()?;
            kernels::concat(&operands, axis, width, out, od);
        }
        GraphOp::Slice {
            starts,
            ends,
            axes,
            steps,
        } => {
            let (x, xd) = operand(0)?;
            let rank = i64::try_from(xd.rank).map_err(|_| CpuGraphError::Invalid("rank"))?;
            let mut selection = Vec::with_capacity(starts.len());
            for (((start, end), axis), step) in starts.iter().zip(ends).zip(axes).zip(steps) {
                if *axis < -rank || *axis >= rank {
                    return Err(CpuGraphError::Invalid("slice axis"));
                }
                let axis = usize::try_from(if *axis < 0 { *axis + rank } else { *axis })
                    .map_err(|_| CpuGraphError::Invalid("slice axis"))?;
                selection.push((axis, *start, *end, *step));
            }
            if width == 4 {
                elementwise_work(workers, out, count * COORDINATE_COST, &|span, out| {
                    kernels::slice_range(
                        x,
                        xd,
                        &selection,
                        width,
                        out,
                        od,
                        span.start / 4,
                        span.len() / 4,
                    );
                    Ok(())
                })?;
            } else {
                kernels::slice(x, xd, &selection, width, out, od);
            }
        }
    }
    Ok(())
}

// ---- CG1: the vector kernels and their packed weights (TF-P02-092) -----------------------------

/// How a program node runs. Chosen at `begin_graph_load` from the node's attributes and its
/// weight's static shape, so every run of the load takes the same road.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeKernel {
    /// The S3 kernels of [`crate::graph_kernels`]: every node that is not a convolution, and a
    /// convolution whose weight is not a weight value or whose shape the vector kernels do not
    /// take (a column stride above 2). MaxPool, Relu, Add and Resize choose their vector road at
    /// the run from the shapes alone.
    General,
    /// A 1×1, group-1, stride-1, unpadded convolution ([`simd::Pointwise`]).
    Pointwise(Packed),
    /// Any other convolution with a column stride of 1 or 2 ([`simd::Direct`]).
    Direct(Packed),
}

/// Where a convolution's packed weights are in the seat's packed region, and what was packed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Packed {
    /// Byte offset in the packed region (a multiple of 64).
    offset: usize,
    /// Bytes [`simd::pack_pointwise`] or [`simd::pack_direct`] writes.
    bytes: usize,
    /// The weight value's index, and the bias's.
    weight: usize,
    bias: Option<usize>,
    /// The staging scratch a direct convolution needs at the output's widest extent.
    scratch: usize,
    /// `M`, `C/group`, the kernel `[kh, kw]` and the group count.
    outputs: usize,
    group_channels: usize,
    kernel: [usize; 2],
    groups: usize,
}

impl Packed {
    fn taps(&self) -> usize {
        self.group_channels * self.kernel[0] * self.kernel[1]
    }
}

/// The largest extent a vector kernel takes (its index arithmetic is in `isize`).
const VECTOR_EXTENT_CAP: u64 = 1 << 24;

/// Each node's kernel, the packed bytes one seat holds for them, and the staging scratch the
/// largest direct convolution needs (one seat runs one node at a time, so they share it).
fn node_kernels(
    program: &GraphProgram,
    plan: &ArenaPlan,
    ranges: &[(usize, usize)],
) -> Result<(Vec<NodeKernel>, u64, u64), CpuGraphError> {
    let mut kernels = Vec::with_capacity(program.nodes.len());
    let mut total = 0_usize;
    let mut scratch = 0_usize;
    for node in &program.nodes {
        let kernel = match conv_kernel(program, plan, ranges, node) {
            Some(kernel) => {
                let (NodeKernel::Pointwise(mut packed) | NodeKernel::Direct(mut packed)) = kernel
                else {
                    kernels.push(NodeKernel::General);
                    continue;
                };
                packed.offset = total;
                scratch = scratch.max(packed.scratch);
                total = packed
                    .bytes
                    .checked_next_multiple_of(64)
                    .and_then(|bytes| total.checked_add(bytes))
                    .ok_or(CpuGraphError::Unsupported("budget"))?;
                match kernel {
                    NodeKernel::Pointwise(_) => NodeKernel::Pointwise(packed),
                    _ => NodeKernel::Direct(packed),
                }
            }
            None => NodeKernel::General,
        };
        kernels.push(kernel);
    }
    let scratch = scratch
        .checked_next_multiple_of(64)
        .ok_or(CpuGraphError::Unsupported("budget"))?;
    Ok((kernels, total as u64, scratch as u64))
}

/// A convolution's vector kernel, its packed bytes counted and its offset still zero; `None` for
/// the general kernel.
fn conv_kernel(
    program: &GraphProgram,
    plan: &ArenaPlan,
    ranges: &[(usize, usize)],
    node: &GraphNode,
) -> Option<NodeKernel> {
    let GraphOp::Conv {
        group,
        kernel,
        pads,
        strides,
        dilations,
    } = &node.op
    else {
        return None;
    };
    if node.dtype != 66 || *dilations != [1, 1] {
        return None;
    }
    let weight_of = |value: &u32| match plan.locations.get(*value as usize) {
        Some(ValueLocation::Weight(k)) => Some(*k),
        _ => None,
    };
    let weight = weight_of(node.operands.get(1)?)?;
    let bias = match node.operands.get(2) {
        Some(value) => Some(weight_of(value)?),
        None => None,
    };
    let small = |v: u64| {
        (v <= VECTOR_EXTENT_CAP)
            .then(|| usize::try_from(v).ok())
            .flatten()
    };
    let wd = program.max_dims(*node.operands.get(1)?)?;
    let &[m, cg, kh, kw] = wd.as_slice() else {
        return None;
    };
    let [m, cg, kh, kw] = [small(m)?, small(cg)?, small(kh)?, small(kw)?];
    let groups = small(*group)?;
    if [kh as u64, kw as u64] != *kernel
        || groups == 0
        || m == 0
        || cg == 0
        || m % groups != 0
        || pads
            .iter()
            .chain(strides.iter())
            .any(|v| small(*v).is_none())
        || strides.contains(&0)
    {
        return None;
    }
    // The weight is `[M][C/group][kh][kw]` f32 and the bias `[M]`, as the shapes say.
    let taps = cg.checked_mul(kh)?.checked_mul(kw)?;
    if ranges.get(weight)?.1 != m.checked_mul(taps)?.checked_mul(4)?
        || bias.is_some_and(|b| ranges.get(b).map(|r| r.1) != m.checked_mul(4))
    {
        return None;
    }
    let packed = Packed {
        offset: 0,
        bytes: 0,
        scratch: 0,
        weight,
        bias,
        outputs: m,
        group_channels: cg,
        kernel: [kh, kw],
        groups,
    };
    if groups == 1 && *kernel == [1, 1] && *strides == [1, 1] && *pads == [0; 4] {
        Some(NodeKernel::Pointwise(Packed {
            bytes: simd::pointwise_packed_bytes(m, cg, bias.is_some())?,
            ..packed
        }))
    } else if matches!(strides[1], 1 | 2) {
        let out_width = program
            .max_dims(node.result)?
            .get(3)
            .copied()
            .and_then(small)?;
        let strides = [small(strides[0])?, small(strides[1])?];
        Some(NodeKernel::Direct(Packed {
            bytes: simd::direct_packed_bytes(m, groups, taps, bias.is_some())?,
            scratch: simd::direct_scratch_bytes(cg, [kh, kw], strides, out_width)?,
            ..packed
        }))
    } else {
        None
    }
}

/// Packs every vector convolution's weights into `region` (one seat's packed region).
fn pack_weights(
    node_kernels: &[NodeKernel],
    weights: &[u8],
    ranges: &[(usize, usize)],
    region: &mut [u8],
) -> Result<(), CpuGraphError> {
    let short = CpuGraphError::Invalid("packed weights");
    for kernel in node_kernels {
        let (NodeKernel::Pointwise(p) | NodeKernel::Direct(p)) = kernel else {
            continue;
        };
        let w = weight_slice(weights, ranges, p.weight).ok_or(short)?;
        let bias = match p.bias {
            Some(b) => Some(weight_slice(weights, ranges, b).ok_or(short)?),
            None => None,
        };
        let target = region.get_mut(p.offset..p.offset + p.bytes).ok_or(short)?;
        match kernel {
            NodeKernel::Pointwise(_) => {
                simd::pack_pointwise(w, bias, p.outputs, p.group_channels, target)
            }
            _ => simd::pack_direct(w, bias, p.outputs, p.groups, p.taps(), target),
        }
        .map_err(|_| short)?;
    }
    Ok(())
}

fn shortfall(refusal: GraphKernelRefusal) -> CpuGraphError {
    match refusal {
        GraphKernelRefusal::Shortfall => {
            CpuGraphError::Invalid("a kernel operand is shorter than its shape")
        }
        GraphKernelRefusal::Misaligned => {
            CpuGraphError::Invalid("a cell is not cut on its kernel's tile")
        }
    }
}

fn extent(d: &Dims, axis: usize) -> Option<usize> {
    d.extent
        .get(axis)
        .and_then(|v| (*v <= VECTOR_EXTENT_CAP).then_some(*v))
        .and_then(|v| usize::try_from(v).ok())
}

/// Runs a convolution on its vector kernel when the run's shapes are the ones its weights were
/// packed for, cut into cells over the run's participants; `false` when the node takes the
/// general kernel.
#[allow(clippy::too_many_arguments)]
fn conv_fast(
    node_kernel: NodeKernel,
    x: &[u8],
    xd: Dims,
    wd: Dims,
    params: ConvParams,
    out: &mut [u8],
    od: Dims,
    packed: &[u8],
    workers: &mut Workers<'_, '_, '_>,
    isa: Isa,
) -> Result<bool, CpuGraphError> {
    let (NodeKernel::Pointwise(p) | NodeKernel::Direct(p)) = node_kernel else {
        return Ok(false);
    };
    if xd.rank != 4 || wd.rank != 4 || od.rank != 4 {
        return Ok(false);
    }
    let dims = |d: &Dims| -> Option<[usize; 4]> {
        Some([extent(d, 0)?, extent(d, 1)?, extent(d, 2)?, extent(d, 3)?])
    };
    let (Some([n, c, h, w]), Some(wdims), Some([_, m, ho, wo])) = (dims(&xd), dims(&wd), dims(&od))
    else {
        return Ok(false);
    };
    if wdims != [p.outputs, p.group_channels, p.kernel[0], p.kernel[1]]
        || m != p.outputs
        || c != p.group_channels * p.groups
    {
        return Ok(false);
    }
    let block = packed
        .get(p.offset..p.offset + p.bytes)
        .ok_or(CpuGraphError::Invalid("packed weights"))?;
    // Multiply-adds: every output element reads `taps` weights.
    let work = n
        .saturating_mul(m)
        .saturating_mul(ho)
        .saturating_mul(wo)
        .saturating_mul(p.taps());
    match node_kernel {
        NodeKernel::Pointwise(_) => {
            if h * w != ho * wo {
                return Ok(false);
            }
            let plane = ho * wo;
            let has_bias = p.bias.is_some();
            let grid = simd::pointwise_grid(n, m, plane, workers.wanted(work));
            workers.cells(grid, out, &|cell, _| {
                simd::pointwise_band(
                    isa,
                    simd::PointwiseBand {
                        x,
                        out: cell,
                        packed: block,
                        batch: n,
                        channels: c,
                        outputs: m,
                        plane,
                        has_bias,
                    },
                )
            })?;
        }
        _ => {
            let to = |v: u64| usize::try_from(v).ok();
            let (Some(sh), Some(sw), Some(pt), Some(pl)) = (
                to(params.strides[0]),
                to(params.strides[1]),
                to(params.pads[0]),
                to(params.pads[1]),
            ) else {
                return Ok(false);
            };
            let shape = simd::DirectShape {
                batch: n,
                channels: c,
                height: h,
                width: w,
                outputs: m,
                groups: p.groups,
                kernel: p.kernel,
                strides: [sh, sw],
                pads: [pt, pl],
                out_height: ho,
                out_width: wo,
                has_bias: p.bias.is_some(),
            };
            let grid = simd::direct_grid(isa, &shape, workers.wanted_staged(work));
            workers.cells_staged(grid, out, &|cell, scratch| {
                simd::direct_band(
                    isa,
                    simd::DirectBand {
                        x,
                        out: cell,
                        packed: block,
                        scratch,
                        shape,
                    },
                )
            })?;
        }
    }
    Ok(true)
}

/// Runs a MaxPool on the vector kernel when its column stride is 1 or 2, cut into cells over the
/// run's participants; `false` otherwise.
#[allow(clippy::too_many_arguments)]
fn maxpool_fast(
    x: &[u8],
    xd: Dims,
    kernel: [u64; 2],
    pads: [u64; 4],
    strides: [u64; 2],
    out: &mut [u8],
    od: Dims,
    workers: &mut Workers<'_, '_, '_>,
    isa: Isa,
) -> Result<bool, CpuGraphError> {
    let small = |v: u64| {
        (v <= VECTOR_EXTENT_CAP)
            .then(|| usize::try_from(v).ok())
            .flatten()
    };
    if xd.rank != 4 || od.rank != 4 || !matches!(strides[1], 1 | 2) || strides[0] == 0 {
        return Ok(false);
    }
    let (
        Some(n),
        Some(c),
        Some(h),
        Some(w),
        Some(ho),
        Some(wo),
        Some(kh),
        Some(kw),
        Some(sh),
        Some(pt),
        Some(pl),
    ) = (
        extent(&xd, 0),
        extent(&xd, 1),
        extent(&xd, 2),
        extent(&xd, 3),
        extent(&od, 2),
        extent(&od, 3),
        small(kernel[0]),
        small(kernel[1]),
        small(strides[0]),
        small(pads[0]),
        small(pads[1]),
    )
    else {
        return Ok(false);
    };
    let sw = if strides[1] == 2 { 2 } else { 1 };
    let shape = simd::PoolShape {
        planes: n * c,
        height: h,
        width: w,
        out_height: ho,
        out_width: wo,
        kernel: [kh, kw],
        strides: [sh, sw],
        pads: [pt, pl],
    };
    let work = (n * c)
        .saturating_mul(ho)
        .saturating_mul(wo)
        .saturating_mul(kh.saturating_mul(kw));
    let grid = simd::maxpool_grid(isa, &shape, workers.wanted(work));
    workers.cells(grid, out, &|cell, _| {
        simd::maxpool_band(
            isa,
            simd::MaxPoolBand {
                x,
                out: cell,
                shape,
            },
        )
    })?;
    Ok(true)
}

/// One graph's seat workspace as this backend answers it: the shared plan's arena, the packed
/// weights beside it and the direct convolutions' staging scratch, one slot per participant the
/// seat can be granted (CG2). `arena_bytes_per_seat = plan_arena + scratch` (the packed weights are one region a span,
/// charged beside the span, not part of a seat), with
/// `scratch = MAX_PARTICIPANTS · scratch_per_participant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeatBytes {
    pub plan_arena: u64,
    pub packed: u64,
    pub scratch: u64,
    pub scratch_per_participant: u64,
}

/// What `begin_graph_load` answers for a head, without loading it: the controls that compare the
/// shared plan's arena with a golden figure read the plan's part here.
///
/// # Errors
/// The parse, admission or plan refusal `begin_graph_load` would answer.
pub fn seat_bytes_of_head(
    head_bytes: &[u8],
    max_requests: u32,
) -> Result<SeatBytes, CpuGraphError> {
    let mut decoded = None;
    for version in [1, 2] {
        let (descriptor, _) = profile_of(version)?;
        if let Ok((head, _)) =
            decode_onnx_graph_head(head_bytes, &descriptor, &OnnxGraphParseLimits::FIXED)
        {
            decoded = Some((version, head));
            break;
        }
    }
    let (version, head) = decoded.ok_or(CpuGraphError::Invalid("parse"))?;
    let program = admit(version, &head, &CPU_GRAPH_REALIZATIONS, max_requests)
        .map_err(CpuGraphError::Admission)?;
    let arena_plan = plan(&program, |_| 0).map_err(CpuGraphError::Admission)?;
    let manifest = ExecutionManifest::decode(&head.manifest)
        .map_err(|_| CpuGraphError::Invalid("manifest"))?;
    let ranges = weight_ranges(&head, &manifest)?;
    let (_, packed, scratch_per_participant) = node_kernels(&program, &arena_plan, &ranges)?;
    Ok(SeatBytes {
        plan_arena: arena_plan.arena_bytes_per_seat,
        packed,
        scratch: scratch_per_participant
            .checked_mul(MAX_PARTICIPANTS as u64)
            .ok_or(CpuGraphError::Unsupported("budget"))?,
        scratch_per_participant,
    })
}

/// Diagnostic only (`graph-node-profile`): one standard-error line per node with its wall time.
#[cfg(feature = "graph-node-profile")]
fn profile_node(
    index: usize,
    node: &GraphNode,
    kernel: NodeKernel,
    isa: Isa,
    started: std::time::Instant,
    result_bytes: usize,
) {
    let op = match &node.op {
        GraphOp::Conv {
            group,
            kernel,
            strides,
            ..
        } => format!(
            "Conv{}x{}{}{}",
            kernel[0],
            kernel[1],
            if *group > 1 { "dw" } else { "" },
            if strides[0] > 1 {
                format!("s{}", strides[0])
            } else {
                String::new()
            }
        ),
        other => format!("{other:?}")
            .split([' ', '{'])
            .next()
            .unwrap_or("?")
            .to_owned(),
    };
    let road = match kernel {
        NodeKernel::General => "general",
        NodeKernel::Pointwise(_) => "pointwise",
        NodeKernel::Direct(_) => "direct",
    };
    eprintln!(
        "graph-node-profile node={index} us={:.1} op={op} kernel={road} level={} bytes={result_bytes}",
        started.elapsed().as_secs_f64() * 1e6,
        isa.level().name()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A graph refusal keeps its status and records by the shared rules** (ADR-0069 step 1): the device's memory
    /// (every `BUSY` but a run in the way, and a load the budget can never hold) records `memory`; the caller's timing (a
    /// run holds the slot, shared weights) and the caller's errors (another context, a handle released twice, a draining
    /// backend) have no record of their own and set it to `NONE`; everything else records `other`. Every row is checked
    /// against an earlier record of another code and sentence: its code and its whole sentence, or `NONE`.
    ///
    /// **Mutation.** Record a run in the way, read a budget or `can never hold` as `other`, or record nothing for a
    /// malformed call: a row below fails.
    #[test]
    fn a_graph_refusal_keeps_its_status_and_records_by_the_shared_rules() {
        use tenta_device::plugin::refusal::DeviceRefusalRecord;
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        /// A refusal, its status, and the record it writes (its code and whole sentence), `None` for none.
        type Row = (CpuGraphError, Status, Option<(u32, &'static str)>);
        let rows: [Row; 15] = [
            (
                CpuGraphError::Busy("the graph budget is held by other loads"),
                Status::BUSY,
                Some((
                    Reason::MEMORY,
                    "the graph load has no room: the graph budget is held by other loads",
                )),
            ),
            (
                CpuGraphError::Busy("the unified CPU budget is held"),
                Status::BUSY,
                Some((
                    Reason::MEMORY,
                    "the graph load has no room: the unified CPU budget is held",
                )),
            ),
            (
                CpuGraphError::Busy("physical CPU backing is held"),
                Status::BUSY,
                Some((
                    Reason::MEMORY,
                    "the graph load has no room: physical CPU backing is held",
                )),
            ),
            (
                CpuGraphError::Busy("the weights region could not be allocated"),
                Status::BUSY,
                Some((
                    Reason::MEMORY,
                    "the graph load has no room: the weights region could not be allocated",
                )),
            ),
            (
                CpuGraphError::Busy("arena"),
                Status::BUSY,
                Some((Reason::MEMORY, "the graph load has no room: arena")),
            ),
            (
                CpuGraphError::Busy("a run holds a slot"),
                Status::BUSY,
                None,
            ),
            (
                CpuGraphError::Busy("the slot is running"),
                Status::BUSY,
                None,
            ),
            (
                CpuGraphError::Busy("weights are shared"),
                Status::BUSY,
                None,
            ),
            (
                CpuGraphError::Unsupported("budget"),
                Status::UNSUPPORTED,
                Some((Reason::MEMORY, "the graph load is not run here: budget")),
            ),
            (
                CpuGraphError::Unsupported("ArenaCap: the graph budget can never hold this load"),
                Status::UNSUPPORTED,
                Some((
                    Reason::MEMORY,
                    "the graph load is not run here: ArenaCap: the graph budget can never hold this load",
                )),
            ),
            (
                CpuGraphError::Unsupported("profile"),
                Status::UNSUPPORTED,
                Some((Reason::OTHER, "the graph load is not run here: profile")),
            ),
            (
                CpuGraphError::Invalid("answer"),
                Status::INVALID,
                Some((Reason::OTHER, "the graph call is malformed: answer")),
            ),
            (CpuGraphError::Denied, Status::DENIED, None),
            (
                CpuGraphError::AlreadyReleased,
                Status::ALREADY_RELEASED,
                None,
            ),
            (CpuGraphError::Draining, Status::DRAINING, None),
        ];
        for (refusal, status, answer) in rows {
            assert_eq!(refusal.status(), status, "{refusal:?}");
            // an earlier record of another code and sentence, so every row proves its own write or its NONE
            let mut record = DeviceRefusalRecord::new();
            record.note_text(Reason::UNSUPPORTED_WIDTH, &"an earlier refusal");
            record.note(&refusal);
            match answer {
                Some((code, text)) => {
                    assert_eq!(record.last().code, code, "{refusal:?}");
                    assert_eq!(
                        record.last().text().unwrap_or_default(),
                        text,
                        "{refusal:?}"
                    );
                }
                // a caller's error has no record of its own and sets the record to NONE
                None => assert_eq!(record.last(), Reason::none(), "{refusal:?} sets NONE"),
            }
        }
    }

    /// The card's invariant (contract 6.5): `UNSUPPORTED` only at load. Every refusal a run can
    /// produce — the claim, the second line, the kernels' dims — maps to `INVALID`, `BUSY`,
    /// `DENIED` or `DRAINING`, never `UNSUPPORTED`.
    #[test]
    fn run_graph_never_answers_unsupported() {
        let run_refusals = [
            CpuGraphError::Invalid("request"),
            CpuGraphError::Busy("the slot is running"),
            CpuGraphError::Denied,
            CpuGraphError::Draining,
        ];
        for refusal in run_refusals {
            assert_ne!(refusal.status(), Status::UNSUPPORTED, "{refusal:?}");
        }
        // And the load's "cannot run this graph" refusals are the only `UNSUPPORTED` ones.
        assert_eq!(
            CpuGraphError::Admission(GraphRefusal::WorkCap {
                node: None,
                per_call: true
            })
            .status(),
            Status::UNSUPPORTED
        );
        assert_eq!(
            CpuGraphError::Admission(GraphRefusal::ResultShape { node: 0 }).status(),
            Status::INVALID
        );
    }

    #[test]
    fn the_page_charge_rounds_up_and_refuses_an_overflow() {
        assert_eq!(page_charged(213_952, 4096), Some(217_088));
        assert_eq!(page_charged(13_107_200, 4096), Some(13_107_200));
        assert_eq!(page_charged(u64::MAX, 4096), None);
    }
}
