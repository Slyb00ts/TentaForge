// =============================================================================
// File: graph.rs
// Description: The NVIDIA backend's tensor-graph loads (TF-P02-080 NV-2, ADR-0045): group 13 for an onnx-graph v1
//              head and group 21's begin_graph_load and run_graph on a CUDA card: the shared admission and (unfused)
//              program, the weights span, one device buffer a seat, the graph kernels of
//              `emitter::kernels::graph_program` launched in program order on the card's default stream.
// Example: let answer = graph::begin(&device, &context, &hash, bytes, &load, &inputs, &outputs)?;
// =============================================================================

//! **What runs is the shared program** ([`tenta_schedule::graph`]): a head is admitted with
//! the backend's row of [`backend_realizations`], the unfused [`fuse`] gives the dispatches in order and the arena plan of exactly those
//! dispatches, and every value's place (an input, a weight of the span, a slot of the seat's arena or an output
//! port) is read from that plan. The kernels are the NV-1 ones, bit for bit the CPU backend's (Sigmoid within the
//! `ulp4-or-flush` class).
//!
//! **The list a load runs and its arena are the shared planner's** (the ADR-0045 amendments of 2026-11-30: a Pad is its Conv's padding,
//! grouped steps, placed copies), decided once at the load (`plan_graph_list`): `fold_pads` says which Pads are the padding of the Conv
//! behind them (`conv_takes_a_pad` is this backend's word); `group_steps` says which elementwise dispatches run as one chain and which follow a Conv in
//! its epilogue, this backend saying only what its kernels run (`group_chain`, `conv_takes_a_tail`); `place_copies` says which copies go (a
//! Slice that is one run of its source's bytes, an operand of a Concat that lands as one run of the result's, as `slice_run` and
//! `concat_part_run` name them). The seat is sized from that plan. At a binding `prepare` writes every dispatch of the stated list and
//! `grouped_launches` writes each group's one launch from its members' own.
//!
//! **A seat is one device buffer**: its arena, then the request inputs at the staging layout's offsets, then the
//! output ports. A request writes its inputs into the buffer, launches every dispatch on the default stream (so
//! they run in order with no barrier), waits once and reads each output port back into the caller's buffer.
//!
//! **A run holds its seat, not the lock** (as the AMD backend's does): `run_graph` takes the load's run state out
//! of the record under the lock and gives it back afterwards, so a release while a run is in flight answers `BUSY`,
//! as does a second run of the same load. A request whose completion is not proven fences the load.
//!
//! **`UNSUPPORTED` only at load**: admission's refusals and a graph this backend's kernels do not take (a value of
//! more than four axes). A run answers `INVALID`, `BUSY`, `DEVICE_LOST` or `PANIC`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::driver::ffi::CapturedGraph;
use crate::driver::{Arg, Card, DeviceBuffer, DriverError, Function, Stream};
use crate::emitter::kernels::graph_conv_mma as conv_mma;
use crate::emitter::kernels::graph_program as kernels;
use crate::kernel::Target;
use crate::plugin::executor::ModelDevice;
use std::collections::BTreeSet;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::graph::{
    GRAPH_MAX_REQUESTS, GRAPH_MAX_SEATS, graph_signature_hash, graph_snapshot_hash,
};
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::refusal::{BackendRefusal, RefusalClass};
use tenta_device::plugin::repr::{
    ContentHashRepr, GraphLoadAnswerRepr, GraphLoadRepr, GraphOutputRepr, GraphPortRepr,
    GraphTensorRepr, ModelArtifactLoadCapabilityRepr, ModelHandle, ModelLoadContextRepr,
    ModelLoadHandle, ProfileRefRepr, SeatContextRepr, SecurityEnvelope, WorkspaceHandle,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{
    ExecutionManifest, LeafLedger, LeafRefusal, OnnxGraphHead, OnnxGraphParseLimits,
    OnnxGraphPortRow, ProfileDescriptor, decode_onnx_graph_head, onnx_graph_body_hash,
    onnx_graph_dtype_width, onnx_graph_identity,
};
use tenta_schedule::byte_input::{
    BYTE_PORT_DTYPE, BYTE_VALUES, BytePort, byte_table, fold_byte_ports,
};
use tenta_schedule::graph::{
    ArenaPlan, ChannelNorm, ChannelNormFolding, ComposedCopy, CopyComposition, CopyPlacement,
    Epilogue, FusedProgram, FusedStep, GraphOp, GraphProgram, GraphRefusal, GroupMember, GroupRole,
    GroupSource, GroupStep, NVIDIA_GRAPH_BACKEND_ID, NodeStep, PadFold, PadFolding, PlacedCopy,
    PlacedStep, StagingLayout, ValueLocation, admit, backend_realizations, compose_copies,
    concat_part_run, fold_channel_norms, fold_pads, fuse_views, group_steps, place_copies,
    plan_stated_steps, produced_from_conv, resize_linear_axis, slice_run,
};

/// The tag every graph handle's raw value carries, so it never meets a handle of `models()`.
const HANDLE_TAG: u64 = 1 << 62;

/// **The cap of a card's graph account: none** (the ADR-0047 amendment of 2026-12-01 retired decision S6-3's cap, 2 GiB here). The
/// account counts every live graph load's device bytes, granule-charged, on the card's one ledger; the host's graph account holds them to
/// the card's room under `--vram` before a begin, and a load past the card's whole memory is refused for good.
const NVIDIA_GRAPH_ACCOUNT_UNCAPPED: u64 = u64::MAX;

/// The unit a seat's answered arena is rounded to (the card's allocation granule).
const GRANULE: u64 = 2 << 20;

/// The operands the matrix unit multiplies where the plan names none (the `NATIVE` choice of the activation roles): none, the
/// exact kernels; the half format is asked for by name, so that what a model's pins record is what it runs.
pub(crate) const DEFAULT_CONV_OPERANDS: Option<conv_mma::ConvMmaOperands> = None;

/// **The operands a load's matrix unit multiplies**, as its precision plan resolved them (`precision::resolve_graph`): a one-group Conv's
/// and a MatMul's, each `None` for the exact `f32` kernels. The pair road keeps the MatMuls exact; one term and the pairs on both
/// (ADR-0050 amendments of 2026-12-01 and 2026-12-04) put them on the matrix unit too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GraphOperands {
    /// A one-group Conv's.
    pub(crate) conv: Option<conv_mma::ConvMmaOperands>,
    /// A MatMul's.
    pub(crate) matmul: Option<conv_mma::ConvMmaOperands>,
}

/// Whether `raw` is the raw value of a graph handle.
#[must_use]
pub(crate) const fn is_graph_handle(raw: u64) -> bool {
    raw & HANDLE_TAG != 0
}

/// Why a graph call is refused, and the status it crosses as.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum NvidiaGraphError {
    /// A malformed call or artifact.
    Invalid(&'static str),
    /// Something this backend does not run: only ever at load.
    Unsupported(&'static str),
    /// Ordinary and retryable: a busy load, a full graph class, an allocation the card could not make.
    Busy(&'static str),
    /// A handle of another context or incarnation.
    Denied,
    /// A handle released twice.
    AlreadyReleased,
    /// The head's admission or plan refusal.
    Admission(GraphRefusal),
    /// A weights write the leaf ledger refused.
    Leaf(LeafRefusal),
    /// A refusal of the backend's own state (draining, a stale generation), with the class it crosses as (its record
    /// was left where it crossed).
    Backend(RefusalClass),
    /// The card did not complete a request, or the load is fenced.
    Device(String),
}

impl NvidiaGraphError {
    /// The status this refusal crosses as: its class's ([`BackendRefusal::class`]).
    #[must_use]
    pub(crate) fn status(&self) -> Status {
        self.class().status()
    }

    /// The status this refusal crosses the boundary as, leaving the reason on the device the word resolved
    /// (`get_refusal_reason`).
    pub(crate) fn cross(&self) -> Status {
        crate::plugin::reason::note(self);
        self.status()
    }

    pub(crate) fn backend(refusal: &crate::plugin::error::NvidiaRefusal) -> Self {
        refusal.cross();
        Self::Backend(refusal.class())
    }

    fn device(error: &DriverError) -> Self {
        Self::Device(format!("{error:?}"))
    }
}

impl From<kernels::GraphKernelError> for NvidiaGraphError {
    fn from(_: kernels::GraphKernelError) -> Self {
        Self::Unsupported("a dispatch past the graph kernels' limits")
    }
}

type Symbols = BTreeMap<u32, (u64, u64)>;

// ---- the profile and its capability row -------------------------------------------------------

fn hash_repr(hash: &ContentHash) -> Result<ContentHashRepr, NvidiaGraphError> {
    ContentHashRepr::of(hash).map_err(|_| NvidiaGraphError::Invalid("content hash"))
}

/// The profile of `version` this backend loads graphs under: `onnx-graph` with the S2 grammar and the schema table of
/// version 1, or of version 2 (Concat, Mul and Slice added; ADR-0045 amendment of 2026-11-01).
fn profile_of(version: u32) -> Result<(ProfileDescriptor, ProfileRefRepr), NvidiaGraphError> {
    let digest = tenta_device::plugin::conformance::onnx_graph_schema_table_digest(version)
        .ok_or(NvidiaGraphError::Unsupported("profile version"))?;
    let descriptor = ProfileDescriptor {
        name: "onnx-graph".into(),
        version,
        body_hash: onnx_graph_body_hash().map_err(|_| NvidiaGraphError::Invalid("body hash"))?,
        schema_ref: ContentHash::new(
            SchemaId::new("onnx-schema-table", version)
                .map_err(|_| NvidiaGraphError::Invalid("schema"))?,
            digest,
        ),
    };
    let repr = ProfileRefRepr::new(
        &descriptor.name,
        descriptor.version,
        hash_repr(&descriptor.body_hash)?,
        hash_repr(&descriptor.schema_ref)?,
    )
    .map_err(|_| NvidiaGraphError::Invalid("profile"))?;
    Ok((descriptor, repr))
}

/// The profile version (1 or 2) `requested` names, if it names one this backend loads.
fn graph_profile_version(requested: &ProfileRefRepr) -> Option<u32> {
    [1, 2, 3, 4, 5, 6, 7, 8]
        .into_iter()
        .find(|version| profile_of(*version).is_ok_and(|(_, own)| own == *requested))
}

/// Whether `requested` names an `onnx-graph` profile this backend loads (version 1 or 2).
#[must_use]
pub(crate) fn is_graph_profile(requested: &ProfileRefRepr) -> bool {
    graph_profile_version(requested).is_some()
}

/// **The `onnx-graph` capability row of the requested profile** (version 1 or 2): fixed code 0 (`f32`) only, no registry
/// code, schedule class 1.
///
/// # Errors
/// A profile this backend does not load.
pub(crate) fn capability(
    requested: &ProfileRefRepr,
) -> Result<ModelArtifactLoadCapabilityRepr, NvidiaGraphError> {
    let version =
        graph_profile_version(requested).ok_or(NvidiaGraphError::Unsupported("profile"))?;
    let (_, own) = profile_of(version)?;
    Ok(ModelArtifactLoadCapabilityRepr {
        struct_size: std::mem::size_of::<ModelArtifactLoadCapabilityRepr>(),
        profile: own,
        manifest_version: ModelArtifactLoadCapabilityRepr::MANIFEST_VERSION,
        supported_encodings: 1,
        supported_schedule_classes: 1,
        max_chunk_bytes: ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES,
        supported_registry_encodings: [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS],

        max_in_flight: 1,
        max_in_flight_per_seat: 1,
    })
}

// ---- the plan ---------------------------------------------------------------------------------

/// Where a value lives on the card, as an offset in one of the load's buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Weights(u64),
    /// An offset in the seat's buffer (arena, input or output part).
    Seat(u64),
}

/// **A Pad the shared planner folded into the Conv behind it** (`fold_pads`): the padding the Conv runs with, `[top, left, bottom, right]`,
/// and whether it repeats the border (the Conv then runs [`Which::ConvEdge`]) or is `+0.0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FoldedPad {
    pads: [u64; 4],
    edge: bool,
}

/// **The dimensions a Conv reads its input by**: where a Pad of one row of `[N, C, W]` is folded into it, the Pad's input read as that row,
/// `[N, C, 1, W]` (the Conv read the Pad's result through such a view); any other input as it is.
fn conv_input_dims(dims: Vec<u64>, folded: Option<&FoldedPad>) -> Vec<u64> {
    match (dims.as_slice(), folded) {
        (&[n, c, w], Some(_)) => vec![n, c, 1, w],
        _ => dims,
    }
}

/// **Everything a load computes once, at `begin_graph_load`.**
#[derive(Debug)]
struct Plan {
    fused: FusedProgram,
    layout: StagingLayout,
    /// Per weight value, its byte offset in the span.
    weight_offsets: Vec<u64>,
    /// Where the inputs, then the outputs, start in a seat's buffer.
    input_at: u64,
    output_at: u64,
    seat_bytes: u64,
    /// The folded ports of bytes (ADR-0045 amendment of 2026-11-30, the byte input), in port order.
    bytes: Vec<ByteLookup>,
    /// The groups the shared planner took (`group_steps`), by their first dispatch.
    groups: Vec<PlanGroup>,
    /// The dispatches of the stated list that are no launch: the copies the shared planner placed (`place_copies`).
    elided: std::collections::BTreeSet<usize>,
    /// The results no dispatch stores: every result of a group but its last member's.
    unstored: std::collections::BTreeSet<u32>,
    /// The Pads the shared planner folded (`fold_pads`): each Conv node that reads its Pad's input, with the padding it runs with.
    pads: BTreeMap<usize, FoldedPad>,
    /// The layer norms the shared planner read over the channels (`fold_channel_norms`), by their node: each runs at its second
    /// Transpose's place, reads the first Transpose's input `[N, C, W]`, the scale and the bias, and writes the second Transpose's result
    /// ([`Which::LayerNormColumns`]).
    norms: BTreeSet<usize>,
    /// The copies the shared planner composed onto the source of the copies before them (`compose_copies`), by their dispatch of the stated
    /// list ([`stated_steps`]): each runs [`Which::Gather`] over its result from its source through the planner's tables. The copies that went
    /// are in [`Plan::elided`].
    composed: BTreeMap<usize, ComposedCopy>,
    /// The part of a seat's buffer a split Conv writes its parts to (`kernels::pointwise_split`, `conv_mma::conv_mma_split_rule`),
    /// `(offset, bytes)`: the largest any Conv of the load can split into at its largest dimensions, after the ports; `(0, 0)` where none
    /// splits ([`with_split_region`]).
    split_region: (u64, u64),
    /// The values the arena stores as binary16 (the ADR-0050 amendment of 2026-12-02, the storage word `1`; [`half_values`]): every float
    /// value between two steps but one a kernel reads as a weight, a view or a placed window holding its owner's width. Empty under
    /// storage `0`, where every value keeps its dtype's width.
    half: BTreeSet<u32>,
}

impl Plan {
    /// The width `value` is stored in under this plan: binary16 for a value of [`Plan::half`], else `f32` (a port, a weight, an integer
    /// value and every value of a load stored as `f32`).
    fn stored(&self, value: u32) -> kernels::Stored {
        if self.half.contains(&value) {
            kernels::Stored::F16
        } else {
            kernels::Stored::F32
        }
    }
}

/// **A load's plan with the part of the seat a split Conv writes its parts to**, on `target`: every pointwise Conv of the list at its
/// largest dimensions bounds its parts ([`kernels::pointwise_split_elements`] an image, times its largest image count), and so does every
/// one-group Conv the matrix unit's rows could split ([`conv_mma::conv_mma_split_elements`]); the largest of them is placed after the ports.
/// The matrix unit's share is reserved whatever the plan's operands: the plan arrives after the begin, where the seats are charged. One part
/// of the seat serves every split, since a seat's launches run one after another.
fn with_split_region(
    mut plan: Plan,
    program: &GraphProgram,
    target: Target,
) -> Result<Plan, NvidiaGraphError> {
    let mut most = 0_u64;
    for step in &plan.fused.steps {
        let FusedStep::Node {
            node, reads, write, ..
        } = step
        else {
            continue;
        };
        let Some(GraphOp::Conv {
            group,
            kernel,
            pads,
            strides,
            dilations,
        }) = program.nodes.get(*node).map(|node| &node.op)
        else {
            continue;
        };
        let folded = plan.pads.get(node);
        let pads = folded.map_or(pads, |folded| &folded.pads);
        let largest = |value: Option<&u32>| value.and_then(|value| program.max_dims(*value));
        let (Some(x), Some(w), Some(out)) = (
            largest(reads.first()).map(|x| conv_input_dims(x, folded)),
            largest(reads.get(1)),
            program.max_dims(*write),
        ) else {
            continue;
        };
        let (&[images, c, _, _], &[m, _, _, _], &[_, _, ho, wo]) =
            (x.as_slice(), w.as_slice(), out.as_slice())
        else {
            continue;
        };
        // the matrix unit's split of a one-group Conv: its shares at the largest image size the rows split, whatever the plan's operands
        // (the plan is set after the begin, the region is charged at it)
        if *group == 1 {
            let elements = conv_mma::conv_mma_split_elements(
                target,
                c.saturating_mul(kernel[0]).saturating_mul(kernel[1]),
                m,
                ho.saturating_mul(wo),
            )
            .saturating_mul(images);
            most = most.max(elements.saturating_mul(4));
        }
        if kernels::conv_variant_dilated(*group, *kernel, *pads, *strides, *dilations, c, m)
            != kernels::ConvVariant::Pointwise
        {
            continue;
        }
        // the fewest positions split most (a split's tiles grow with the image), so a Conv no binding of which splits holds no region
        let fewest = program
            .min_dims(*write)
            .and_then(|out| Some(out.get(2)?.saturating_mul(*out.get(3)?)));
        if fewest.is_some_and(|pixels| kernels::pointwise_split(target, c, m, pixels).is_none()) {
            continue;
        }
        let elements = kernels::pointwise_split_elements(target, c, m, ho.saturating_mul(wo))
            .saturating_mul(images);
        most = most.max(elements.saturating_mul(4));
    }
    if most > 0 {
        let at =
            round_up(plan.seat_bytes, 256).ok_or(NvidiaGraphError::Unsupported("seat size"))?;
        plan.seat_bytes = at
            .checked_add(most)
            .and_then(|end| round_up(end, 256))
            .ok_or(NvidiaGraphError::Unsupported("seat size"))?;
        plan.split_region = (at, most);
    }
    Ok(plan)
}

/// One group of a load's plan: dispatches of the stated list ([`stated_steps`]) that run as one launch.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PlanGroup {
    /// The members and where each takes its operands from; a member's `step` is its index in the stated list.
    members: Vec<GroupMember>,
    /// The values each member reads, in its operation's order.
    values: Vec<Vec<u32>>,
    /// The value whose dimensions the chain is read on: the head's result where a Conv heads the group (its tail reads its filters and
    /// positions from them), else the stream.
    shape: u32,
    /// Whether the first member is a Conv that runs the others in its epilogue.
    head: bool,
}

/// Which of the shared planner's rules a load's plan takes: all of them outside a test, which holds each rule to the bytes of the plan
/// without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rules {
    /// The copies that are one run of bytes are placed (`place_copies`).
    placing: bool,
    /// The dispatches that run as one are grouped (`group_steps`).
    grouping: bool,
    /// A Pad before a Conv is the Conv's padding (`fold_pads`).
    folding: bool,
    /// A layer norm between two Transposes of the last two axes is one norm over the channels (`fold_channel_norms`).
    norms: bool,
    /// A copy whose result only copies read is read through by them (`compose_copies`).
    composing: bool,
}

impl Rules {
    const ALL: Self = Self {
        placing: true,
        grouping: true,
        folding: true,
        norms: true,
        composing: true,
    };
}

/// One folded port of bytes: a request's bytes are staged as they are carried, a byte an element, at `staged_at` of the seat's buffer, and one
/// dispatch writes the table's values where the nodes read the port.
#[derive(Debug)]
struct ByteLookup {
    fold: BytePort,
    staged_at: u64,
}

const fn round_up(bytes: u64, unit: u64) -> Option<u64> {
    match bytes.checked_add(unit - 1) {
        Some(value) => Some(value / unit * unit),
        None => None,
    }
}

/// **A load's plan** over `program`, a fold whose ports of bytes are `byte_ports` (none for a program with no such port): everything a dispatch
/// reads and writes is the folded program's, and each port of bytes has a part of the seat's buffer after the outputs, where a request's bytes
/// are staged.
///
///
/// The list the load runs and its arena are the shared planner's ([`plan_graph_list`]), under `rules` (every rule outside a test) and with
/// the arena's float values stored as `storage` says (the ADR-0050 amendment of 2026-12-02): the seat is sized from that plan, with the part
/// a split pointwise Conv of `target` writes its parts to ([`with_split_region`]), and every binding runs it.
fn plan_of(
    program: &GraphProgram,
    byte_ports: &[BytePort],
    weight_offsets: Vec<u64>,
    rules: Rules,
    target: Target,
    storage: impl Into<ArenaStorage>,
) -> Result<Plan, NvidiaGraphError> {
    let storage = storage.into();
    // a table's values live in the seat's copy of the inputs, which no output is read from
    if byte_ports
        .iter()
        .any(|byte| program.outputs.contains(&byte.port))
    {
        return Err(NvidiaGraphError::Unsupported(
            "an output port that is a port of bytes' table",
        ));
    }
    let mut fused = fuse_views(program).map_err(NvidiaGraphError::Admission)?;
    let layout = StagingLayout::of(program).ok_or(NvidiaGraphError::Unsupported("staging size"))?;
    // the kernels take values of at most four axes that are not units: a unit axis is dropped from a copy, a transposition, a
    // slice or an elementwise operation (the batch axis of the recognizer's rank-five attention tensors)
    for value in 0..program.dims.len() {
        let wide = program.dims.get(value).map_or(0, |d| {
            d.iter()
                .filter(|x| **x != tenta_schedule::graph::Dim::Static(1))
                .count()
        });
        if wide > 4 {
            return Err(NvidiaGraphError::Unsupported(
                "a value of more than four axes",
            ));
        }
    }
    // the staging layout packs the ports back to back: a port must start at a multiple of its element width, or a kernel's store or load of
    // that width at its start would fault
    let aligned = |offsets: &[u64], values: &mut dyn Iterator<Item = u32>| {
        offsets.iter().zip(values).all(|(offset, value)| {
            program
                .dtypes
                .get(value as usize)
                .and_then(|dtype| onnx_graph_dtype_width(*dtype))
                .is_some_and(|width| offset % width == 0)
        })
    };
    if !aligned(&layout.inputs, &mut (0..program.input_count))
        || !aligned(&layout.outputs, &mut program.outputs.iter().copied())
    {
        return Err(NvidiaGraphError::Unsupported(
            "a port that does not start at a multiple of its element width",
        ));
    }
    let ListPlan {
        groups,
        elided,
        unstored,
        pads,
        norms,
        composed,
        half,
    } = plan_graph_list(program, &mut fused, rules, storage)?;
    let size = |bytes: Option<u64>| bytes.ok_or(NvidiaGraphError::Unsupported("seat size"));
    let input_at = size(round_up(fused.arena.arena_bytes_per_seat, 256))?;
    let output_at = size(round_up(input_at.saturating_add(layout.input_bytes), 256))?;
    let mut seat_bytes = size(round_up(output_at.saturating_add(layout.output_bytes), 256))?;
    let mut bytes = Vec::with_capacity(byte_ports.len());
    for fold in byte_ports {
        let elements = program
            .max_dims(fold.port)
            .and_then(|dims| dims.iter().try_fold(1_u64, |a, d| a.checked_mul(*d)));
        let staged_at = seat_bytes;
        // a dispatch's view of a value is four bytes at least
        seat_bytes =
            size(elements.and_then(|count| round_up(staged_at.checked_add(count.max(4))?, 256)))?;
        bytes.push(ByteLookup {
            fold: fold.clone(),
            staged_at,
        });
    }
    with_split_region(
        Plan {
            fused,
            layout,
            weight_offsets,
            input_at,
            output_at,
            seat_bytes: seat_bytes.max(256),
            bytes,
            groups,
            elided,
            unstored,
            pads,
            norms,
            composed,
            split_region: (0, 0),
            half,
        },
        program,
        target,
    )
}

/// What [`plan_graph_list`] decided, as [`Plan`] keeps it.
struct ListPlan {
    groups: Vec<PlanGroup>,
    elided: std::collections::BTreeSet<usize>,
    unstored: std::collections::BTreeSet<u32>,
    pads: BTreeMap<usize, FoldedPad>,
    norms: BTreeSet<usize>,
    composed: BTreeMap<usize, ComposedCopy>,
    half: BTreeSet<u32>,
}

/// **The list a load runs: which layer norms run over the channels, which Pads are a Conv's padding, which dispatches run as one, and which
/// copies go** (the ADR-0045 amendments of 2026-11-30: a Pad is its Conv's padding, grouped steps, placed copies). First the shared
/// `fold_channel_norms`: a `Transpose -> LayerNorm -> Transpose` over `[N, C, W]` that the rule folds is one step of the norm's node at the
/// second Transpose's place, reading the source, the scale and the bias and writing the second Transpose's result
/// ([`Which::LayerNormColumns`]; [`columns_take`] is this backend's word). Then the shared `fold_pads`, over that list and its plan: a folded Pad's step leaves
/// `fused.steps` and its Conv reads the Pad's input with the padding the answer names ([`conv_takes_a_pad`] is this backend's word). Then the
/// shared `group_steps` decides which elementwise dispatches run as one chain and which follow a Conv in its epilogue;
/// this backend says only what its kernels run ([`group_chain`], and [`conv_takes_a_tail`] for the Convs whose kernel has an epilogue). Then
/// the shared `compose_copies` over the grouped list: a copy whose result only copies read goes, each reader reading its source through the
/// composed tables, and a Concat whose parts all copy one source is one copy at its last part ([`composed_take`] is this backend's word; each
/// runs [`Which::Gather`]). Then `place_copies` over that list: a Slice that is one run of its source's bytes is those bytes, and an operand of
/// a Concat that lands as one run of the result is written there by the dispatch that computes it. `fused` takes the plan of the list as it
/// runs. The answers: the groups, the dispatches of the stated list that go, the results no dispatch stores, the folded Pads by their Conv's
/// node and the composed copies by their entry of the stated list.
///
/// What a chain runs of a dispatch is judged at the largest and at the smallest extents the load admits, and a group is taken only where
/// both give the same chain: the decision is the load's, for every binding.
///
/// **How a load's arena stores its float values**: the storage word's width (the ADR-0050 amendment of 2026-12-02) and, under
/// binary16, the Conv it starts at (`from_conv`, the amendment of 2026-12-04: counted from one in the program's order, zero the whole
/// graph; the values are the planner's [`produced_from_conv`]). Values before the cut keep their dtype's width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ArenaStorage {
    pub(crate) width: kernels::Stored,
    pub(crate) from_conv: u32,
}

impl From<kernels::Stored> for ArenaStorage {
    /// A width over the whole graph.
    fn from(width: kernels::Stored) -> Self {
        Self {
            width,
            from_conv: 0,
        }
    }
}

/// **The stored width** (the ADR-0045 amendment of 2026-12-02, stored width): under `storage` [`kernels::Stored::F16`] every dispatch of each
/// list handed to the planner that writes a value of [`half_values`] still in the arena states `stored_width: Some(2)` ([`state_widths`]),
/// and no other states anything; under `f32` no dispatch states a width and the plan is the one before the word, byte for byte. A half list
/// that the planner placed nothing of is planned once more by `plan_stated_steps`, so its arena follows the widths. The answer's `half` is
/// every value the arena then holds as binary16, a view with its owner.
///
/// # Errors
/// The planner's [`GraphRefusal::StoredWidth`]: a stored width this backend stated that the planner cannot place refuses the load by name
/// (the ADR-0045 amendment of 2026-12-02, stored width), since the statement is this backend's defect and no other plan stands in for it. A
/// list the planner places nothing of, or refuses by its own checks, keeps the plan it had.
fn plan_graph_list(
    program: &GraphProgram,
    fused: &mut FusedProgram,
    rules: Rules,
    storage: ArenaStorage,
) -> Result<ListPlan, NvidiaGraphError> {
    let views = views_of(program, fused);
    let half_roots = if storage.width == kernels::Stored::F16 {
        let half = half_values(program, &fused.arena, &views);
        if storage.from_conv == 0 {
            half
        } else {
            // half storage from a Conv (the ADR-0050 amendment of 2026-12-04): the planner's values from it on
            let from = produced_from_conv(program, storage.from_conv);
            half.into_iter()
                .filter(|value| from.contains(value))
                .collect()
        }
    } else {
        BTreeSet::new()
    };
    // whether the arena was planned from a list that states the widths (a half list the planner changed nothing of is planned once more)
    let mut sized = half_roots.is_empty();
    let largest = &program.symbol_bounds;
    let smallest: Symbols = largest
        .iter()
        .map(|(symbol, (least, _))| (*symbol, (*least, *least)))
        .collect();
    let mut norms: BTreeSet<usize> = BTreeSet::new();
    if rules.norms {
        let mut stated = stated_steps(program, fused);
        state_widths(
            stated.iter_mut().map(|stated| &mut stated.step),
            &half_roots,
            &fused.arena,
        );
        let node_steps: Vec<NodeStep> = stated
            .iter()
            .map(|stated| NodeStep {
                step: PlacedStep {
                    copy: PlacedCopy::None,
                    ..stated.step.clone()
                },
                ..stated.clone()
            })
            .collect();
        // the columns kernel takes the source at the largest and at the smallest extents the load admits: the decision is the load's
        let takes = |fold: &ChannelNorm| -> bool {
            [largest, &smallest].into_iter().all(|symbols| {
                program
                    .dims_with(fold.source, symbols)
                    .is_some_and(|source| columns_take(&source))
            })
        };
        let folding = fold_channel_norms(program, &fused.arena, &views, &node_steps, takes);
        refuse_stored_width(&folding)?;
        if let Ok(ChannelNormFolding { folds, arena }) = folding
            && !folds.is_empty()
        {
            // every fold names its three steps of the fused list (each is one dispatch of its step) and the second's result, or none is
            // made
            let step_of = |at: usize| -> Option<usize> {
                let node = stated.get(at)?.node?;
                fused.steps.iter().position(
                    |step| matches!(step, FusedStep::Node { node: own, .. } if *own == node),
                )
            };
            let named: Option<Vec<(usize, usize, usize, FusedStep)>> = folds
                .iter()
                .map(|fold| {
                    let second = step_of(fold.second)?;
                    let norm = stated.get(fold.norm)?.node?;
                    let FusedStep::Node { write, .. } = fused.steps.get(second)? else {
                        return None;
                    };
                    // the norm's node at the second Transpose's place, over the source, writing the second Transpose's result
                    let step = FusedStep::Node {
                        node: norm,
                        reads: std::iter::once(fold.source)
                            .chain(std::iter::once(fold.scale))
                            .chain(fold.bias)
                            .collect(),
                        write: *write,
                        epilogue: Epilogue::None,
                        gather: None,
                    };
                    Some((step_of(fold.first)?, step_of(fold.norm)?, second, step))
                })
                .collect();
            if let Some(named) = named {
                for (_, _, second, step) in &named {
                    if let FusedStep::Node { node, .. } = step {
                        norms.insert(*node);
                    }
                    if let Some(slot) = fused.steps.get_mut(*second) {
                        *slot = step.clone();
                    }
                }
                let mut at = 0;
                fused.steps.retain(|_| {
                    at += 1;
                    !named
                        .iter()
                        .any(|(first, norm, ..)| *first == at - 1 || *norm == at - 1)
                });
                fused.arena = arena;
                sized = true;
            }
        }
    }
    let mut pads: BTreeMap<usize, FoldedPad> = BTreeMap::new();
    if rules.folding {
        let mut stated = stated_steps(program, fused);
        state_widths(
            stated.iter_mut().map(|stated| &mut stated.step),
            &half_roots,
            &fused.arena,
        );
        let pad_steps: Vec<NodeStep> = stated
            .iter()
            .map(|stated| NodeStep {
                step: PlacedStep {
                    copy: PlacedCopy::None,
                    ..stated.step.clone()
                },
                ..stated.clone()
            })
            .collect();
        let takes = |fold: &PadFold| -> bool {
            let Some(NodeStep {
                node: Some(node),
                step,
                ..
            }) = stated.get(fold.conv)
            else {
                return false;
            };
            let (Some(op), Some(padded), Some(result)) = (
                program.nodes.get(*node).map(|node| &node.op),
                step.reads.first(),
                step.write,
            ) else {
                return false;
            };
            [largest, &smallest].into_iter().all(|symbols| {
                (|| {
                    Some(conv_takes_a_pad(
                        op,
                        fold,
                        &program.dims_with(*padded, symbols)?,
                        &program.dims_with(fold.source, symbols)?,
                        &program.dims_with(result, symbols)?,
                    ))
                })()
                .unwrap_or(false)
            })
        };
        let folding = fold_pads(program, &fused.arena, &views, &pad_steps, takes);
        refuse_stored_width(&folding)?;
        if let Ok(PadFolding { folds, arena }) = folding
            && !folds.is_empty()
        {
            // every fold names its Pad's and its Conv's step of the fused list (each is one dispatch of its step), or none is made
            let step_of = |at: usize| -> Option<usize> {
                let node = stated.get(at)?.node?;
                fused.steps.iter().position(
                    |step| matches!(step, FusedStep::Node { node: own, .. } if *own == node),
                )
            };
            let named: Option<Vec<(usize, usize, usize, PadFold)>> = folds
                .iter()
                .map(|fold| {
                    Some((
                        step_of(fold.pad)?,
                        step_of(fold.conv)?,
                        stated.get(fold.conv)?.node?,
                        *fold,
                    ))
                })
                .collect();
            if let Some(named) = named {
                for (_, conv, node, fold) in &named {
                    if let Some(FusedStep::Node { reads, .. }) = fused.steps.get_mut(*conv)
                        && let Some(input) = reads.first_mut()
                    {
                        *input = fold.source;
                    }
                    pads.insert(
                        *node,
                        FoldedPad {
                            pads: fold.pads,
                            edge: fold.edge,
                        },
                    );
                }
                let mut at = 0;
                fused.steps.retain(|_| {
                    at += 1;
                    !named.iter().any(|(pad, ..)| *pad == at - 1)
                });
                fused.arena = arena;
                sized = true;
            }
        }
    }
    let mut stated = stated_steps(program, fused);
    state_widths(
        stated.iter_mut().map(|stated| &mut stated.step),
        &half_roots,
        &fused.arena,
    );
    if !rules.placing {
        for stated in &mut stated {
            stated.step.copy = PlacedCopy::None;
        }
    }
    let placed: Vec<PlacedStep> = stated.iter().map(|stated| stated.step.clone()).collect();
    let op_at = |at: usize| -> Option<&GraphOp> {
        let node = stated.get(at)?.node?;
        program.nodes.get(node).map(|node| &node.op)
    };
    let form_at = |at: usize, symbols: &Symbols| -> Option<Ew> {
        let step = placed.get(at)?;
        let operands: Vec<Vec<u64>> = step
            .reads
            .iter()
            .map(|value| program.dims_with(*value, symbols))
            .collect::<Option<_>>()?;
        chain_form(
            op_at(at)?,
            &operands,
            &program.dims_with(step.write?, symbols)?,
        )
    };
    let head_at = |at: usize, symbols: &Symbols| -> bool {
        (|| {
            let step = placed.get(at)?;
            if matches!(op_at(at)?, GraphOp::MatMul) {
                return Some(matmul_takes_a_tail(
                    &program.dims_with(*step.reads.first()?, symbols)?,
                    &program.dims_with(*step.reads.get(1)?, symbols)?,
                    &program.dims_with(step.write?, symbols)?,
                ));
            }
            let folded = pads.get(&stated.get(at)?.node?);
            Some(conv_takes_a_tail(
                op_at(at)?,
                folded.map(|folded| &folded.pads),
                &conv_input_dims(program.dims_with(*step.reads.first()?, symbols)?, folded),
                &program.dims_with(step.write?, symbols)?,
            ))
        })()
        .unwrap_or(false)
    };
    // a value stored as binary16, as `state_widths` states a write
    let half_stored = |value: u32| {
        let root = root_of(&views, value);
        half_roots.contains(&root)
            && matches!(
                fused.arena.locations.get(root as usize),
                Some(ValueLocation::Arena(_))
            )
    };
    let roles: Vec<GroupRole> = (0..placed.len())
        .map(|at| {
            // a layer norm over the channels is a member of no group
            let column_norm = stated
                .get(at)
                .and_then(|stated| stated.node)
                .is_some_and(|node| norms.contains(&node));
            if placed[at].copy != PlacedCopy::None || column_norm {
                GroupRole::Other
            } else if matches!(op_at(at), Some(GraphOp::Resize { linear: false, .. }))
                && placed[at].reads.len() == 1
                && (placed[at].stored_width.is_none() || half_stored(placed[at].reads[0]))
            {
                // a nearest Resize runs `kernels::gather_f32`: a group's chain may read its operand through its tables. A copy that
                // stores binary16 from an operand held in `f32` rounds what it moves, so it is read through only where its operand is
                // binary16 as well
                GroupRole::Gather
            } else if head_at(at, largest) && head_at(at, &smallest) {
                GroupRole::Head
            } else if form_at(at, largest).is_some() && form_at(at, &smallest).is_some() {
                GroupRole::Elementwise
            } else {
                GroupRole::Other
            }
        })
        .collect();
    let headed = |members: &[GroupMember]| {
        members
            .first()
            .is_some_and(|member| roles.get(member.step) == Some(&GroupRole::Head))
    };
    let values_of = |members: &[GroupMember]| -> Vec<Vec<u32>> {
        members
            .iter()
            .map(|member| {
                placed
                    .get(member.step)
                    .map_or_else(Vec::new, |step| step.reads.clone())
            })
            .collect()
    };
    let stream_of =
        |members: &[GroupMember]| -> Option<u32> { placed.get(members.last()?.step)?.write };
    let shape_of = |members: &[GroupMember]| -> Option<u32> {
        if headed(members) {
            placed.get(members.first()?.step)?.write
        } else {
            stream_of(members)
        }
    };
    let chain_at = |members: &[GroupMember], symbols: &Symbols| -> Option<GroupChain> {
        let forms: Vec<Option<Ew>> = members
            .iter()
            .map(|member| form_at(member.step, symbols))
            .collect();
        let matmul =
            headed(members) && matches!(op_at(members.first()?.step), Some(GraphOp::MatMul));
        let dims = program.dims_with(shape_of(members)?, symbols)?;
        let chain = group_chain(
            members,
            &forms,
            &values_of(members),
            &if matmul { matmul_as_conv(&dims)? } else { dims },
            headed(members),
        )?;
        // a MatMul's row knows its batch's columns, not its image's pixels across the batches
        let pixels_across = chain
            .tail
            .as_ref()
            .is_some_and(|tail| tail.contains(&conv_mma::TailInput::Position));
        (!(matmul && pixels_across)).then_some(chain)
    };
    let takes = |members: &[GroupMember]| -> bool {
        match (chain_at(members, largest), chain_at(members, &smallest)) {
            (Some(most), Some(least)) => {
                most.steps == least.steps
                    && most.tail == least.tail
                    && most
                        .inputs
                        .iter()
                        .map(|(input, _)| input)
                        .eq(least.inputs.iter().map(|(input, _)| input))
            }
            _ => false,
        }
    };
    let mut groups: Vec<PlanGroup> = Vec::new();
    let mut list = placed.clone();
    let mut gone = vec![false; placed.len()];
    let mut unstored = std::collections::BTreeSet::new();
    if rules.grouping {
        let group_stated: Vec<GroupStep> = placed
            .iter()
            .zip(&roles)
            .map(|(step, role)| GroupStep {
                step: step.clone(),
                result: step.write,
                role: *role,
            })
            .collect();
        let grouped = group_steps(
            program,
            &fused.arena,
            &views,
            &group_stated,
            CHAIN_MAX_STEPS + 1,
            takes,
        );
        refuse_stored_width(&grouped)?;
        if let Ok(grouping) = grouped
            && !grouping.groups.is_empty()
        {
            fused.arena = grouping.arena;
            sized = true;
            for members in grouping.groups {
                let Some((last, before)) = members.split_last() else {
                    continue;
                };
                let Some(shape) = shape_of(&members) else {
                    continue;
                };
                // the group is one dispatch at its last member's place: it reads every value its members read from memory
                let mut reads: Vec<u32> = Vec::new();
                for operand in members.iter().flat_map(|member| &member.operands) {
                    let value = match operand {
                        GroupSource::Value(value) => Some(*value),
                        // a copy read through: the group reads the copy's operand, and the copy is no dispatch
                        GroupSource::Gathered(gather) => {
                            if let Some(flag) = gone.get_mut(*gather) {
                                *flag = true;
                            }
                            unstored.extend(placed.get(*gather).and_then(|step| step.write));
                            placed
                                .get(*gather)
                                .and_then(|step| step.reads.first().copied())
                        }
                        GroupSource::Member(_) => None,
                    };
                    if let Some(value) = value
                        && !reads.contains(&value)
                    {
                        reads.push(value);
                    }
                }
                if let Some(step) = list.get_mut(last.step) {
                    step.reads = reads;
                }
                for member in before {
                    if let Some(flag) = gone.get_mut(member.step) {
                        *flag = true;
                    }
                    unstored.extend(placed.get(member.step).and_then(|step| step.write));
                }
                groups.push(PlanGroup {
                    values: values_of(&members),
                    shape,
                    head: headed(&members),
                    members,
                });
            }
        }
    }
    // the copies of the list as it runs now: the members a group took in are no dispatches
    let mut kept: Vec<usize> = (0..list.len()).filter(|at| !gone[*at]).collect();
    let mut running: Vec<PlacedStep> = kept.iter().map(|at| list[*at].clone()).collect();
    state_widths(running.iter_mut(), &half_roots, &fused.arena);
    let mut elided = std::collections::BTreeSet::new();
    let mut composed: BTreeMap<usize, ComposedCopy> = BTreeMap::new();
    if rules.composing {
        let node_steps: Vec<NodeStep> = kept
            .iter()
            .zip(&running)
            .map(|(at, step)| NodeStep {
                step: step.clone(),
                node: stated.get(*at).and_then(|stated| stated.node),
                part: stated.get(*at).and_then(|stated| stated.part),
            })
            .collect();
        let composition = compose_copies(program, &fused.arena, &views, &node_steps, |copy| {
            composed_take(program, copy)
        });
        refuse_stored_width(&composition)?;
        if let Ok(CopyComposition {
            copies,
            gone: composed_out,
            arena,
        }) = composition
            && !composed_out.is_empty()
        {
            fused.arena = arena;
            sized = true;
            for copy in copies {
                if let (Some(step), Some(at)) = (running.get_mut(copy.at), kept.get(copy.at)) {
                    step.reads = vec![copy.source];
                    step.copy = PlacedCopy::None;
                    composed.insert(*at, ComposedCopy { at: *at, ..copy });
                }
            }
            let out: BTreeSet<usize> = composed_out.into_iter().collect();
            // a value only the copies that went wrote has no place: the dispatches that read it went too
            let written = |keep: bool| -> BTreeSet<u32> {
                running
                    .iter()
                    .enumerate()
                    .filter(|(at, _)| out.contains(at) != keep)
                    .filter_map(|(_, step)| step.write)
                    .collect()
            };
            let still = written(true);
            unstored.extend(written(false).difference(&still));
            elided.extend(out.iter().filter_map(|at| kept.get(*at).copied()));
            let mut at = 0;
            kept.retain(|_| {
                at += 1;
                !out.contains(&(at - 1))
            });
            let mut at = 0;
            running.retain(|_| {
                at += 1;
                !out.contains(&(at - 1))
            });
        }
    }
    // a view of a result no dispatch stores is that result under another shape: it has no place either, and only members read it
    let views_of_unstored: Vec<u32> = views
        .iter()
        .filter(|(_, root)| unstored.contains(root))
        .map(|(view, _)| *view)
        .collect();
    unstored.extend(views_of_unstored);
    let placed = place_copies(program, &fused.arena, &views, &running);
    refuse_stored_width(&placed)?;
    if let Ok(Some(CopyPlacement {
        elided: placed_out,
        arena,
        ..
    })) = placed
    {
        fused.arena = arena;
        sized = true;
        elided.extend(
            placed_out
                .into_iter()
                .filter_map(|at| kept.get(at).copied()),
        );
    }
    if !sized {
        let planned = plan_stated_steps(program, &fused.arena, &views, &running);
        refuse_stored_width(&planned)?;
        if let Ok(Some(arena)) = planned {
            fused.arena = arena;
        }
    }
    // the values the arena holds as binary16: each of the roots, and every view of one, where the plan placed it in the arena
    let half = (0..u32::try_from(program.dims.len()).unwrap_or(u32::MAX))
        .filter(|value| {
            half_roots.contains(&root_of(&views, *value))
                && matches!(
                    fused.arena.locations.get(*value as usize),
                    Some(ValueLocation::Arena(_))
                )
        })
        .collect();
    Ok(ListPlan {
        groups,
        elided,
        unstored,
        pads,
        norms,
        composed,
        half,
    })
}

/// The value that owns `value`'s bytes through the elided views ([`views_of`]): itself where it is no view.
fn root_of(views: &BTreeMap<u32, u32>, value: u32) -> u32 {
    let mut owner = value;
    for _ in 0..=views.len() {
        match views.get(&owner) {
            Some(of) => owner = *of,
            None => break,
        }
    }
    owner
}

/// **The values a half-stored load holds as binary16** (the ADR-0050 amendment of 2026-12-02, the storage word `1`): every value that owns
/// its bytes (no view), is `f32` (dtype 66) and lies in the arena of `arena` (between two steps: no port, no weight), but one that a kernel
/// reads where it reads a weight. The Conv and ConvTranspose kernels read their filters and bias, the batch normalization and the layer
/// normalization their per-channel operands and the embedding its table as `f32` whatever the plan, so such an operand, and the value that owns
/// its bytes, keeps `f32`. A view holds its owner's width.
fn half_values(
    program: &GraphProgram,
    arena: &ArenaPlan,
    views: &BTreeMap<u32, u32>,
) -> BTreeSet<u32> {
    let mut weights = BTreeSet::new();
    for node in &program.nodes {
        let read_as_weights: &[u32] = match node.op {
            GraphOp::Conv { .. }
            | GraphOp::ConvTranspose { .. }
            | GraphOp::BatchNormalization { .. }
            | GraphOp::LayerNorm { .. } => node.operands.get(1..).unwrap_or(&[]),
            GraphOp::Embedding => node.operands.get(..1).unwrap_or(&[]),
            _ => &[],
        };
        weights.extend(read_as_weights.iter().map(|value| root_of(views, *value)));
    }
    (0..u32::try_from(program.dims.len()).unwrap_or(u32::MAX))
        .filter(|value| {
            !views.contains_key(value)
                && !weights.contains(value)
                && program.dtypes.get(*value as usize) == Some(&66)
                && matches!(
                    arena.locations.get(*value as usize),
                    Some(ValueLocation::Arena(_))
                )
        })
        .collect()
}

/// **The stored width each dispatch of a list states to the shared planner** (`PlacedStep::stored_width`): `2` on a dispatch that writes a
/// value of `half` the arena of `arena` still holds, nothing on any other (a port, an integer value, a weight, a value a kernel reads as a
/// weight). Every dispatch that writes one value states one width, in every list of one load. An empty `half` (storage `0`) states nothing.
fn state_widths<'a>(
    steps: impl IntoIterator<Item = &'a mut PlacedStep>,
    half: &BTreeSet<u32>,
    arena: &ArenaPlan,
) {
    for step in steps {
        step.stored_width = step
            .write
            .filter(|value| {
                half.contains(value)
                    && matches!(
                        arena.locations.get(*value as usize),
                        Some(ValueLocation::Arena(_))
                    )
            })
            .map(|_| 2);
    }
}

/// **A stored width the shared planner refused refuses the load by name** (the ADR-0045 amendment of 2026-12-02, stored width): the
/// statement is this backend's defect, so no plan stands in for it. Any other answer is the caller's to read.
///
/// # Errors
/// The planner's [`GraphRefusal::StoredWidth`].
fn refuse_stored_width<T>(answer: &Result<T, GraphRefusal>) -> Result<(), NvidiaGraphError> {
    match answer {
        Err(refusal @ GraphRefusal::StoredWidth { .. }) => {
            Err(NvidiaGraphError::Admission(*refusal))
        }
        _ => Ok(()),
    }
}

/// Each elided view's result and the value whose bytes it is, by `fuse_views`'s rule: a Reshape, Squeeze, Unsqueeze or Identity of one operand
/// that the fused list does not run.
fn views_of(program: &GraphProgram, fused: &FusedProgram) -> BTreeMap<u32, u32> {
    let run: std::collections::BTreeSet<usize> = fused
        .steps
        .iter()
        .filter_map(|step| match step {
            FusedStep::Node { node, .. } => Some(*node),
            FusedStep::PortCopy { .. } => None,
        })
        .collect();
    let mut views: BTreeMap<u32, u32> = BTreeMap::new();
    for (index, node) in program.nodes.iter().enumerate() {
        let view = matches!(
            node.op,
            GraphOp::Reshape
                | GraphOp::Squeeze { .. }
                | GraphOp::Unsqueeze { .. }
                | GraphOp::Identity
        );
        if view
            && !run.contains(&index)
            && let [source] = node.operands.as_slice()
        {
            let bytes = *views.get(source).unwrap_or(source);
            views.insert(node.result, bytes);
        }
    }
    views
}

/// **The dispatches [`prepare`] writes for a load, by value and in its order**, each with its node: a Concat is a dispatch an operand, each
/// reading its own operand's bytes alone and named as its node's part (`NodeStep::part`), every other node one dispatch and a port's copy one
/// (no node). A Slice that takes one run of its source's bytes and an operand of a Concat that lands as one run of the result's are named as
/// the shared planner says them (`slice_run` over the node's four lists entry by entry, `concat_part_run`); this backend keeps no rule of its
/// own.
fn stated_steps(program: &GraphProgram, fused: &FusedProgram) -> Vec<NodeStep> {
    let mut stated = Vec::with_capacity(fused.steps.len());
    for step in &fused.steps {
        match step {
            FusedStep::PortCopy { value, .. } => stated.push(NodeStep {
                step: PlacedStep {
                    reads: vec![*value],
                    write: None,
                    copy: PlacedCopy::None,
                    stored_width: None,
                },
                node: None,
                part: None,
            }),
            FusedStep::Node {
                node, reads, write, ..
            } => match program.nodes.get(*node).map(|node| &node.op) {
                Some(GraphOp::Concat { axis }) => {
                    for (part, operand) in reads.iter().enumerate() {
                        stated.push(NodeStep {
                            step: PlacedStep {
                                reads: vec![*operand],
                                write: Some(*write),
                                copy: concat_part_run(program, *write, *axis, reads, part).map_or(
                                    PlacedCopy::None,
                                    |at| PlacedCopy::Part {
                                        operand: *operand,
                                        at,
                                    },
                                ),
                                stored_width: None,
                            },
                            node: Some(*node),
                            part: Some(part),
                        });
                    }
                }
                op => {
                    let window = match (op, reads.as_slice()) {
                        (
                            Some(GraphOp::Slice {
                                starts,
                                ends,
                                axes,
                                steps,
                            }),
                            [source],
                        ) if [starts.len(), ends.len(), steps.len()] == [axes.len(); 3] => {
                            let selection: Vec<(i64, i64, i64, i64)> = axes
                                .iter()
                                .zip(starts)
                                .zip(ends)
                                .zip(steps)
                                .map(|(((axis, start), end), step)| (*axis, *start, *end, *step))
                                .collect();
                            slice_run(program, *source, *write, &selection).map(|at| {
                                PlacedCopy::Window {
                                    source: *source,
                                    at,
                                }
                            })
                        }
                        _ => None,
                    };
                    stated.push(NodeStep {
                        step: PlacedStep {
                            reads: reads.clone(),
                            write: Some(*write),
                            copy: window.unwrap_or(PlacedCopy::None),
                            stored_width: None,
                        },
                        node: Some(*node),
                        part: None,
                    });
                }
            },
        }
    }
    stated
}

fn chain_op_of(op: &GraphOp) -> kernels::ChainOp {
    match op {
        GraphOp::Mul => kernels::ChainOp::Mul,
        GraphOp::Sub => kernels::ChainOp::Sub,
        GraphOp::Div => kernels::ChainOp::Div,
        _ => kernels::ChainOp::Add,
    }
}

/// **The card's target**, by its compute capability ([`Target::of_capability`]): every table of the kernels a load builds is keyed by it, so a
/// 4090 (sm_89) builds the kernels of its own row, never the 3090's.
fn card_target(card: &Card) -> Result<Target, NvidiaGraphError> {
    Target::of_capability(card.info().compute_capability).ok_or(NvidiaGraphError::Unsupported(
        "a card of a profile the backend has no kernels for",
    ))
}

fn place(plan: &Plan, value: u32) -> Result<Place, NvidiaGraphError> {
    let located = plan
        .fused
        .arena
        .locations
        .get(value as usize)
        .copied()
        .ok_or(NvidiaGraphError::Invalid("a value has no location"))?;
    let index = |slot: Option<&u64>| {
        slot.copied()
            .ok_or(NvidiaGraphError::Invalid("a value has no location"))
    };
    Ok(match located {
        ValueLocation::Input(port) => {
            Place::Seat(plan.input_at + index(plan.layout.inputs.get(port))?)
        }
        ValueLocation::Weight(k) => Place::Weights(index(plan.weight_offsets.get(k))?),
        ValueLocation::Output(port) => {
            Place::Seat(plan.output_at + index(plan.layout.outputs.get(port))?)
        }
        ValueLocation::Arena(offset) => Place::Seat(offset),
        ValueLocation::Unused | ValueLocation::Absorbed => {
            return Err(NvidiaGraphError::Invalid("a value has no location"));
        }
    })
}

/// One operand of a launch: where it lies, the bytes its view is checked against, and the width its elements are stored in (the plan's
/// [`Plan::stored`]: a port, a weight, a table and an integer value `f32`, an arena value its stored width).
type Operand = (Place, u64, kernels::Stored);

/// One dispatch, prepared for a binding: the kernel, its words and the tables it reads.
struct Launch {
    kernel: Which,
    /// The words after the pointers, in the kernel's order.
    words: Vec<u32>,
    /// The value read, in operand order, and the value written (with the byte length each is checked against and its stored width).
    reads: Vec<Operand>,
    write: Operand,
    /// The index tables of a gather (one set) or an Add (two sets), already on the card.
    tables: Vec<DeviceBuffer>,
    total: u64,
    /// The dynamic shared memory the kernel is launched with.
    shared: u32,
    /// What a fused chain may take of this dispatch: its operation and the three words of each operand (`chain_operand_words`), when it is
    /// one the chain kernel runs bit for bit.
    ew: Option<Ew>,
    /// Threads a block of this dispatch has (zero: the graph kernels' 256).
    block: u32,
    /// The kernel of a fused chain (`Which::Chain`), built for the load's binding.
    function: Option<Arc<Function>>,
    /// Where a split Conv (`Which::ConvPointwiseSplit`, `Which::ConvMmaSplit`) writes its parts, and their bytes.
    scratch: Option<(Place, u64)>,
    /// The kernel that writes a split Conv's parts where its input is stored as binary16 (built once for the load); `None` runs the load's
    /// own `f32` one.
    parts: Option<Arc<Function>>,
}

/// An elementwise dispatch a chain can absorb: the steps it is, in order, and the three words of each of the node's operands
/// ([`kernels::chain_operand_words`]).
#[derive(Clone, Debug)]
struct Ew {
    steps: Vec<EwStep>,
    operands: Vec<[u32; 3]>,
}

impl Ew {
    /// The one step of an operation of one or two operands, read in the node's order.
    fn one(op: kernels::ChainOp, operands: Vec<[u32; 3]>) -> Self {
        let rhs = EwSrc::Operand(usize::from(operands.len() > 1));
        Self {
            steps: vec![EwStep {
                op,
                lhs: EwSrc::Operand(0),
                rhs,
            }],
            operands,
        }
    }
}

/// One step of a node's chain form: `op(lhs, rhs)` (an operation of one operand reads `lhs` alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EwStep {
    op: kernels::ChainOp,
    lhs: EwSrc,
    rhs: EwSrc,
}

/// Where a step of a node's chain form reads: the node's operand at this position, or the result of the node's own earlier step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EwSrc {
    Operand(usize),
    Own(usize),
}

#[derive(Clone, Copy, Debug)]
enum Which {
    Conv,
    /// The general kernel over a padding that repeats the border (`graph_conv_edge_f32`): a Pad by `edge` folded into a Conv that runs
    /// [`Which::Conv`] ([`conv_takes_a_pad`]). Built once a binding, as a Conv's tail is.
    ConvEdge,
    ConvDense,
    ConvDirect3,
    /// The tiled 3x3 kernel of one group at stride 1 or 2 (`graph_conv_tile3`), the direct kernel's sums.
    ConvTile3(kernels::Tile3),
    /// The implicit GEMM on the matrix unit over 16-bit operands (`graph_conv_mma`), for a one-group Conv when the load's plan asks for 16-bit
    /// operands, on the tile the target's rule names (`conv_mma::conv_mma_tile`).
    ConvMma(conv_mma::ConvMmaOperands, conv_mma::ConvMmaTile),
    /// The matrix unit's one-group Conv cut along its sum (`conv_mma::conv_mma_split_rule`): the load's split kernel (`Kernels::conv_mma_split`,
    /// of the plan's operands) writes the shares, `S` of them, each `split_k` terms of the sum long, to the launch's scratch, then the combine
    /// (the launch's function, which takes the Conv's epilogue) adds them in order with the bias. `(S, split_k)`.
    ConvMmaSplit(u32, u32),
    Mul,
    ConcatCopy,
    /// The pointwise kernel of a tile (`kernels::pointwise_tile`).
    ConvPointwise(kernels::PointwiseTile),
    /// A pointwise Conv whose sum runs in parts (`kernels::pointwise_split`): the tile's split kernel over the parts, then the combine (the
    /// launch's function, which takes the Conv's epilogue).
    ConvPointwiseSplit(kernels::PointwiseTile, u32),
    /// The tiled kernel for a one-group Conv over a one-row input with a one-row kernel (the vocoder's `[2048, 512, 1, 3]`).
    ConvRow,
    /// The depthwise Conv of a kernel `[kh, kw]`: built once a binding for its kernel (`grouped_launches`), as a Conv's tail is.
    ConvDepthwise([u32; 2]),
    Pool,
    Relu,
    Sigmoid,
    Gather,
    /// The linear Resize of profile version 8 (`graph_resize_linear_f32`): the planes of `[N, C, H, W]` through the host's taps.
    ResizeLinear,
    Add,
    HardSigmoid,
    BatchNorm,
    GlobalAvgPool,
    /// The ConvTranspose of so many filters a thread ([`kernels::convtranspose_per_thread`]).
    ConvTranspose(u32),
    Sub,
    Div,
    Sqrt,
    Square,
    ReduceMean,
    ArgMax,
    ReduceMax,
    Softmax,
    MatMul,
    /// MatMul tiled as the pointwise Conv is, a block a tile of one batch.
    MatMulTiled,
    /// The matrix unit's MatMul in the plan's MatMul operands (one term, or the pairs on both: a speech graph's words), built only
    /// under them.
    MatMulMma(conv_mma::ConvMmaOperands),
    AveragePool,
    Erf,
    Tanh,
    Sin,
    Cos,
    Exp,
    Reciprocal,
    Softplus,
    Clip,
    PRelu,
    Equal,
    Where,
    /// A Cast between f32 (66) and the bool byte (100): float to float, float to bool, bool to float, bool to bool.
    CastFF,
    CastFU,
    CastUF,
    CastUU,
    /// A port of bytes read through its table (ADR-0045 amendment of 2026-11-30, the byte input).
    ByteTable,
    /// Pad-19, `constant`: the source offset and the window mask through eight tables.
    Pad,
    /// ConstantOfShape-9, float: every element the value.
    Fill,
    /// Constant-11, the list node: a copy of a table the load uploaded.
    ConstList,
    /// Add, Mul, Sub and Div of operands the result is a periodic broadcast of (no index tables).
    AddPeriodic,
    MulPeriodic,
    SubPeriodic,
    DivPeriodic,
    /// Gather-11 on axis 0: the embedding lookup by `int64` indices.
    Embedding,
    /// ReduceSum-13 over the last axis.
    ReduceSum,
    /// LayerNormalization-17 over the last axis, a thread a row.
    LayerNorm,
    /// LayerNormalization-17, a block a row (the same arithmetic out of shared memory).
    LayerNormRows,
    /// LayerNormalization-17 over axis 1 of `[N, C, W]`, a block so many columns (`graph_layernorm_columns{cols}_f32`, the count
    /// `kernels::layernorm_columns_cols` names for the shape): a Transpose, a norm and a
    /// Transpose the shared planner folded (`fold_channel_norms`), each column the rows kernel's arithmetic.
    LayerNormColumns(u32),
    /// Softmax over the last axis, a block a row.
    SoftmaxRows,
    /// The softmax of rows short enough for a thread each (`graph_softmax_thread_f32`).
    SoftmaxThread,
    /// A Transpose that swaps the last two axes, through a shared-memory tile.
    TransposeSwap,
    /// A fused elementwise chain: the launch carries its own kernel.
    Chain,
}

/// The kernels of a load, on its card.
struct Kernels {
    mul: Function,
    concat_copy: Function,
    conv: Function,
    /// The pointwise kernels, one for each tile the target's rule names ([`kernels::pointwise_tiles`]).
    conv_pointwise: Vec<(kernels::PointwiseTile, Function)>,
    /// The split pointwise kernels, one for each tile the target's split rows name ([`kernels::pointwise_split_tiles`]).
    conv_pointwise_split: Vec<(kernels::PointwiseTile, Function)>,
    /// The sum of a split pointwise Conv's parts, with no epilogue.
    conv_split_combine: Function,
    /// The target the kernels were built for.
    target: Target,
    conv_row: Function,
    conv_dense: Function,
    conv_direct3: Function,
    /// The tiled 3x3 kernels, one for each row the target's table names ([`kernels::conv_tile3_rows`]).
    conv_tile3: Vec<(kernels::Tile3, Function)>,
    /// The matrix-unit Conv, one for each tile the target's rule names (`conv_mma::conv_mma_tiles`); none when the plan asks for `f32`.
    conv_mma: Vec<(conv_mma::ConvMmaTile, Arc<Function>)>,
    /// The matrix-unit Conv cut along its sum (`conv_mma::conv_mma_split`), of the same operands; none when the plan asks for `f32`.
    conv_mma_split: Option<Function>,
    /// The matrix-unit MatMul, in the plan's MatMul operands; none where they are exact (the pair road keeps a MatMul exact).
    matmul_mma: Option<Arc<Function>>,
    pool: Function,
    relu: Function,
    sigmoid: Function,
    gather: Function,
    resize_linear: Function,
    add: Function,
    hardsigmoid: Function,
    batchnorm: Function,
    globalavgpool: Function,
    /// The ConvTranspose kernels, one for each count of filters a thread ([`kernels::CONVTRANSPOSE_PER_THREAD`]).
    convtranspose: Vec<(u32, Function)>,
    sub: Function,
    div: Function,
    sqrt: Function,
    square: Function,
    reducemean: Function,
    argmax: Function,
    reducemax: Function,
    softmax: Function,
    matmul: Function,
    matmul_tiled: Function,
    averagepool: Function,
    erf: Function,
    tanh: Function,
    sin: Function,
    cos: Function,
    exp: Function,
    reciprocal: Function,
    softplus: Function,
    clip: Function,
    prelu: Function,
    equal: Function,
    where_: Function,
    pad: Function,
    fill: Function,
    constlist: Function,
    add_periodic: Function,
    mul_periodic: Function,
    sub_periodic: Function,
    div_periodic: Function,
    embedding: Function,
    reducesum: Function,
    layernorm: Function,
    layernorm_rows: Function,
    /// The columns kernels, one for each count of columns a block ([`kernels::LAYERNORM_COLUMNS_COLS`]).
    layernorm_columns: Vec<(u32, Function)>,
    softmax_rows: Function,
    softmax_thread: Function,
    transpose_swap: Function,
    cast_ff: Function,
    cast_fu: Function,
    cast_uf: Function,
    cast_uu: Function,
    byte_table: Function,
}

impl Kernels {
    fn build(
        card: &Arc<Card>,
        target: Target,
        GraphOperands {
            conv: operands,
            matmul: matmuls,
        }: GraphOperands,
    ) -> Result<Self, NvidiaGraphError> {
        let load = |kernel: Result<crate::emitter::PtxKernel, crate::emitter::EmitError>| {
            let kernel = kernel.map_err(|error| NvidiaGraphError::Device(format!("{error:?}")))?;
            let module = card
                .load_ptx(kernel.image.text())
                .map_err(|error| NvidiaGraphError::device(&error))?;
            module
                .function(&kernel.descriptor.name)
                .map_err(|error| NvidiaGraphError::device(&error))
        };
        Ok(Self {
            mul: load(kernels::mul_f32(target, &[]))?,
            concat_copy: load(kernels::concat_copy_f32(target, &[]))?,
            conv: load(kernels::conv_f32(target, None, &[]))?,
            conv_pointwise: kernels::pointwise_tiles(target)
                .iter()
                .map(|&tile| {
                    Ok((
                        tile,
                        load(kernels::conv_pointwise_f32(target, tile, None, &[]))?,
                    ))
                })
                .collect::<Result<_, NvidiaGraphError>>()?,
            conv_pointwise_split: kernels::pointwise_split_tiles(target)
                .iter()
                .map(|&tile| {
                    Ok((
                        tile,
                        load(kernels::conv_pointwise_split_f32(target, tile, &[]))?,
                    ))
                })
                .collect::<Result<_, NvidiaGraphError>>()?,
            conv_split_combine: load(kernels::conv_split_combine_f32(target, None, &[]))?,
            target,
            conv_row: load(kernels::conv_row_f32(target, &[]))?,
            conv_dense: load(kernels::conv_dense_f32(target, None, &[]))?,
            conv_direct3: load(kernels::conv_direct3_f32(target, None, &[]))?,
            conv_tile3: kernels::conv_tile3_rows(target)
                .into_iter()
                .map(|tile| {
                    Ok((
                        tile,
                        load(kernels::conv_tile3_f32(target, tile, None, &[]))?,
                    ))
                })
                .collect::<Result<_, NvidiaGraphError>>()?,
            conv_mma: operands
                .map(|operands| {
                    conv_mma::conv_mma_tiles(target)
                        .into_iter()
                        .map(|tile| {
                            Ok((
                                tile,
                                Arc::new(load(conv_mma::conv_mma(
                                    target,
                                    operands,
                                    tile,
                                    None,
                                    &[],
                                ))?),
                            ))
                        })
                        .collect::<Result<Vec<_>, NvidiaGraphError>>()
                })
                .transpose()?
                .unwrap_or_default(),
            conv_mma_split: operands
                .map(|operands| load(conv_mma::conv_mma_split(target, operands, &[])))
                .transpose()?,
            matmul_mma: matmuls
                .map(|operands| {
                    load(conv_mma::matmul_mma(target, operands, None, &[])).map(Arc::new)
                })
                .transpose()?,
            pool: load(kernels::maxpool_f32(target, &[]))?,
            relu: load(kernels::relu_f32(target, &[]))?,
            sigmoid: load(kernels::sigmoid_f32(target, &[]))?,
            gather: load(kernels::gather_f32(target, &[]))?,
            resize_linear: load(kernels::resize_linear_f32(target, &[]))?,
            add: load(kernels::add_f32(target, &[]))?,
            hardsigmoid: load(kernels::hardsigmoid_f32(target, &[]))?,
            batchnorm: load(kernels::batchnorm_f32(target, &[]))?,
            globalavgpool: load(kernels::globalavgpool_f32(target, &[]))?,
            convtranspose: kernels::CONVTRANSPOSE_PER_THREAD
                .iter()
                .map(|per_thread| {
                    load(kernels::convtranspose_f32(target, *per_thread, None, &[]))
                        .map(|function| (*per_thread, function))
                })
                .collect::<Result<_, _>>()?,
            sub: load(kernels::sub_f32(target, &[]))?,
            div: load(kernels::div_f32(target, &[]))?,
            sqrt: load(kernels::sqrt_f32(target, &[]))?,
            square: load(kernels::square_f32(target, &[]))?,
            reducemean: load(kernels::reducemean_f32(target, &[]))?,
            argmax: load(kernels::argmax_f32(target, &[]))?,
            reducemax: load(kernels::reducemax_f32(target, &[]))?,
            softmax: load(kernels::softmax_f32(target, &[]))?,
            matmul: load(kernels::matmul_f32(target, None, &[]))?,
            matmul_tiled: load(kernels::matmul_tiled_f32(target, None, &[]))?,
            averagepool: load(kernels::averagepool_f32(target, &[]))?,
            erf: load(kernels::erf_f32(target, &[]))?,
            tanh: load(kernels::tanh_f32(target, &[]))?,
            sin: load(kernels::sin_f32(target, &[]))?,
            cos: load(kernels::cos_f32(target, &[]))?,
            exp: load(kernels::exp_f32(target, &[]))?,
            reciprocal: load(kernels::reciprocal_f32(target, &[]))?,
            softplus: load(kernels::softplus_f32(target, &[]))?,
            clip: load(kernels::clip_f32(target, &[]))?,
            prelu: load(kernels::prelu_f32(target, &[]))?,
            equal: load(kernels::equal_f32(target, &[]))?,
            where_: load(kernels::where_f32(target, &[]))?,
            pad: load(kernels::pad_f32(target, &[]))?,
            fill: load(kernels::fill_f32(target, &[]))?,
            constlist: load(kernels::constlist_f32(target, &[]))?,
            add_periodic: load(kernels::add_periodic_f32(target, &[]))?,
            mul_periodic: load(kernels::mul_periodic_f32(target, &[]))?,
            sub_periodic: load(kernels::sub_periodic_f32(target, &[]))?,
            div_periodic: load(kernels::div_periodic_f32(target, &[]))?,
            embedding: load(kernels::embedding_f32(target, &[]))?,
            reducesum: load(kernels::reducesum_f32(target, &[]))?,
            layernorm: load(kernels::layernorm_f32(target, &[]))?,
            layernorm_rows: load(kernels::layernorm_rows_f32(target, &[]))?,
            layernorm_columns: kernels::LAYERNORM_COLUMNS_COLS
                .iter()
                .map(|cols| {
                    load(kernels::layernorm_columns_f32(target, *cols, &[]))
                        .map(|function| (*cols, function))
                })
                .collect::<Result<_, _>>()?,
            softmax_rows: load(kernels::softmax_rows_f32(target, &[]))?,
            softmax_thread: load(kernels::softmax_thread_f32(target, &[]))?,
            transpose_swap: load(kernels::transpose_swap_f32(target, &[]))?,
            cast_ff: load(kernels::cast_f32(target, 66, 66, &[]))?,
            cast_fu: load(kernels::cast_f32(target, 66, 100, &[]))?,
            cast_uf: load(kernels::cast_f32(target, 100, 66, &[]))?,
            cast_uu: load(kernels::cast_f32(target, 100, 100, &[]))?,
            byte_table: load(kernels::byte_table_f32(target, &[]))?,
        })
    }

    fn of(&self, which: Which) -> &Function {
        match which {
            Which::Mul => &self.mul,
            Which::ConcatCopy => &self.concat_copy,
            Which::Conv => &self.conv,
            // a tile the target's rule never names is refused where the launch is issued (`launch_all`)
            Which::ConvPointwise(tile) => self
                .conv_pointwise
                .iter()
                .find(|(row, _)| *row == tile)
                .map_or(&self.conv, |(_, function)| function),
            // the combine: the split kernel is looked up by its tile where the launch is issued (`launch_all`)
            Which::ConvPointwiseSplit(..) | Which::ConvMmaSplit(..) => &self.conv_split_combine,
            Which::ConvRow => &self.conv_row,
            // a depthwise Conv carries its kernel, built by its size (`grouped_launches`); one without it is refused (`launch_all`)
            Which::ConvDepthwise(..) => &self.conv,
            // the edge Conv carries its kernel, built once a binding (`grouped_launches`); one without it is refused (`launch_all`)
            Which::ConvEdge => &self.conv,
            Which::ConvDense => &self.conv_dense,
            Which::ConvDirect3 => &self.conv_direct3,
            // a row the load did not build is refused before the lookup (`launch_all`); never asked here
            Which::ConvTile3(tile) => self
                .conv_tile3
                .iter()
                .find(|(row, _)| *row == tile)
                .map_or(&self.conv_direct3, |(_, function)| function),
            // a matrix-unit Conv carries its own function (`Launch::function`); never asked here
            Which::ConvMma(..) => &self.conv_direct3,
            // the load's matrix-unit MatMul runs through the launch's own function, attached at its prepare
            Which::MatMulMma(_) => &self.matmul_tiled,
            Which::Pool => &self.pool,
            Which::Relu => &self.relu,
            Which::Sigmoid => &self.sigmoid,
            Which::Gather => &self.gather,
            Which::ResizeLinear => &self.resize_linear,
            Which::Add => &self.add,
            Which::HardSigmoid => &self.hardsigmoid,
            Which::BatchNorm => &self.batchnorm,
            Which::GlobalAvgPool => &self.globalavgpool,
            // every count the rule names is built
            Which::ConvTranspose(per_thread) => self
                .convtranspose
                .iter()
                .find(|(built, _)| *built == per_thread)
                .map_or(&self.conv, |(_, function)| function),
            Which::Sub => &self.sub,
            Which::Div => &self.div,
            Which::Sqrt => &self.sqrt,
            Which::Square => &self.square,
            Which::ReduceMean => &self.reducemean,
            Which::ArgMax => &self.argmax,
            Which::ReduceMax => &self.reducemax,
            Which::Softmax => &self.softmax,
            Which::MatMul => &self.matmul,
            Which::MatMulTiled => &self.matmul_tiled,
            Which::AveragePool => &self.averagepool,
            Which::Erf => &self.erf,
            Which::Tanh => &self.tanh,
            Which::Sin => &self.sin,
            Which::Cos => &self.cos,
            Which::Exp => &self.exp,
            Which::Reciprocal => &self.reciprocal,
            Which::Softplus => &self.softplus,
            Which::Clip => &self.clip,
            Which::PRelu => &self.prelu,
            Which::Equal => &self.equal,
            Which::Where => &self.where_,
            Which::Pad => &self.pad,
            Which::Fill => &self.fill,
            Which::ConstList => &self.constlist,
            Which::AddPeriodic => &self.add_periodic,
            Which::MulPeriodic => &self.mul_periodic,
            Which::SubPeriodic => &self.sub_periodic,
            Which::DivPeriodic => &self.div_periodic,
            Which::Embedding => &self.embedding,
            Which::ReduceSum => &self.reducesum,
            Which::LayerNorm => &self.layernorm,
            Which::LayerNormRows => &self.layernorm_rows,
            // every count the table names is built
            Which::LayerNormColumns(cols) => self
                .layernorm_columns
                .iter()
                .find(|(built, _)| *built == cols)
                .map_or(&self.layernorm_rows, |(_, function)| function),
            Which::SoftmaxRows => &self.softmax_rows,
            Which::SoftmaxThread => &self.softmax_thread,
            Which::TransposeSwap => &self.transpose_swap,
            Which::CastFF => &self.cast_ff,
            Which::CastFU => &self.cast_fu,
            Which::CastUF => &self.cast_uf,
            Which::CastUU => &self.cast_uu,
            Which::ByteTable => &self.byte_table,
            // a chain carries its own function (`Launch::function`); never asked here
            Which::Chain => &self.mul,
        }
    }
}

/// The run state, allocated at the seal: the kernels, one buffer a seat, and the dispatches prepared for the last
/// binding.
struct Run {
    kernels: Kernels,
    seats: Vec<DeviceBuffer>,
    /// One stream a seat: the seat's dispatches are captured on it and its captured graph replayed on it, so seats own no state in common.
    streams: Vec<Stream>,
    /// The table of each folded port of bytes ([`byte_tables`]), in the plan's order: the load's own constants, the same for every seat.
    byte_tables: Vec<DeviceBuffer>,
    prepared: Option<Prepared>,
    /// The seats a call in flight holds (group 47), by seat: their inputs, outputs and replayed graph are that call's until it is
    /// collected. Empty until the first enqueue.
    held: Vec<bool>,
    /// Bindings replaced while a call was in flight: kept, with the graphs and tables that call replays, until no seat is held.
    retired: Vec<Prepared>,
    /// The kernels built for operands stored as binary16 ([`stored_kernel`], [`parts_kernel`]), by their keys (which name the kernel and
    /// its widths, never a binding's extents): built once for the load, a new binding reusing every one built before.
    stored_kernels: BTreeMap<String, Arc<Function>>,
}

/// The dispatches of one binding, and (a seat a graph) the captured replay of them: a request launches one CUDA graph
/// instead of one kernel a dispatch.
struct Prepared {
    symbols: Symbols,
    launches: Vec<Launch>,
    graphs: Vec<Option<CapturedGraph>>,
}

/// Whether a request replays a captured graph: always, but under the kernel profile (`--diagnostics
/// nvidia-kernel-profile`), which times the kernels one by one. (The developer switch `TENTA_NVIDIA_GRAPH_RUN=0` is
/// deleted by the no-environment rule.)
fn replay_enabled() -> bool {
    !crate::diagnostics::kernel_profile_on()
}

/// A MatMul with at least this long a sum runs the tiled kernel.
const MATMUL_TILED_MIN_K: u64 = 32;
/// ... and at least this many multiply-adds (the small graphs' matmuls stay on the thread-an-output kernel, which a tile of one batch does not beat).
const MATMUL_TILED_MIN_MACS: u64 = 2_000_000;

/// The most operations and the most distinct inputs of one chain, on its own or in a Conv's epilogue.
const CHAIN_MAX_STEPS: usize = 12;
const CHAIN_MAX_INPUTS: usize = 8;

/// **What a chain runs of a node**: its operation and the three words of each operand ([`kernels::chain_operand_words`]; none for an operation of
/// one operand, read whole and in order), where the chain kernel computes the node's own dispatch's bits. `operands` and `out` are the
/// dimensions of the node's operands and of its result.
fn chain_form(op: &GraphOp, operands: &[Vec<u64>], out: &[u64]) -> Option<Ew> {
    let unary = |op| Some(Ew::one(op, Vec::new()));
    match op {
        GraphOp::Relu => unary(kernels::ChainOp::Relu),
        GraphOp::Sigmoid => unary(kernels::ChainOp::Sigmoid),
        GraphOp::Erf => unary(kernels::ChainOp::Erf),
        GraphOp::HardSigmoid { alpha, beta } => unary(kernels::ChainOp::HardSigmoid {
            alpha: *alpha,
            beta: *beta,
        }),
        GraphOp::Add | GraphOp::Mul | GraphOp::Sub | GraphOp::Div => {
            let [a, b] = operands else { return None };
            Some(Ew::one(
                chain_op_of(op),
                vec![
                    kernels::chain_operand_words(a, out)?,
                    kernels::chain_operand_words(b, out)?,
                ],
            ))
        }
        // `graph_batchnorm_f32`'s bits in five steps (`ChainOp::SqrtPlus`'s order): `x - mean`, `sqrt(var + epsilon)`, the quotient, the
        // product by `scale`, the sum with `bias`; the four per-channel operands read one value a channel of `x`'s axis 1
        GraphOp::BatchNormalization { epsilon } => {
            let [x, scale, bias, mean, var] = operands else {
                return None;
            };
            let channels = *x.get(1)?;
            if [scale, bias, mean, var]
                .iter()
                .any(|operand| operand.as_slice() != [channels])
            {
                return None;
            }
            let mut per_channel = vec![1; x.len()];
            per_channel[1] = channels;
            let channel = kernels::chain_operand_words(&per_channel, out)?;
            let step = |op, lhs, rhs| EwStep { op, lhs, rhs };
            let (operand, own) = (EwSrc::Operand, EwSrc::Own);
            Some(Ew {
                steps: vec![
                    step(kernels::ChainOp::Sub, operand(0), operand(3)),
                    step(
                        kernels::ChainOp::SqrtPlus { addend: *epsilon },
                        operand(4),
                        operand(4),
                    ),
                    step(kernels::ChainOp::Div, own(0), own(1)),
                    step(kernels::ChainOp::Mul, own(2), operand(1)),
                    step(kernels::ChainOp::Add, own(3), operand(2)),
                ],
                operands: vec![
                    kernels::chain_operand_words(x, out)?,
                    channel,
                    channel,
                    channel,
                    channel,
                ],
            })
        }
        _ => None,
    }
}

/// Whether a Conv runs the row kernel: one group over a one-row input with a one-row kernel past the dense kernel's taps, no padding, stride
/// one, no dilation (`channels` and `filters` the input's and the result's, `h` and `ho` their rows).
#[allow(clippy::too_many_arguments)]
fn conv_is_row(
    group: u64,
    kernel: [u64; 2],
    pads: [u64; 4],
    strides: [u64; 2],
    dilations: [u64; 2],
    channels: u64,
    filters: u64,
    rows: (u64, u64),
) -> bool {
    kernels::conv_variant_dilated(group, kernel, pads, strides, dilations, channels, filters)
        == kernels::ConvVariant::General
        && group == 1
        && kernel[0] == 1
        && kernel[1] >= 2
        && rows == (1, 1)
        && pads == [0; 4]
        && strides == [1, 1]
        && channels * kernel[1] > kernels::DENSE_MAX_TAPS
}

/// Whether the kernel a Conv or ConvTranspose node runs has an epilogue: every one but the row kernel ([`conv_is_row`]), judged by the node
/// and its dimensions alone, so the load's precision plan and the card's size do not move a group. `folded` is the padding the Conv runs with
/// where a Pad was folded into it, `x` and `out` the input's and the result's dimensions.
fn conv_takes_a_tail(op: &GraphOp, folded: Option<&[u64; 4]>, x: &[u64], out: &[u64]) -> bool {
    let (&[_, c, h, _], &[_, m, ho, _]) = (x, out) else {
        return false;
    };
    match op {
        GraphOp::ConvTranspose { .. } => true,
        GraphOp::Conv {
            group,
            kernel,
            pads,
            strides,
            dilations,
        } => !conv_is_row(
            *group,
            *kernel,
            *folded.unwrap_or(pads),
            *strides,
            *dilations,
            c,
            m,
            (h, ho),
        ),
        _ => false,
    }
}

/// **Whether the kernel a MatMul node runs has an epilogue**: every MatMul kernel ([`Which::MatMul`], [`Which::MatMulTiled`],
/// [`Which::MatMulMma`]) runs a tail on its product, so a MatMul the backend lowers (operands and result of rank two to four, the result at
/// least two) heads a group whatever the load's precision plan chooses for it.
fn matmul_takes_a_tail(a: &[u64], b: &[u64], out: &[u64]) -> bool {
    (2..=4).contains(&a.len()) && (2..=4).contains(&b.len()) && out.len() >= 2
}

/// **A MatMul's result `[.., m, n]` read as a Conv's `[batches, m, 1, n]`**: a row is a filter, a column a pixel of a one-row image, a batch
/// an image (the order of the elements is the same).
fn matmul_as_conv(dims: &[u64]) -> Option<Vec<u64>> {
    let (&n, rest) = dims.split_last()?;
    let (&m, batches) = rest.split_last()?;
    let batches = batches.iter().try_fold(1_u64, |a, d| a.checked_mul(*d))?;
    Some(vec![batches, m, 1, n])
}

/// **Whether the columns kernel runs a layer norm over the channels of a source of `source`'s dimensions** (`fold_channel_norms`): what this
/// backend answers the shared rule. `kernels::layernorm_columns_f32` computes each column `(n, ., w)` with the layer norm rows kernel's
/// operations in their order (`kernels::layernorm_rows_f32`, which is `kernels::layernorm_f32`'s bit for bit), so it takes `[N, C, W]` of
/// at most [`kernels::LAYERNORM_COLUMNS_MAX_C`] channels (its tile in shared memory), rows of at least [`kernels::LAYERNORM_COLUMNS_MIN_W`]
/// (below it the kernel only ties the swaps and the rows norm), no extent zero, the elements and the launch's threads under the graph
/// kernels' limit. The choice, and the columns a block (`kernels::layernorm_columns_cols`), are the shape's alone, never the batch's or the
/// call's: both sides of the gate answer the same bits (`the_columns_layernorm_answers_the_swaps_and_the_rows_norms_bytes`).
fn columns_take(source: &[u64]) -> bool {
    let &[n, c, w] = source else {
        return false;
    };
    let threads = n
        .checked_mul(w.div_ceil(u64::from(kernels::layernorm_columns_cols(c, w))))
        .and_then(|blocks| blocks.checked_mul(u64::from(kernels::GRAPH_KERNEL_BLOCK)));
    let elements = n.checked_mul(c).and_then(|nc| nc.checked_mul(w));
    n > 0
        && w >= kernels::LAYERNORM_COLUMNS_MIN_W
        && c > 0
        && c <= kernels::LAYERNORM_COLUMNS_MAX_C
        && [threads, elements]
            .iter()
            .all(|count| count.is_some_and(|count| count < kernels::ELEMENT_LIMIT))
}

/// **Whether this backend runs a copy the shared planner composed** (`compose_copies`): what it answers the shared rule.
/// `kernels::gather_f32` reads `src[T0[c0] + T1[c1] + T2[c2] + T3[c3]]`, so it takes a result of at most four axes that are not units, each
/// entry and each element's offset under the graph kernels' limit ([`composed_gather`]), between two values of four-byte elements (the data
/// movers' own). The gather moves each element as the copies did, so the bits are theirs.
fn composed_take(program: &GraphProgram, copy: &ComposedCopy) -> bool {
    let four = |value: u32| {
        program
            .dtypes
            .get(value as usize)
            .and_then(|dtype| onnx_graph_dtype_width(*dtype))
            == Some(4)
    };
    four(copy.source) && four(copy.result) && composed_gather(copy).is_some()
}

/// **The gather of a composed copy**: the words `d1 d2 d3 total` and the four tables of `kernels::gather_f32`. An axis of one extent is
/// dropped, its one offset added to every entry of the first axis that stays; the axes that stay are padded in front with axes of one,
/// whose tables are `[0]`. `None` past four axes that stay, or where an entry or the largest offset an element sums is not under
/// [`kernels::ELEMENT_LIMIT`].
fn composed_gather(copy: &ComposedCopy) -> Option<([u32; 3], u32, [Vec<u32>; 4])> {
    let constant = copy
        .tables
        .iter()
        .filter(|table| table.len() == 1)
        .try_fold(0_u64, |sum, table| sum.checked_add(*table.first()?))?;
    let mut wide: Vec<Vec<u64>> = copy
        .tables
        .iter()
        .filter(|table| table.len() != 1)
        .cloned()
        .collect();
    if wide.is_empty() {
        wide.push(vec![0]);
    }
    if wide.len() > 4 || wide.iter().any(Vec::is_empty) {
        return None;
    }
    for entry in wide.first_mut()? {
        *entry = entry.checked_add(constant)?;
    }
    let largest = wide.iter().try_fold(0_u64, |sum, table| {
        sum.checked_add(table.iter().copied().max()?)
    })?;
    if largest >= kernels::ELEMENT_LIMIT {
        return None;
    }
    let dims: Vec<u64> = wide.iter().map(|table| table.len() as u64).collect();
    let (words, total) = kernels::gather_words(&dims).ok()?;
    let mut tables: [Vec<u32>; 4] = Default::default();
    let lead = 4 - wide.len();
    for (axis, slot) in tables.iter_mut().enumerate() {
        *slot = match axis.checked_sub(lead) {
            None => vec![0],
            Some(own) => wide
                .get(own)?
                .iter()
                .map(|entry| u32::try_from(*entry).ok())
                .collect::<Option<_>>()?,
        };
    }
    Some((words, total, tables))
}

/// **Whether a Conv's kernel reads a Pad before it as its own padding to the Pad's bits** (the ADR-0045 amendment of 2026-11-30, a Pad is its
/// Conv's padding): what this backend answers the shared `fold_pads`. The general, the dense, the direct and tiled 3x3 and the depthwise
/// kernels, and the matrix unit's, read a position outside the plane as `+0.0` on any side by any amount and take its product like any other
/// tap, in the order they sum the padded tensor in. A fold is taken where the Conv runs the same one of those with the padding as it ran over
/// the padded tensor: `padded` and `source` are the dimensions of the Pad's result as the Conv reads it and of the Pad's input (`[N, C, W]`
/// read as the row `[N, C, 1, W]`), `out` the Conv's result's. The pointwise kernel and the row kernel run only a Conv with no padding, so a
/// 1x1 Conv and a row Conv keep their Pad (the folded Conv would run another kernel than the padded tensor's).
///
/// **A Pad by its border** is taken only where the folded Conv runs the general kernel ([`Which::Conv`], a depthwise Conv of one output row
/// among them: `kernels::depthwise_runs`), whose edge form clamps every tap into the plane (`kernels::conv_edge_f32`, the same taps in the
/// same order): no other kernel has that form, so a Conv on the matrix unit on any card (`conv_mma::conv_mma_applies` at no tile floor), the
/// dense, the direct, the depthwise and the row kernel keep their Pad. The edge kernel reads its padding and extents as signed 32-bit words.
fn conv_takes_a_pad(
    op: &GraphOp,
    fold: &PadFold,
    padded: &[u64],
    source: &[u64],
    out: &[u64],
) -> bool {
    let GraphOp::Conv {
        group,
        kernel,
        pads,
        strides,
        dilations,
    } = op
    else {
        return false;
    };
    let source = match *source {
        [n, c, w] => [n, c, 1, w],
        [n, c, h, w] => [n, c, h, w],
        _ => return false,
    };
    let (&[_, c, padded_h, padded_w], [_, _, h, w], &[_, m, ho, wo]) = (padded, source, out) else {
        return false;
    };
    let kernel_with = |pads: [u64; 4], rows: u64| {
        (
            kernels::conv_variant_dilated(*group, *kernel, pads, *strides, *dilations, c, m),
            conv_is_row(
                *group,
                *kernel,
                pads,
                *strides,
                *dilations,
                c,
                m,
                (rows, ho),
            ),
        )
    };
    let (before, after) = (kernel_with(*pads, padded_h), kernel_with(fold.pads, h));
    if before != after || fold.pads.iter().any(|pad| u32::try_from(*pad).is_err()) {
        return false;
    }
    if !fold.edge {
        return true;
    }
    // the general kernel alone has the edge form: a depthwise Conv of one output row runs it too
    let general = match after.0 {
        kernels::ConvVariant::General => true,
        kernels::ConvVariant::Depthwise => !kernels::depthwise_runs(ho),
        _ => false,
    };
    // the clamp reads the plane's last row and column: an empty plane has none
    let signed = h > 0
        && w > 0
        && fold
            .pads
            .iter()
            .chain(&[h, w, padded_h, padded_w])
            .all(|extent| i32::try_from(*extent).is_ok());
    general
        && !after.1
        && !conv_mma::conv_mma_applies(*group, c, *kernel, m, ho.saturating_mul(wo), 0)
        && signed
}

/// The tail class of one chain input of a Conv with `filters` filters and `hw` pixels an image producing `total` elements, or none when the tail
/// kernel cannot index it. A `[N, 1, H, W]` operand (a speech model's mask over its frames) is read at its image's pixel
/// ([`conv_mma::TailInput::Position`]).
fn tail_class(words: [u32; 3], total: u64, filters: u64, hw: u64) -> Option<conv_mma::TailInput> {
    let [inner, period, outer] = words;
    let (inner, period) = (u64::from(inner), u64::from(period));
    if outer != u32::MAX {
        // a `[N, 1, H, W]` operand: one value an image's pixel
        return (inner == 1 && period == hw && Some(u64::from(outer)) == filters.checked_mul(hw))
            .then_some(conv_mma::TailInput::Position);
    }
    if inner == 1 && period == total {
        Some(conv_mma::TailInput::Element)
    } else if inner == 1 && period == 1 {
        Some(conv_mma::TailInput::Scalar)
    } else if inner == hw && period == filters {
        Some(conv_mma::TailInput::Channel)
    } else if inner == 1 && period == hw {
        // one value a pixel of every image (a MatMul's bias over its columns)
        Some(conv_mma::TailInput::Pixel)
    } else {
        None
    }
}

/// Where a group's chain takes one of its inputs from: the result of the Conv at the group's head (a register of its epilogue), or the memory
/// the member `member` reads as its operand `operand`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupInput {
    Head,
    Memory {
        member: usize,
        operand: usize,
    },
    /// The operand of the nearest Resize at this index of the stated list, read through its tables (`GroupSource::Gathered`).
    Gathered {
        gather: usize,
    },
}

/// **The chain a group of the shared planner runs**: the inputs its steps number (each with the three words it is read by), the steps, and
/// the tail classes of the inputs where the group's head is a Conv.
#[derive(Clone, Debug, PartialEq, Eq)]
struct GroupChain {
    inputs: Vec<(GroupInput, [u32; 3])>,
    steps: Vec<kernels::ChainStep>,
    /// One class an input, where the chain runs in a Conv's epilogue.
    tail: Option<Vec<conv_mma::TailInput>>,
}

/// A value a chain holds: the result of its step at this index, or its input in this place.
#[derive(Clone, Copy)]
enum Held {
    Step(usize),
    In(usize),
}

/// **The chain of the group `members`, where this backend's kernels run it** (the `takes` of the shared `group_steps`, the ADR-0045 amendment
/// of 2026-11-30, grouped steps): `forms[k]` is what a chain runs of member `k` ([`chain_form`]; a head has none), `values[k]` the values
/// member `k` reads in its operation's order, `out` the dimensions of the head Conv's result where it has one, else of the group's stream (the same elements in the same order), and `head` whether member 0 is a Conv whose kernel
/// has an epilogue. A group is taken where:
///
/// - every elementwise member has a form, the steps are at most [`CHAIN_MAX_STEPS`] and the inputs at most [`CHAIN_MAX_INPUTS`];
/// - an operand that is a member's result is read whole and in order (it is a register: the last step's, or the one an earlier step left);
/// - in an epilogue every input in memory is one the tail kernel indexes: the output's own shape, one value a filter, or one value for all (an
///   `erf` is a step as any other: its body is emitted for each output a thread holds, its labels tagged by that output).
///
/// The steps name their operands in the node's order. An input in memory is one input of the chain where two steps read the same value by the
/// same words.
fn group_chain(
    members: &[GroupMember],
    forms: &[Option<Ew>],
    values: &[Vec<u32>],
    out: &[u64],
    head: bool,
) -> Option<GroupChain> {
    let total = out.iter().try_fold(1_u64, |a, d| a.checked_mul(*d))?;
    let identity = [1, u32::try_from(total).ok()?, u32::MAX];
    let first = usize::from(head);
    let mut inputs: Vec<(GroupInput, [u32; 3])> = Vec::new();
    // the value and the words each memory input was first named by
    let mut named: Vec<Option<(u32, [u32; 3])>> = Vec::new();
    let mut steps: Vec<kernels::ChainStep> = Vec::new();
    // the step that holds each member's result
    let mut ends: Vec<Option<usize>> = vec![None; members.len()];
    for (at, member) in members.iter().enumerate().skip(first) {
        let form = forms.get(at)?.as_ref()?;
        let mut sources: Vec<Held> = Vec::with_capacity(member.operands.len());
        for (position, operand) in member.operands.iter().enumerate() {
            let words = form.operands.get(position).copied().unwrap_or(identity);
            sources.push(match operand {
                GroupSource::Member(from) if head && *from == 0 => {
                    if words != identity {
                        return None;
                    }
                    let known = inputs
                        .iter()
                        .position(|(input, _)| *input == GroupInput::Head);
                    Held::In(known.unwrap_or_else(|| {
                        inputs.push((GroupInput::Head, identity));
                        named.push(None);
                        inputs.len() - 1
                    }))
                }
                GroupSource::Member(from) => {
                    if words != identity {
                        return None;
                    }
                    Held::Step((*ends.get(*from)?)?)
                }
                // a copy read through: the operand has the stream's elements, and no Conv's epilogue reads through a gather
                GroupSource::Gathered(gather) => {
                    if words != identity || head {
                        return None;
                    }
                    // a copy read twice (`Mul(r, r)`) is one input
                    let input = GroupInput::Gathered { gather: *gather };
                    let known = inputs.iter().position(|(known, _)| *known == input);
                    Held::In(known.unwrap_or_else(|| {
                        inputs.push((input, identity));
                        named.push(None);
                        inputs.len() - 1
                    }))
                }
                GroupSource::Value(value) => {
                    // the member's own read at this position names the same value
                    if values.get(at)?.get(position) != Some(value) {
                        return None;
                    }
                    let key = Some((*value, words));
                    let known = named.iter().position(|name| *name == key);
                    Held::In(known.unwrap_or_else(|| {
                        inputs.push((
                            GroupInput::Memory {
                                member: at,
                                operand: position,
                            },
                            words,
                        ));
                        named.push(key);
                        inputs.len() - 1
                    }))
                }
            });
        }
        // each step's operands as the chain names them where the step is emitted: the step just before it is `Acc`
        let base = steps.len();
        for own in &form.steps {
            let now = steps.len();
            let source = |src: EwSrc| -> Option<kernels::ChainSrc> {
                let held = match src {
                    EwSrc::Operand(position) => *sources.get(position)?,
                    EwSrc::Own(j) if base + j < now => Held::Step(base + j),
                    EwSrc::Own(_) => return None,
                };
                Some(match held {
                    Held::In(k) => kernels::ChainSrc::In(k),
                    Held::Step(i) if i + 1 == now => kernels::ChainSrc::Acc,
                    Held::Step(i) => kernels::ChainSrc::Step(i),
                })
            };
            steps.push(kernels::ChainStep {
                op: own.op,
                lhs: source(own.lhs)?,
                rhs: source(own.rhs)?,
            });
        }
        *ends.get_mut(at)? = Some(steps.len().checked_sub(1)?);
    }
    if steps.is_empty() || steps.len() > CHAIN_MAX_STEPS || inputs.len() > CHAIN_MAX_INPUTS {
        return None;
    }
    let tail = if head {
        let &[_, filters, ho, wo] = out else {
            return None;
        };
        Some(
            inputs
                .iter()
                .map(|(input, words)| match input {
                    GroupInput::Head => Some(conv_mma::TailInput::Conv),
                    GroupInput::Memory { .. } => tail_class(*words, total, filters, ho * wo),
                    GroupInput::Gathered { .. } => None,
                })
                .collect::<Option<Vec<_>>>()?,
        )
    } else {
        None
    };
    Some(GroupChain {
        inputs,
        steps,
        tail,
    })
}

/// The part of a kernel's cache key that names its stored widths: nothing for the `f32` kernel (`widths` empty), so the keys and the
/// kernels of a load stored as `f32` are the ones before the word; else the widths, so two width variants never share a function.
fn width_key(widths: &[kernels::Stored]) -> String {
    if widths.is_empty() {
        String::new()
    } else {
        format!(":stored{widths:?}")
    }
}

/// **The function of `signature` in a binding's cache**, emitted by `emit` and loaded on `card` the first time it is asked.
fn cached_kernel(
    card: &Arc<Card>,
    built: &mut BTreeMap<String, Arc<Function>>,
    signature: String,
    emit: impl FnOnce(usize) -> Result<crate::emitter::PtxKernel, crate::emitter::EmitError>,
) -> Result<Arc<Function>, NvidiaGraphError> {
    if let Some(function) = built.get(&signature) {
        return Ok(Arc::clone(function));
    }
    let kernel =
        emit(built.len()).map_err(|error| NvidiaGraphError::Device(format!("{error:?}")))?;
    let module = card
        .load_ptx(kernel.image.text())
        .map_err(|error| NvidiaGraphError::device(&error))?;
    let function = Arc::new(
        module
            .function(&kernel.descriptor.name)
            .map_err(|error| NvidiaGraphError::device(&error))?,
    );
    built.insert(signature, Arc::clone(&function));
    Ok(function)
}

/// The kernel of a chain of `inputs` inputs running `steps`, its operands stored at `widths` (empty: `f32`), built once a distinct chain of
/// a binding.
fn chain_kernel(
    card: &Arc<Card>,
    target: Target,
    built: &mut BTreeMap<String, Arc<Function>>,
    inputs: usize,
    tabled: &[bool],
    steps: &[kernels::ChainStep],
    widths: &[kernels::Stored],
) -> Result<Arc<Function>, NvidiaGraphError> {
    let signature = format!("chain:{inputs}:{tabled:?}:{steps:?}{}", width_key(widths));
    cached_kernel(card, built, signature, |count| {
        kernels::chain_f32(
            target,
            &format!("graph_chain_{count}"),
            inputs,
            tabled,
            steps,
            widths,
        )
    })
}

/// The depthwise Conv of `kernel` with no tail, its operands stored at `widths` (empty: `f32`), built once a distinct kernel of a binding.
fn depthwise_kernel(
    card: &Arc<Card>,
    target: Target,
    built: &mut BTreeMap<String, Arc<Function>>,
    kernel: [u32; 2],
    widths: &[kernels::Stored],
) -> Result<Arc<Function>, NvidiaGraphError> {
    let signature = format!("depthwise:{kernel:?}{}", width_key(widths));
    cached_kernel(card, built, signature, |_| {
        kernels::conv_depthwise_f32(target, kernel, None, widths)
    })
}

/// The general Conv over a border padding with no tail ([`Which::ConvEdge`]), its operands stored at `widths` (empty: `f32`), built once a
/// distinct width of a binding.
fn edge_kernel(
    card: &Arc<Card>,
    target: Target,
    built: &mut BTreeMap<String, Arc<Function>>,
    widths: &[kernels::Stored],
) -> Result<Arc<Function>, NvidiaGraphError> {
    let signature = format!("edge{}", width_key(widths));
    cached_kernel(card, built, signature, |_| {
        kernels::conv_edge_f32(target, None, widths)
    })
}

/// The kernel of the Conv or MatMul `which` with `tail` in its epilogue, its operands stored at `widths` (empty: `f32`; a split Conv's are its
/// combine's), built once a distinct pair of a binding.
fn tail_kernel(
    card: &Arc<Card>,
    target: Target,
    built: &mut BTreeMap<String, Arc<Function>>,
    which: Which,
    mut tail: conv_mma::ConvTail,
    widths: &[kernels::Stored],
) -> Result<Arc<Function>, NvidiaGraphError> {
    let kind = match which {
        Which::ConvPointwiseSplit(..) | Which::ConvMmaSplit(..) => "ConvSplitCombine".to_owned(),
        _ => format!("{which:?}"),
    };
    let signature = format!(
        "tail:{kind}:{:?}:{:?}{}",
        tail.inputs,
        tail.steps,
        width_key(widths)
    );
    cached_kernel(card, built, signature, |count| match which {
        Which::ConvDepthwise(kernel) => {
            tail.name = format!("graph_conv_depthwise_f32_tail_{count}");
            kernels::conv_depthwise_f32(target, kernel, Some(&tail), widths)
        }
        Which::ConvTranspose(per_thread) => {
            tail.name = format!("graph_convtranspose_{per_thread}_f32_tail_{count}");
            kernels::convtranspose_f32(target, per_thread, Some(&tail), widths)
        }
        Which::Conv => {
            tail.name = format!("graph_conv_f32_tail_{count}");
            kernels::conv_f32(target, Some(&tail), widths)
        }
        Which::ConvEdge => {
            tail.name = format!("graph_conv_edge_f32_tail_{count}");
            kernels::conv_edge_f32(target, Some(&tail), widths)
        }
        Which::ConvDense => {
            tail.name = format!("graph_conv_dense_f32_tail_{count}");
            kernels::conv_dense_f32(target, Some(&tail), widths)
        }
        Which::ConvDirect3 => {
            tail.name = format!("graph_conv_direct3_f32_tail_{count}");
            kernels::conv_direct3_f32(target, Some(&tail), widths)
        }
        Which::ConvTile3(tile) => {
            tail.name = format!("graph_conv_tile3_f32_tail_{count}");
            kernels::conv_tile3_f32(target, tile, Some(&tail), widths)
        }
        Which::ConvPointwise(tile) => {
            tail.name = format!("graph_conv_pointwise_{}_f32_tail_{count}", tile.label());
            kernels::conv_pointwise_f32(target, tile, Some(&tail), widths)
        }
        // a split Conv's epilogue runs in its combine, which does not depend on the parts, the tile or the operands
        Which::ConvPointwiseSplit(..) | Which::ConvMmaSplit(..) => {
            tail.name = format!("graph_conv_split_combine_f32_tail_{count}");
            kernels::conv_split_combine_f32(target, Some(&tail), widths)
        }
        Which::ConvMma(operands, tile) => {
            tail.name = format!("{}_tail_{count}", conv_mma::conv_mma_name(operands, tile));
            conv_mma::conv_mma(target, operands, tile, Some(&tail), widths)
        }
        Which::MatMul => {
            tail.name = format!("graph_matmul_f32_tail_{count}");
            kernels::matmul_f32(target, Some(&tail), widths)
        }
        Which::MatMulTiled => {
            tail.name = format!("graph_matmul_tiled_f32_tail_{count}");
            kernels::matmul_tiled_f32(target, Some(&tail), widths)
        }
        Which::MatMulMma(operands) => {
            tail.name = format!("{}_tail_{count}", operands.matmul_kernel_name());
            conv_mma::matmul_mma(target, operands, Some(&tail), widths)
        }
        _ => Err(crate::emitter::EmitError::BadOperand(
            "a Conv kernel with no epilogue",
        )),
    })
}

/// **The widths of a launch's activation operands in its kernel's order** (the order each emitter of `graph_program` and `graph_conv_mma`
/// documents), from where each operand lies ([`Operand`]): a Conv's input, its result and its tail's inputs (its filters and bias are no
/// activation); a split Conv's combine's result and tail inputs (its parts are `f32` sums); a tiled MatMul's right operand first; a Cast's
/// float sides; a table-driven kernel's float operands and result. Empty where every width is `f32`: the launch then runs the load's own
/// `f32` kernel, as before the word.
fn stored_widths(launch: &Launch) -> Vec<kernels::Stored> {
    let read = |at: usize| {
        launch
            .reads
            .get(at)
            .map_or(kernels::Stored::F32, |operand| operand.2)
    };
    let out = launch.write.2;
    let tails = launch.reads.iter().skip(3).map(|operand| operand.2);
    let widths: Vec<kernels::Stored> = match launch.kernel {
        Which::Conv
        | Which::ConvEdge
        | Which::ConvDense
        | Which::ConvDirect3
        | Which::ConvTile3(_)
        | Which::ConvMma(..)
        | Which::ConvPointwise(_)
        | Which::ConvRow
        | Which::ConvDepthwise(_)
        | Which::ConvTranspose(_) => [read(0), out].into_iter().chain(tails).collect(),
        Which::ConvPointwiseSplit(..) | Which::ConvMmaSplit(..) => {
            std::iter::once(out).chain(tails).collect()
        }
        Which::Pool
        | Which::Relu
        | Which::Sigmoid
        | Which::ConcatCopy
        | Which::HardSigmoid
        | Which::GlobalAvgPool
        | Which::Sqrt
        | Which::Square
        | Which::ReduceMean
        | Which::ReduceMax
        | Which::ReduceSum
        | Which::Softmax
        | Which::SoftmaxRows
        | Which::SoftmaxThread
        | Which::TransposeSwap
        | Which::AveragePool
        | Which::Erf
        | Which::Tanh
        | Which::Sin
        | Which::Cos
        | Which::Exp
        | Which::Reciprocal
        | Which::Softplus
        | Which::Clip
        | Which::CastFF
        | Which::BatchNorm
        | Which::LayerNorm
        | Which::LayerNormRows
        | Which::LayerNormColumns(_)
        | Which::Gather
        | Which::Pad
        | Which::ResizeLinear => vec![read(0), out],
        Which::ArgMax | Which::CastFU => vec![read(0)],
        Which::CastUF | Which::Fill | Which::ConstList | Which::Embedding | Which::ByteTable => {
            vec![out]
        }
        Which::CastUU => Vec::new(),
        Which::Equal => vec![read(0), read(1)],
        Which::Where => vec![read(1), read(2), out],
        Which::MatMulTiled | Which::MatMulMma(_) => [read(1), read(0), out]
            .into_iter()
            .chain(launch.reads.iter().skip(2).map(|operand| operand.2))
            .collect(),
        Which::MatMul => [read(0), read(1), out]
            .into_iter()
            .chain(launch.reads.iter().skip(2).map(|operand| operand.2))
            .collect(),
        Which::Add
        | Which::Mul
        | Which::Sub
        | Which::Div
        | Which::PRelu
        | Which::AddPeriodic
        | Which::MulPeriodic
        | Which::SubPeriodic
        | Which::DivPeriodic => vec![read(0), read(1), out],
        Which::Chain => launch
            .reads
            .iter()
            .map(|operand| operand.2)
            .chain(std::iter::once(out))
            .collect(),
    };
    if widths.iter().all(|width| *width == kernels::Stored::F32) {
        Vec::new()
    } else {
        widths
    }
}

/// **The kernel a launch of `which` with no epilogue runs where an operand is stored as binary16** (`widths` not empty, in the kernel's
/// order: [`stored_widths`]), built once a distinct kernel and widths of the load; the `f32` launches run the load's own table
/// ([`Kernels`]). A split Conv's is its combine; a matrix-unit MatMul's operands are the one `f16` term the load runs it under. A chain, a
/// depthwise Conv and an edge Conv are built by their own ([`chain_kernel`], [`depthwise_kernel`], [`edge_kernel`]).
fn stored_kernel(
    card: &Arc<Card>,
    target: Target,
    built: &mut BTreeMap<String, Arc<Function>>,
    which: Which,
    widths: &[kernels::Stored],
) -> Result<Arc<Function>, NvidiaGraphError> {
    let signature = format!("stored:{which:?}{}", width_key(widths));
    cached_kernel(card, built, signature, |_| match which {
        Which::Mul => kernels::mul_f32(target, widths),
        Which::ConcatCopy => kernels::concat_copy_f32(target, widths),
        Which::Conv => kernels::conv_f32(target, None, widths),
        Which::ConvDense => kernels::conv_dense_f32(target, None, widths),
        Which::ConvDirect3 => kernels::conv_direct3_f32(target, None, widths),
        Which::ConvTile3(tile) => kernels::conv_tile3_f32(target, tile, None, widths),
        Which::ConvMma(operands, tile) => conv_mma::conv_mma(target, operands, tile, None, widths),
        Which::ConvPointwise(tile) => kernels::conv_pointwise_f32(target, tile, None, widths),
        Which::ConvPointwiseSplit(..) | Which::ConvMmaSplit(..) => {
            kernels::conv_split_combine_f32(target, None, widths)
        }
        Which::ConvRow => kernels::conv_row_f32(target, widths),
        Which::ConvTranspose(per_thread) => {
            kernels::convtranspose_f32(target, per_thread, None, widths)
        }
        Which::Pool => kernels::maxpool_f32(target, widths),
        Which::Relu => kernels::relu_f32(target, widths),
        Which::Sigmoid => kernels::sigmoid_f32(target, widths),
        Which::Gather => kernels::gather_f32(target, widths),
        Which::ResizeLinear => kernels::resize_linear_f32(target, widths),
        Which::Add => kernels::add_f32(target, widths),
        Which::HardSigmoid => kernels::hardsigmoid_f32(target, widths),
        Which::BatchNorm => kernels::batchnorm_f32(target, widths),
        Which::GlobalAvgPool => kernels::globalavgpool_f32(target, widths),
        Which::Sub => kernels::sub_f32(target, widths),
        Which::Div => kernels::div_f32(target, widths),
        Which::Sqrt => kernels::sqrt_f32(target, widths),
        Which::Square => kernels::square_f32(target, widths),
        Which::ReduceMean => kernels::reducemean_f32(target, widths),
        Which::ArgMax => kernels::argmax_f32(target, widths),
        Which::ReduceMax => kernels::reducemax_f32(target, widths),
        Which::Softmax => kernels::softmax_f32(target, widths),
        Which::MatMul => kernels::matmul_f32(target, None, widths),
        Which::MatMulTiled => kernels::matmul_tiled_f32(target, None, widths),
        Which::MatMulMma(operands) => conv_mma::matmul_mma(target, operands, None, widths),
        Which::AveragePool => kernels::averagepool_f32(target, widths),
        Which::Erf => kernels::erf_f32(target, widths),
        Which::Tanh => kernels::tanh_f32(target, widths),
        Which::Sin => kernels::sin_f32(target, widths),
        Which::Cos => kernels::cos_f32(target, widths),
        Which::Exp => kernels::exp_f32(target, widths),
        Which::Reciprocal => kernels::reciprocal_f32(target, widths),
        Which::Softplus => kernels::softplus_f32(target, widths),
        Which::Clip => kernels::clip_f32(target, widths),
        Which::PRelu => kernels::prelu_f32(target, widths),
        Which::Equal => kernels::equal_f32(target, widths),
        Which::Where => kernels::where_f32(target, widths),
        Which::CastFF => kernels::cast_f32(target, 66, 66, widths),
        Which::CastFU => kernels::cast_f32(target, 66, 100, widths),
        Which::CastUF => kernels::cast_f32(target, 100, 66, widths),
        Which::CastUU => kernels::cast_f32(target, 100, 100, widths),
        Which::ByteTable => kernels::byte_table_f32(target, widths),
        Which::Pad => kernels::pad_f32(target, widths),
        Which::Fill => kernels::fill_f32(target, widths),
        Which::ConstList => kernels::constlist_f32(target, widths),
        Which::AddPeriodic => kernels::add_periodic_f32(target, widths),
        Which::MulPeriodic => kernels::mul_periodic_f32(target, widths),
        Which::SubPeriodic => kernels::sub_periodic_f32(target, widths),
        Which::DivPeriodic => kernels::div_periodic_f32(target, widths),
        Which::Embedding => kernels::embedding_f32(target, widths),
        Which::ReduceSum => kernels::reducesum_f32(target, widths),
        Which::LayerNorm => kernels::layernorm_f32(target, widths),
        Which::LayerNormRows => kernels::layernorm_rows_f32(target, widths),
        Which::LayerNormColumns(cols) => kernels::layernorm_columns_f32(target, cols, widths),
        Which::SoftmaxRows => kernels::softmax_rows_f32(target, widths),
        Which::SoftmaxThread => kernels::softmax_thread_f32(target, widths),
        Which::TransposeSwap => kernels::transpose_swap_f32(target, widths),
        Which::ConvDepthwise(..) | Which::ConvEdge | Which::Chain => Err(
            crate::emitter::EmitError::BadOperand("a kernel built by its own builder"),
        ),
    })
}

/// **The kernel that writes a split Conv's parts from an input stored as binary16** (the parts are `f32` sums: the input's width is the
/// kernel's one), built once a distinct split of the load: the tile's pointwise split, or the matrix unit's of the load's `operands`.
fn parts_kernel(
    card: &Arc<Card>,
    target: Target,
    built: &mut BTreeMap<String, Arc<Function>>,
    which: Which,
    operands: Option<conv_mma::ConvMmaOperands>,
    input: kernels::Stored,
) -> Result<Arc<Function>, NvidiaGraphError> {
    let widths = [input];
    let signature = format!("parts:{which:?}:{operands:?}{}", width_key(&widths));
    cached_kernel(card, built, signature, |_| match (which, operands) {
        (Which::ConvPointwiseSplit(tile, _), _) => {
            kernels::conv_pointwise_split_f32(target, tile, &widths)
        }
        (Which::ConvMmaSplit(..), Some(operands)) => {
            conv_mma::conv_mma_split(target, operands, &widths)
        }
        _ => Err(crate::emitter::EmitError::BadOperand(
            "a split's parts with no kernel",
        )),
    })
}

/// **The launches a binding runs, from the dispatches [`prepare`] wrote** (one an entry of the load's stated list, in its order): each group
/// the load took ([`Plan::groups`]) is one launch at its last member's place, written from its members' own dispatches (a chain kernel, or
/// the head Conv's kernel with the chain in its epilogue, reading every input where the member's dispatch read it and writing the last
/// member's result); a copy the plan placed is no launch; a table-driven Add, Mul, Sub or Div that is in no group runs as a chain of one step
/// (two index-table reads an element become a few integer operations). Every place is the load's plan's.
///
/// **The stored widths** (the ADR-0050 amendment of 2026-12-02): every kernel is built for the widths its operands are stored in
/// ([`stored_widths`]); a launch with an operand stored as binary16 runs a kernel built for them, cached under a key that names its widths:
/// a chain, a tail or a depthwise Conv in this binding's own cache, as before the word; a fixed kernel ([`stored_kernel`]) or a split
/// Conv's parts ([`parts_kernel`], of the load's `operands` on the matrix unit) in `stored_kernels`, the load's, so a new binding builds
/// none of those again. A launch whose operands are all `f32` runs the kernel it ran before the word, under the same key.
#[allow(clippy::too_many_lines)]
fn grouped_launches(
    card: &Arc<Card>,
    program: &GraphProgram,
    plan: &Plan,
    symbols: &Symbols,
    launches: Vec<Launch>,
    operands: Option<conv_mma::ConvMmaOperands>,
    stored_kernels: &mut BTreeMap<String, Arc<Function>>,
) -> Result<Vec<Launch>, NvidiaGraphError> {
    let refused = || NvidiaGraphError::Invalid("a group the load took");
    let target = card_target(card)?;
    let mut slots: Vec<Option<Launch>> = launches.into_iter().map(Some).collect();
    let mut built: BTreeMap<String, Arc<Function>> = BTreeMap::new();
    for group in &plan.groups {
        let mut members = Vec::with_capacity(group.members.len());
        for member in &group.members {
            members.push(
                slots
                    .get_mut(member.step)
                    .and_then(Option::take)
                    .ok_or_else(refused)?,
            );
        }
        let out = program
            .dims_with(group.shape, symbols)
            .ok_or(NvidiaGraphError::Invalid("a dimension cannot be evaluated"))?;
        // a MatMul at the head is read as the Conv of `[batches, m, 1, n]`, as the load's plan read it
        let matmul_head = group.head
            && members.first().is_some_and(|launch| {
                matches!(
                    launch.kernel,
                    Which::MatMul | Which::MatMulTiled | Which::MatMulMma(_)
                )
            });
        let out = if matmul_head {
            matmul_as_conv(&out).ok_or_else(refused)?
        } else {
            out
        };
        let forms: Vec<Option<Ew>> = members.iter().map(|member| member.ew.clone()).collect();
        let chain = group_chain(&group.members, &forms, &group.values, &out, group.head)
            .ok_or_else(refused)?;
        let total = out.iter().product::<u64>();
        // every input in memory, where its member's own dispatch read it (the head's result is a register); an input read through a
        // nearest Resize is that Resize's operand, read by its words and tables, and the Resize is no launch
        let mut reads: Vec<Operand> = Vec::with_capacity(chain.inputs.len());
        let mut input_words: Vec<[u32; 3]> = Vec::with_capacity(chain.inputs.len());
        let mut tables = Vec::new();
        let mut tabled = Vec::with_capacity(chain.inputs.len());
        for (input, words) in &chain.inputs {
            match input {
                GroupInput::Head => {}
                GroupInput::Memory { member, operand } => {
                    reads.push(
                        members
                            .get(*member)
                            .and_then(|launch| launch.reads.get(*operand))
                            .copied()
                            .ok_or_else(refused)?,
                    );
                    input_words.push(*words);
                    tabled.push(false);
                }
                GroupInput::Gathered { gather } => {
                    let resize = slots
                        .get_mut(*gather)
                        .and_then(Option::take)
                        .ok_or_else(refused)?;
                    let (Which::Gather, Some(source), [d1, d2, d3, _], 4) = (
                        resize.kernel,
                        resize.reads.first().copied(),
                        resize.words.as_slice(),
                        resize.tables.len(),
                    ) else {
                        return Err(refused());
                    };
                    reads.push(source);
                    input_words.push([*d1, *d2, *d3]);
                    tables.extend(resize.tables);
                    tabled.push(true);
                }
            }
        }
        let last_at = group
            .members
            .last()
            .map(|member| member.step)
            .ok_or_else(refused)?;
        let write = members
            .last()
            .map(|launch| launch.write)
            .ok_or_else(refused)?;
        let launch = if let Some(classes) = chain.tail {
            let mut conv = members.swap_remove(0);
            let operands = match conv.kernel {
                Which::MatMul | Which::MatMulTiled | Which::MatMulMma(_) => 2,
                _ => 3,
            };
            if conv.reads.len() != operands {
                return Err(refused());
            }
            conv.reads.extend(reads);
            conv.write = write;
            conv.function = Some(tail_kernel(
                card,
                target,
                &mut built,
                conv.kernel,
                conv_mma::ConvTail {
                    name: String::new(),
                    inputs: classes,
                    steps: chain.steps,
                },
                &stored_widths(&conv),
            )?);
            conv
        } else {
            let mut words: Vec<u32> = input_words.into_iter().flatten().collect();
            words.push(word(total)?);
            let mut launch = Launch {
                kernel: Which::Chain,
                words,
                reads,
                write,
                tables,
                total,
                shared: 0,
                ew: None,
                block: 0,
                function: None,
                scratch: None,
                parts: None,
            };
            launch.function = Some(chain_kernel(
                card,
                target,
                &mut built,
                chain.inputs.len(),
                &tabled,
                &chain.steps,
                &stored_widths(&launch),
            )?);
            launch
        };
        *slots.get_mut(last_at).ok_or_else(refused)? = Some(launch);
    }
    let mut out = Vec::with_capacity(slots.len());
    for (at, slot) in slots.into_iter().enumerate() {
        let Some(mut launch) = slot else { continue };
        if plan.elided.contains(&at) {
            continue;
        }
        if let Which::ConvDepthwise(kernel) = launch.kernel
            && launch.function.is_none()
        {
            launch.function = Some(depthwise_kernel(
                card,
                target,
                &mut built,
                kernel,
                &stored_widths(&launch),
            )?);
        }
        if matches!(launch.kernel, Which::ConvEdge) && launch.function.is_none() {
            launch.function = Some(edge_kernel(
                card,
                target,
                &mut built,
                &stored_widths(&launch),
            )?);
        }
        if matches!(
            launch.kernel,
            Which::Add | Which::Mul | Which::Sub | Which::Div
        ) && let Some(form) = launch.ew.take()
            && let [a, b] = form.operands.as_slice()
            && let [only] = form.steps.as_slice()
            && launch.reads.len() == 2
        {
            let same = launch.reads[0] == launch.reads[1] && a == b;
            let steps = [kernels::ChainStep {
                op: only.op,
                lhs: kernels::ChainSrc::In(0),
                rhs: kernels::ChainSrc::In(usize::from(!same)),
            }];
            let inputs = if same { 1 } else { 2 };
            let mut words: Vec<u32> = a.to_vec();
            if !same {
                words.extend(b);
            }
            words.push(word(launch.total)?);
            launch.reads.truncate(inputs);
            launch = Launch {
                kernel: Which::Chain,
                words,
                tables: Vec::new(),
                function: None,
                ..launch
            };
            launch.function = Some(chain_kernel(
                card,
                target,
                &mut built,
                inputs,
                &[],
                &steps,
                &stored_widths(&launch),
            )?);
        }
        // an operand stored as binary16: the kernel of its widths (a Conv with a tail, a chain and a depthwise Conv have theirs)
        let widths = stored_widths(&launch);
        if launch.function.is_none() && !widths.is_empty() {
            launch.function = Some(stored_kernel(
                card,
                target,
                stored_kernels,
                launch.kernel,
                &widths,
            )?);
        }
        if matches!(
            launch.kernel,
            Which::ConvPointwiseSplit(..) | Which::ConvMmaSplit(..)
        ) && let Some((_, _, input)) = launch.reads.first()
            && *input == kernels::Stored::F16
        {
            launch.parts = Some(parts_kernel(
                card,
                target,
                stored_kernels,
                launch.kernel,
                operands,
                *input,
            )?);
        }
        out.push(launch);
    }
    Ok(out)
}

/// Launches every dispatch of `launches` over one seat's buffer and the weights, on `stream` (or the default stream).
fn launch_all(
    kernels: &Kernels,
    launches: &[Launch],
    seat: &DeviceBuffer,
    weights: Option<&DeviceBuffer>,
    stream: Option<&Stream>,
) -> Result<(), NvidiaGraphError> {
    // `--diagnostics nvidia-skip-kernels=Name+Name` (diagnostic, wrong answers): dispatches of these kinds are not
    // launched, to read what the rest costs
    let skip = crate::diagnostics::skipped_kernels();
    for launch in launches {
        if !skip.is_empty() && skip.contains(&format!("{:?}", launch.kernel)) {
            continue;
        }
        let view_of = |(place, length): (Place, u64)| -> Result<crate::driver::DeviceView<'_>, NvidiaGraphError> {
            let (buffer, offset) = match place {
                Place::Seat(offset) => (seat, offset),
                Place::Weights(offset) => (
                    weights.ok_or(NvidiaGraphError::Invalid("weights"))?,
                    offset,
                ),
            };
            buffer
                .view(
                    usize::try_from(offset).map_err(|_| NvidiaGraphError::Invalid("offset"))?,
                    usize::try_from(length.max(4)).map_err(|_| NvidiaGraphError::Invalid("length"))?,
                )
                .map_err(|e| NvidiaGraphError::device(&e))
        };
        let reads: Vec<_> = launch
            .reads
            .iter()
            .map(|(place, length, _)| view_of((*place, *length)))
            .collect::<Result<_, _>>()?;
        let write = view_of((launch.write.0, launch.write.1))?;
        if let Which::ConvPointwiseSplit(tile, parts) = launch.kernel {
            split_pointwise(
                kernels,
                launch,
                (tile, parts),
                &reads,
                &write,
                view_of,
                stream,
            )?;
            continue;
        }
        if let Which::ConvMmaSplit(parts, split_k) = launch.kernel {
            split_mma(
                kernels,
                launch,
                (parts, split_k),
                &reads,
                &write,
                view_of,
                stream,
            )?;
            continue;
        }
        let mut args: Vec<Arg<'_>> = Vec::new();
        if matches!(launch.kernel, Which::ConvMma(..) | Which::MatMulMma(_))
            && launch.function.is_none()
        {
            return Err(NvidiaGraphError::Invalid("the matrix-unit kernel"));
        }
        if matches!(launch.kernel, Which::ConvDepthwise(..)) && launch.function.is_none() {
            return Err(NvidiaGraphError::Invalid("the depthwise kernel"));
        }
        if matches!(launch.kernel, Which::ConvEdge) && launch.function.is_none() {
            return Err(NvidiaGraphError::Invalid("the edge Conv's kernel"));
        }
        if let Which::ConvPointwise(tile) = launch.kernel
            && launch.function.is_none()
            && !kernels.conv_pointwise.iter().any(|(row, _)| *row == tile)
        {
            return Err(NvidiaGraphError::Invalid(
                "a pointwise tile the target's rule does not name",
            ));
        }
        if let Which::ConvTile3(tile) = launch.kernel
            && launch.function.is_none()
            && !kernels.conv_tile3.iter().any(|(row, _)| *row == tile)
        {
            return Err(NvidiaGraphError::Invalid(
                "a tile of the 3x3 Conv the load did not build",
            ));
        }
        let function = launch
            .function
            .as_deref()
            .unwrap_or_else(|| kernels.of(launch.kernel));
        match launch.kernel {
            Which::Conv
            | Which::ConvEdge
            | Which::ConvPointwise(_)
            | Which::ConvPointwiseSplit(..)
            | Which::ConvMmaSplit(..)
            | Which::ConvRow
            | Which::ConvDepthwise(..)
            | Which::ConvDense
            | Which::ConvDirect3
            | Which::ConvTile3(_)
            | Which::ConvMma(..) => {
                args.extend([
                    Arg::View(&reads[0]),
                    Arg::View(&reads[1]),
                    Arg::View(&reads[2]),
                    Arg::View(&write),
                ]);
                // the inputs of the elementwise tail a Conv absorbed, after the result
                args.extend(reads[3..].iter().map(Arg::View));
            }
            Which::Pool
            | Which::Relu
            | Which::Sigmoid
            | Which::ConcatCopy
            | Which::HardSigmoid
            | Which::GlobalAvgPool
            | Which::Sqrt
            | Which::Square
            | Which::ReduceMean
            | Which::ArgMax
            | Which::ReduceMax
            | Which::ReduceSum
            | Which::Softmax
            | Which::SoftmaxRows
            | Which::SoftmaxThread
            | Which::TransposeSwap
            | Which::AveragePool
            | Which::Erf
            | Which::Tanh
            | Which::Sin
            | Which::Cos
            | Which::Exp
            | Which::Reciprocal
            | Which::Softplus
            | Which::Clip
            | Which::CastFF
            | Which::CastFU
            | Which::CastUF
            | Which::CastUU => {
                args.extend([Arg::View(&reads[0]), Arg::View(&write)]);
            }
            Which::Where => {
                args.extend([
                    Arg::View(&reads[0]),
                    Arg::View(&reads[1]),
                    Arg::View(&reads[2]),
                    Arg::View(&write),
                ]);
                args.extend(launch.tables.iter().map(Arg::Ptr));
            }
            Which::MatMul => {
                args.extend([
                    Arg::View(&reads[0]),
                    Arg::View(&reads[1]),
                    Arg::View(&write),
                ]);
                // the inputs of the elementwise tail the MatMul absorbed, after the result
                args.extend(reads[2..].iter().map(Arg::View));
            }
            // the tiled kernels name the right operand first (the input tile), then the left (the weight tile)
            Which::MatMulTiled | Which::MatMulMma(_) => {
                args.extend([
                    Arg::View(&reads[1]),
                    Arg::View(&reads[0]),
                    Arg::View(&write),
                ]);
                args.extend(reads[2..].iter().map(Arg::View));
            }
            Which::BatchNorm => {
                args.extend([
                    Arg::View(&reads[0]),
                    Arg::View(&reads[1]),
                    Arg::View(&reads[2]),
                    Arg::View(&reads[3]),
                    Arg::View(&reads[4]),
                    Arg::View(&write),
                ]);
            }
            Which::ConvTranspose(_) => {
                args.extend([
                    Arg::View(&reads[0]),
                    Arg::View(&reads[1]),
                    Arg::View(&reads[2]),
                    Arg::View(&write),
                ]);
                // the inputs of the elementwise tail the ConvTranspose absorbed, after the result
                args.extend(reads[3..].iter().map(Arg::View));
            }
            Which::Gather | Which::Pad | Which::ByteTable | Which::ResizeLinear => {
                args.extend([Arg::View(&reads[0]), Arg::View(&write)]);
                args.extend(launch.tables.iter().map(Arg::Ptr));
            }
            Which::Fill => {
                args.push(Arg::View(&write));
            }
            Which::ConstList => {
                args.push(Arg::View(&write));
                args.extend(launch.tables.iter().map(Arg::Ptr));
            }
            Which::Embedding => {
                args.extend([
                    Arg::View(&reads[0]),
                    Arg::View(&reads[1]),
                    Arg::View(&write),
                ]);
            }
            Which::LayerNorm | Which::LayerNormRows | Which::LayerNormColumns(_) => {
                // without a bias the scale stands in: the kernel reads the bias only when told
                let bias = reads.get(2).unwrap_or(&reads[1]);
                args.extend([
                    Arg::View(&reads[0]),
                    Arg::View(&reads[1]),
                    Arg::View(bias),
                    Arg::View(&write),
                ]);
            }
            Which::Chain => {
                args.extend(reads.iter().map(Arg::View));
                args.push(Arg::View(&write));
                // the tables of each input read through a gather, in the inputs' order
                args.extend(launch.tables.iter().map(Arg::Ptr));
            }
            Which::AddPeriodic | Which::MulPeriodic | Which::SubPeriodic | Which::DivPeriodic => {
                args.extend([
                    Arg::View(&reads[0]),
                    Arg::View(&reads[1]),
                    Arg::View(&write),
                ]);
            }
            Which::Add | Which::Mul | Which::Sub | Which::Div | Which::PRelu | Which::Equal => {
                args.extend([
                    Arg::View(&reads[0]),
                    Arg::View(&reads[1]),
                    Arg::View(&write),
                ]);
                args.extend(launch.tables.iter().map(Arg::Ptr));
            }
        }
        args.extend(launch.words.iter().map(|w| Arg::U32(*w)));
        let mut config = kernels::launch_config(launch.total)?;
        if launch.block != 0 && launch.block != kernels::GRAPH_KERNEL_BLOCK {
            config.grid[0] = u32::try_from(launch.total / u64::from(launch.block))
                .map_err(|_| NvidiaGraphError::Invalid("grid"))?;
            config.block = [launch.block, 1, 1];
        }
        function
            .launch(config.grid, config.block, launch.shared, &args, stream)
            .map_err(|e| NvidiaGraphError::device(&e))?;
    }
    Ok(())
}

/// **A split pointwise Conv's two launches** (`Which::ConvPointwiseSplit`): the tile's split kernel writes the parts of every output to the
/// launch's scratch (`x w parts`, the Conv's words, the channels a part), then the combine (`launch.function`, which carries the epilogue,
/// or the plain one) adds them in order with the bias and the tail into the Conv's result (`parts bias out`, the tail's inputs, the words,
/// the count of parts).
fn split_pointwise<'a>(
    kernels: &Kernels,
    launch: &Launch,
    (tile, parts): (kernels::PointwiseTile, u32),
    reads: &[crate::driver::DeviceView<'a>],
    write: &crate::driver::DeviceView<'a>,
    view_of: impl Fn((Place, u64)) -> Result<crate::driver::DeviceView<'a>, NvidiaGraphError>,
    stream: Option<&Stream>,
) -> Result<(), NvidiaGraphError> {
    let function = match launch.parts.as_deref() {
        Some(parts) => parts,
        None => kernels
            .conv_pointwise_split
            .iter()
            .find(|(row, _)| *row == tile)
            .map(|(_, function)| function)
            .ok_or(NvidiaGraphError::Invalid(
                "a split tile the load did not build",
            ))?,
    };
    let scratch = view_of(
        launch
            .scratch
            .ok_or(NvidiaGraphError::Invalid("a split's parts"))?,
    )?;
    let (Some(x), Some(w), Some(bias)) = (reads.first(), reads.get(1), reads.get(2)) else {
        return Err(NvidiaGraphError::Invalid("a split's operands"));
    };
    // the words are the Conv's (`CONV_WORDS`): the channels first, the filters fourth, the outputs sixteenth
    let (Some(&channels), Some(&filters), Some(&total)) = (
        launch.words.first(),
        launch.words.get(3),
        launch.words.get(15),
    ) else {
        return Err(NvidiaGraphError::Invalid("a split's words"));
    };
    let span = u32::try_from(kernels::pointwise_split_span(
        u64::from(channels),
        u64::from(parts),
    ))
    .map_err(|_| NvidiaGraphError::Invalid("a split's span"))?;
    let (_, _, block) = tile.shape(kernels.target);
    let blocks = u64::from(parts)
        * tile.threads(kernels.target, u64::from(total), u64::from(filters))
        / u64::from(block);
    let mut args = vec![Arg::View(x), Arg::View(w), Arg::View(&scratch)];
    args.extend(launch.words.iter().map(|word| Arg::U32(*word)));
    args.push(Arg::U32(span));
    function
        .launch(
            [
                u32::try_from(blocks).map_err(|_| NvidiaGraphError::Invalid("grid"))?,
                1,
                1,
            ],
            [block, 1, 1],
            0,
            &args,
            stream,
        )
        .map_err(|e| NvidiaGraphError::device(&e))?;
    let combine = launch
        .function
        .as_deref()
        .unwrap_or(&kernels.conv_split_combine);
    let mut args = vec![Arg::View(&scratch), Arg::View(bias), Arg::View(write)];
    args.extend(reads[3..].iter().map(Arg::View));
    args.extend(launch.words.iter().map(|word| Arg::U32(*word)));
    args.push(Arg::U32(parts));
    let config = kernels::launch_config(launch.total)?;
    combine
        .launch(config.grid, config.block, 0, &args, stream)
        .map_err(|e| NvidiaGraphError::device(&e))
}

/// **A split matrix-unit Conv's two launches** (`Which::ConvMmaSplit`): the operands' split kernel writes `parts` shares of the sum, each
/// `split_k` terms long, to the launch's scratch (`x w bias parts`, the Conv's words and `split_k`; the bias is read by no instruction),
/// then the combine (`launch.function`, which carries the epilogue, or the plain one) adds them in order with the bias and the tail into
/// the Conv's result (`parts bias out`, the tail's inputs, the words, the count of shares).
fn split_mma<'a>(
    kernels: &Kernels,
    launch: &Launch,
    (parts, split_k): (u32, u32),
    reads: &[crate::driver::DeviceView<'a>],
    write: &crate::driver::DeviceView<'a>,
    view_of: impl Fn((Place, u64)) -> Result<crate::driver::DeviceView<'a>, NvidiaGraphError>,
    stream: Option<&Stream>,
) -> Result<(), NvidiaGraphError> {
    let function = match launch.parts.as_deref() {
        Some(parts) => parts,
        None => kernels
            .conv_mma_split
            .as_ref()
            .ok_or(NvidiaGraphError::Invalid("the matrix-unit split kernel"))?,
    };
    let scratch = view_of(
        launch
            .scratch
            .ok_or(NvidiaGraphError::Invalid("a split's shares"))?,
    )?;
    let (Some(x), Some(w), Some(bias)) = (reads.first(), reads.get(1), reads.get(2)) else {
        return Err(NvidiaGraphError::Invalid("a split's operands"));
    };
    // the words are the Conv's (`CONV_WORDS`): the filters fourth, the outputs sixteenth
    let (Some(&filters), Some(&total)) = (launch.words.get(3), launch.words.get(15)) else {
        return Err(NvidiaGraphError::Invalid("a split's words"));
    };
    let blocks =
        conv_mma::conv_mma_split_blocks(u64::from(total), u64::from(filters), u64::from(parts));
    let mut args = vec![
        Arg::View(x),
        Arg::View(w),
        Arg::View(bias),
        Arg::View(&scratch),
    ];
    args.extend(launch.words.iter().map(|word| Arg::U32(*word)));
    args.push(Arg::U32(split_k));
    function
        .launch(
            [
                u32::try_from(blocks).map_err(|_| NvidiaGraphError::Invalid("grid"))?,
                1,
                1,
            ],
            [conv_mma::CONV_MMA_BLOCK, 1, 1],
            0,
            &args,
            stream,
        )
        .map_err(|e| NvidiaGraphError::device(&e))?;
    let combine = launch
        .function
        .as_deref()
        .unwrap_or(&kernels.conv_split_combine);
    let mut args = vec![Arg::View(&scratch), Arg::View(bias), Arg::View(write)];
    args.extend(reads[3..].iter().map(Arg::View));
    args.extend(launch.words.iter().map(|word| Arg::U32(*word)));
    args.push(Arg::U32(parts));
    let config = kernels::launch_config(launch.total)?;
    combine
        .launch(config.grid, config.block, 0, &args, stream)
        .map_err(|e| NvidiaGraphError::device(&e))
}

struct Load {
    dev: ModelDevice,
    security: SecurityEnvelope,
    incarnation: u64,
    workspace: u64,
    model: Option<u64>,
    program: Arc<GraphProgram>,
    plan: Arc<Plan>,
    seats: u32,
    max_requests: u32,
    /// The operands the matrix unit multiplies (a one-group Conv's and a MatMul's), each `None` for the exact `f32` kernels (the plan's
    /// activation role, set between the begin and the first chunk).
    operands: GraphOperands,
    /// How the plan stores the arena's float values (the activation roles' storage word, ADR-0050 amendment of 2026-12-02, and the Conv
    /// it starts at, the amendment of 2026-12-04): `f32` from the begin, binary16 where the precision plan asks for it, and then the
    /// load's plan is the half one ([`set_precision_plan`]).
    storage: ArenaStorage,
    /// The device bytes charged to the card's graph account for this load's own seats' buffers; the weights span is
    /// charged once, in [`Span`], to the load that allocated it.
    charge: u64,
    ledger: LeafLedger,
    /// The weights span this load holds a reference on, in [`Graphs::spans`] (none for a graph with no weights).
    span: Option<u64>,
    /// The manifest's span root hash: what `share_graph_weights` compares (ABI 39).
    root: Option<ContentHash>,
    /// Whether a chunk was written (ABI 39: a load that wrote cannot share).
    written: bool,
    /// Whether the load took a reference on another load's span (ABI 39): its leaves count as verified.
    shared: bool,
    sealed: bool,
    run: Option<Run>,
    running: Option<u32>,
    /// The calls of this load in flight (group 47), each holding its own seats until it is collected.
    tickets: Vec<GraphTicket>,
    fenced: bool,
    model_released: bool,
    workspace_released: bool,
}

/// One weights span on the card, held by one or more loads of one graph file (ABI 39).
struct Span {
    buffer: DeviceBuffer,
    /// The device bytes charged to the card's graph account for it, at the card's granule; refunded with the last holder.
    charge: u64,
    holders: u32,
}

#[derive(Default)]
struct Graphs {
    next: u64,
    loads: BTreeMap<u64, Load>,
    workspaces: BTreeMap<u64, u64>,
    models: BTreeMap<u64, u64>,
    spans: BTreeMap<u64, Span>,
}

impl Graphs {
    fn raw(&mut self) -> u64 {
        self.next += 1;
        HANDLE_TAG | self.next
    }

    /// Gives one reference on a span back. The span is freed and its charge refunded with the last holder, in any
    /// order. A fenced holder (a request of it did not complete, so a kernel may still read the span) keeps its
    /// reference for good: the memory stays held and charged, as it did before sharing.
    fn release_span(&mut self, id: u64, fenced: bool) {
        if fenced {
            return;
        }
        if let Some(span) = self.spans.get_mut(&id) {
            span.holders = span.holders.saturating_sub(1);
            if span.holders == 0
                && let Some(span) = self.spans.remove(&id)
            {
                refund(span.buffer.card(), span.charge);
            }
        }
    }
}

/// **The card's graph class account** (ADR-0069 step 2a): every graph load on the card charges its weights span and its
/// seats' buffers to it, with no cap of its own.
fn class_account(
    card: &Arc<Card>,
) -> Result<&tenta_cache::device_ledger::Account, NvidiaGraphError> {
    card.graph_account(NVIDIA_GRAPH_ACCOUNT_UNCAPPED)
        .ok_or(NvidiaGraphError::Busy(
            "the card's graph class account could not be opened",
        ))
}

/// **The device bytes a graph load asks of the card**: one buffer a seat and the weights span, each already at the card's granule. A load
/// the card could never hold is refused for good (the ADR-0047 amendment of 2026-12-01): past the card's whole memory less the driver's
/// headroom no wait frees room, so it is `UNSUPPORTED`, where a demand only past what is free now is the account's ordinary `BUSY`.
fn load_demand(
    seat_charge: u64,
    seats: u32,
    span_charge: u64,
    card_total: u64,
) -> Result<u64, NvidiaGraphError> {
    seat_charge
        .checked_mul(u64::from(seats))
        .and_then(|seats| seats.checked_add(span_charge))
        .filter(|demand| *demand <= card_total.saturating_sub(super::placement::DRIVER_HEADROOM))
        .ok_or(NvidiaGraphError::Unsupported(
            "the card's memory can never hold this load",
        ))
}

/// **A load's seats charged anew** (a precision plan's storage word plans them again): the `held` bytes `account` maps for them become
/// `wanted`, the difference asked of the account first where the new plan is the larger, given back where it is the smaller. Answers the
/// charge now held: `wanted`, or more where the account rounded the difference it granted up to its granule (what the release gives
/// back is what was mapped). A refused request changes nothing.
///
/// # Errors
/// `BUSY` when the account cannot grant the difference.
fn recharge(
    account: &tenta_cache::device_ledger::Account,
    held: u64,
    wanted: u64,
) -> Result<u64, NvidiaGraphError> {
    if wanted > held {
        let grant = account
            .request(wanted - held)
            .map_err(|_| NvidiaGraphError::Busy("the graph class is held by other loads"))?;
        let granted = grant.bytes();
        account.mapped(grant);
        Ok(held.saturating_add(granted))
    } else {
        if held > wanted {
            account.unmapped(held - wanted);
        }
        Ok(wanted)
    }
}

/// Gives `charge` bytes of the card's graph class account back.
fn refund(card: &Arc<Card>, charge: u64) {
    if charge > 0
        && let Ok(account) = class_account(card)
    {
        account.unmapped(charge);
    }
}

fn state() -> &'static Mutex<Graphs> {
    static STATE: OnceLock<Mutex<Graphs>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(Graphs::default()))
}

fn graphs() -> MutexGuard<'static, Graphs> {
    state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Forgets every record of the graph group; the records are dropped after the lock is given back.
#[cfg(test)]
pub(crate) fn reset() {
    let held = std::mem::take(&mut *graphs());
    drop(held);
}

// ---- the words --------------------------------------------------------------------------------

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

/// Per weight value, its byte offset in the span, from the manifest tensor its binding names.
fn weight_offsets(
    head: &OnnxGraphHead,
    manifest: &ExecutionManifest,
) -> Result<Vec<u64>, NvidiaGraphError> {
    let mut offsets = vec![0_u64; usize::try_from(head.weight_count).unwrap_or(0)];
    for binding in &head.bindings {
        let weight = binding
            .value
            .checked_sub(head.input_count)
            .and_then(|w| usize::try_from(w).ok())
            .ok_or(NvidiaGraphError::Invalid("binding"))?;
        let tensor = usize::try_from(binding.tensor)
            .ok()
            .and_then(|t| manifest.tensors.get(t))
            .ok_or(NvidiaGraphError::Invalid("binding"))?;
        *offsets
            .get_mut(weight)
            .ok_or(NvidiaGraphError::Invalid("binding"))? = tensor.offset;
    }
    Ok(offsets)
}

fn admit_context(
    dev: &ModelDevice,
    context: &ModelLoadContextRepr,
    function: GroupFunction,
) -> Result<(), NvidiaGraphError> {
    super::model_tables::admitted(function)
        .map_err(|refusal| NvidiaGraphError::backend(&refusal))?;
    crate::plugin::reason::set_current(dev.raw);
    context
        .admit(function)
        .map_err(|_| NvidiaGraphError::Invalid("ModelLoadContextRepr"))?;
    if context.security != dev.security || context.device_incarnation != dev.generation {
        return Err(NvidiaGraphError::Denied);
    }
    Ok(())
}

/// `begin_graph_load`: the head admitted, the plan made and the weights span allocated.
///
/// # Errors
/// A malformed call, a profile or graph this backend does not run, a class or card that cannot hold the load.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn begin(
    dev: &ModelDevice,
    context: &ModelLoadContextRepr,
    artifact_hash: &ContentHashRepr,
    artifact_bytes: &[u8],
    load: &GraphLoadRepr,
    inputs: &[GraphPortRepr],
    outputs: &[GraphPortRepr],
) -> Result<GraphLoadAnswerRepr, NvidiaGraphError> {
    admit_context(dev, context, GroupFunction::BeginGraphLoad)?;
    // a card of a profile the backend has no kernels for is refused before any charge or weight
    card_target(&dev.card)?;
    if load.struct_size != std::mem::size_of::<GraphLoadRepr>()
        || load.reserved != 0
        || !(1..=GRAPH_MAX_SEATS).contains(&load.seats)
        || !(1..=GRAPH_MAX_REQUESTS).contains(&load.max_requests)
        || inputs.iter().chain(outputs).any(|port| {
            port.struct_size != std::mem::size_of::<GraphPortRepr>() || port.reserved != 0
        })
    {
        return Err(NvidiaGraphError::Invalid("graph load"));
    }
    let version =
        graph_profile_version(&load.profile).ok_or(NvidiaGraphError::Unsupported("profile"))?;
    let (descriptor, own) = profile_of(version)?;
    if load.profile != own {
        return Err(NvidiaGraphError::Unsupported("profile"));
    }
    let identity = hash_repr(
        &onnx_graph_identity(artifact_bytes).map_err(|_| NvidiaGraphError::Invalid("identity"))?,
    )?;
    if *artifact_hash != identity
        || load.source_artifact_hash != identity
        || load.source_artifact_length != artifact_bytes.len() as u64
    {
        return Err(NvidiaGraphError::Invalid("artifact identity"));
    }
    let signature = graph_signature_hash(inputs, outputs);
    if signature != load.signature_hash
        || graph_snapshot_hash(&identity, load.source_artifact_length, &own, &signature)
            != load.snapshot_hash
    {
        return Err(NvidiaGraphError::Invalid("snapshot"));
    }
    let (head, _) =
        decode_onnx_graph_head(artifact_bytes, &descriptor, &OnnxGraphParseLimits::FIXED)
            .map_err(|_| NvidiaGraphError::Invalid("parse"))?;
    let head_inputs: Vec<GraphPortRepr> = head.inputs.iter().map(port_repr).collect();
    let head_outputs: Vec<GraphPortRepr> =
        head.outputs.iter().map(|(row, _)| port_repr(row)).collect();
    if hash_repr(&head.signature)? != signature
        || graph_signature_hash(&head_inputs, &head_outputs) != signature
    {
        return Err(NvidiaGraphError::Invalid("signature"));
    }
    let admitted = admit(
        version,
        &head,
        &backend_realizations(NVIDIA_GRAPH_BACKEND_ID),
        load.max_requests,
    )
    .map_err(NvidiaGraphError::Admission)?;
    // a port of bytes runs folded: the dispatches read the port as the `f32` its table holds
    let fold = fold_byte_ports(&admitted).map_err(NvidiaGraphError::Admission)?;
    let program = fold.program;
    let manifest = ExecutionManifest::decode(&head.manifest)
        .map_err(|_| NvidiaGraphError::Invalid("manifest"))?;
    let ledger =
        LeafLedger::of_span(&manifest, 0).map_err(|_| NvidiaGraphError::Invalid("manifest"))?;
    let root = manifest
        .spans
        .iter()
        .find(|span| span.ordinal == 0)
        .map(|span| span.hash.clone());
    let offsets = weight_offsets(&head, &manifest)?;
    // the arena's values stored as `f32` until a precision plan names the storage word
    let plan = plan_of(
        &program,
        &fold.ports,
        offsets,
        Rules::ALL,
        card_target(&dev.card)?,
        kernels::Stored::F32,
    )?;
    // memory, charged before it is taken: the span and one buffer a seat, each at the card's granule
    let span = ledger.span_length();
    let span_charge = if span == 0 {
        0
    } else {
        round_up(span, GRANULE).unwrap_or(u64::MAX)
    };
    let seat_charge = round_up(plan.seat_bytes, GRANULE).unwrap_or(u64::MAX);
    let demand = load_demand(
        seat_charge,
        load.seats,
        span_charge,
        dev.card.info().total_memory,
    )?;
    // a load past what the card has free now waits for room: the ordinary `BUSY`, before a byte of it is allocated
    if dev
        .card
        .measured_free_memory()
        .is_ok_and(|free| demand > free)
    {
        return Err(NvidiaGraphError::Busy(
            "the card has not this load's room free now",
        ));
    }
    let mut state = graphs();
    let account = class_account(&dev.card)?;
    let grant = account
        .request(demand)
        .map_err(|_| NvidiaGraphError::Busy("the graph class is held by other loads"))?;
    let weights = if span == 0 {
        None
    } else {
        let allocated = usize::try_from(span)
            .map_err(|_| NvidiaGraphError::Invalid("span"))
            .and_then(|span| {
                dev.card
                    .alloc(span)
                    .map_err(|_| NvidiaGraphError::Busy("the weights span could not be allocated"))
            });
        match allocated {
            Ok(buffer) => Some(buffer),
            Err(error) => {
                account.cancelled(grant);
                return Err(error);
            }
        }
    };
    // the seats are charged what the account mapped less the span's charge (the grant is rounded up to the account's granule), so
    // the span's refund and the seats' together give back the whole grant
    let seats_charge = grant.bytes().saturating_sub(span_charge);
    account.mapped(grant);
    let raw = state.raw();
    let workspace = state.raw();
    state.workspaces.insert(workspace, raw);
    let span_id = match weights {
        Some(buffer) => {
            let id = state.raw();
            state.spans.insert(
                id,
                Span {
                    buffer,
                    charge: span_charge,
                    holders: 1,
                },
            );
            Some(id)
        }
        None => None,
    };
    state.loads.insert(
        raw,
        Load {
            dev: dev.clone(),
            security: context.security,
            incarnation: context.device_incarnation,
            workspace,
            model: None,
            program: Arc::new(program),
            plan: Arc::new(plan),
            seats: load.seats,
            max_requests: load.max_requests,
            operands: GraphOperands {
                conv: DEFAULT_CONV_OPERANDS,
                matmul: None,
            },
            storage: kernels::Stored::F32.into(),
            charge: seats_charge,
            ledger,
            span: span_id,
            root,
            written: false,
            shared: false,
            sealed: false,
            run: None,
            running: None,
            tickets: Vec::new(),
            fenced: false,
            model_released: false,
            workspace_released: false,
        },
    );
    Ok(GraphLoadAnswerRepr {
        struct_size: std::mem::size_of::<GraphLoadAnswerRepr>(),
        load: ModelLoadHandle::new(raw, dev.generation),
        workspace: WorkspaceHandle::new(workspace, dev.generation),
        arena_bytes_per_seat: seat_charge,
        reserved: 0,
    })
}

fn chunk_hash_of(repr: &ContentHashRepr) -> Result<ContentHash, NvidiaGraphError> {
    let name = repr
        .schema_name
        .get(..repr.schema_name_len as usize)
        .and_then(|n| std::str::from_utf8(n).ok())
        .ok_or(NvidiaGraphError::Invalid("chunk hash"))?;
    Ok(ContentHash::new(
        SchemaId::new(name, repr.schema_version)
            .map_err(|_| NvidiaGraphError::Invalid("chunk hash"))?,
        repr.digest,
    ))
}

fn load_of<'a>(
    state: &'a mut Graphs,
    raw: u64,
    context: &ModelLoadContextRepr,
    generation: u64,
    handle_generation: u64,
    function: GroupFunction,
) -> Result<&'a mut Load, NvidiaGraphError> {
    super::model_tables::admitted(function)
        .map_err(|refusal| NvidiaGraphError::backend(&refusal))?;
    context
        .admit(function)
        .map_err(|_| NvidiaGraphError::Invalid("ModelLoadContextRepr"))?;
    let record = state
        .loads
        .get_mut(&raw)
        .ok_or(NvidiaGraphError::Invalid("handle"))?;
    crate::plugin::reason::set_current(record.dev.raw);
    if handle_generation != generation
        || record.dev.generation != generation
        || record.security != context.security
        || record.incarnation != context.device_incarnation
    {
        return Err(NvidiaGraphError::Denied);
    }
    Ok(record)
}

/// `write_model_chunk` for a graph load: component 0 only, at most 16 MiB, verified leaf by leaf before a byte
/// reaches the card.
///
/// # Errors
/// A component past 0, a range off the leaves, a rewrite, a bad hash; a sealed load.
pub(crate) fn write_chunk(
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
    component: u32,
    offset: u64,
    bytes: &[u8],
    hash: &ContentHashRepr,
) -> Result<(), NvidiaGraphError> {
    let mut state = graphs();
    let generation = load.generation();
    let record = load_of(
        &mut state,
        load.0.raw,
        context,
        generation,
        generation,
        GroupFunction::WriteModelChunk,
    )?;
    if record.sealed {
        return Err(NvidiaGraphError::Invalid("the load is sealed"));
    }
    if component != 0 {
        return Err(NvidiaGraphError::Invalid(
            "an onnx-graph load has only component 0",
        ));
    }
    if bytes.len() as u64 > ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES {
        return Err(NvidiaGraphError::Invalid("chunk past 16 MiB"));
    }
    let range = record
        .ledger
        .locate(offset, bytes.len() as u64)
        .map_err(NvidiaGraphError::Leaf)?;
    let chunk_hash = chunk_hash_of(hash)?;
    record
        .ledger
        .verify(range, bytes, &chunk_hash)
        .map_err(NvidiaGraphError::Leaf)?;
    let start = usize::try_from(offset).map_err(|_| NvidiaGraphError::Invalid("offset"))?;
    let (span, shared) = (record.span, record.shared);
    let span = span.ok_or(NvidiaGraphError::Invalid(
        "a write to a load with no weights",
    ))?;
    // A load that shares another's span has its chunk verified above and not written: a running kernel never sees
    // the bytes of a span it reads rewritten.
    if !shared {
        let weights = &state
            .spans
            .get(&span)
            .ok_or(NvidiaGraphError::Invalid(
                "a write to a load with no weights",
            ))?
            .buffer;
        weights
            .view(start, bytes.len())
            .and_then(|view| view.write(bytes))
            .map_err(|_| NvidiaGraphError::Invalid("range"))?;
    }
    if let Some(record) = state.loads.get_mut(&load.0.raw) {
        record.ledger.mark(range);
        record.written = true;
    }
    Ok(())
}

/// `set_precision_plan` for a graph load (ABI 22, group 24): the activation roles name the format a one-group Conv multiplies
/// its operands in (`f16` on the matrix unit, or `f32` for the exact kernels), as a whole-input encoder's name its products' format,
/// and the width the arena's float values are stored in (the storage word, ADR-0050 amendment of 2026-12-02). A storage other than the
/// load's plans the load again ([`plan_of`]) with every float arena value stored as binary16 or as `f32`; its seats are allocated at the
/// seal from that plan, and the load's charge on the card's graph account becomes that plan's seats ([`recharge`]: a larger plan asks
/// the account for the rest first, a smaller one gives its surplus back), so the release refunds exactly what was charged. Between the
/// begin and the first chunk. `Ok(Err(why))` is a required entry not computed, with nothing changed.
///
/// **The admission comes first** (the ABI's order: the begin, then the plan): the begin admits and charges the `f32` arena, which is the
/// larger, before the plan can name the half storage. A half load that would fit the card but whose `f32` demand does not is refused at
/// the begin (`BUSY` or `UNSUPPORTED`). **The answer carries the arena a seat takes under the plan** (ABI 69, ADR-0013 amendment of
/// 2026-12-02 on the graph arena after the plan): the seat charge of the plan the load now holds, the begin's `arena_bytes_per_seat`
/// where the storage did not change, so the host charges its own account by the plan's figure, as the card's account is.
///
/// # Errors
/// A foreign handle or context; a load that has written, or is sealed; a stored width the planner refuses
/// ([`GraphRefusal::StoredWidth`], [`plan_graph_list`]); a plan past the charge the account cannot grant (`BUSY`).
pub(crate) fn set_precision_plan(
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Result<
    Result<(Vec<tenta_device::plugin::repr::PrecisionRoleRepr>, u64), String>,
    NvidiaGraphError,
> {
    let mut state = graphs();
    let generation = load.generation();
    let record = load_of(
        &mut state,
        load.0.raw,
        context,
        generation,
        generation,
        GroupFunction::SetPrecisionPlan,
    )?;
    if record.sealed || record.written {
        return Err(NvidiaGraphError::Invalid("precision plan after write"));
    }
    let super::precision::ResolvedGraph {
        operands,
        matmuls,
        storage,
        half_from,
        answers,
    } = match super::precision::resolve_graph(plan) {
        Ok(resolved) => resolved,
        Err(why) => return Ok(Err(why)),
    };
    let storage = ArenaStorage {
        width: storage,
        from_conv: half_from,
    };
    if storage != record.storage {
        let planned = plan_of(
            &record.program,
            &record
                .plan
                .bytes
                .iter()
                .map(|byte| byte.fold.clone())
                .collect::<Vec<_>>(),
            record.plan.weight_offsets.clone(),
            Rules::ALL,
            card_target(&record.dev.card)?,
            storage,
        )?;
        // the seats were charged at the begin: the charge becomes the new plan's seats, the rest asked of the card's account
        // first or the surplus given back
        let seat_charge = round_up(planned.seat_bytes, GRANULE).unwrap_or(u64::MAX);
        let charge = seat_charge
            .checked_mul(u64::from(record.seats))
            .ok_or(NvidiaGraphError::Unsupported("seat size"))?;
        record.charge = recharge(class_account(&record.dev.card)?, record.charge, charge)?;
        record.plan = Arc::new(planned);
        record.storage = storage;
    }
    record.operands = GraphOperands {
        conv: operands,
        matmul: matmuls,
    };
    // the arena a seat takes under the plan, as the begin answered its own: the seat's charge at the card's granule
    let arena = round_up(record.plan.seat_bytes, GRANULE).unwrap_or(u64::MAX);
    Ok(Ok((answers, arena)))
}

/// `share_graph_weights` (ABI 39): the load, which has written nothing, takes a reference on the weights span of a
/// sealed graph model of the same card and drops the span it allocated at its begin. The span root hashes of the
/// two manifests must be equal; every leaf then counts as verified, and a chunk written anyway is verified and not
/// written.
///
/// # Errors
/// `weights-not-graph` (a model that is no graph's, or one released or unsealed), `weights-other-device` (another
/// card or envelope), `weights-empty` (a span of no bytes), `weights-differ` (another span root hash),
/// `weights-after-write` (a chunk was written, or the load already shares): all `INVALID`, with no effect.
pub(crate) fn share_weights(
    load: ModelLoadHandle,
    from: ModelHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), NvidiaGraphError> {
    let mut state = graphs();
    let generation = load.generation();
    if from.generation() != generation {
        return Err(NvidiaGraphError::Denied);
    }
    // The source first, by value: the target is borrowed mutably next.
    let source_raw = *state
        .models
        .get(&from.0.raw)
        .ok_or(NvidiaGraphError::Invalid("weights-not-graph"))?;
    let (source_span, source_root, source_card) = {
        let source = state
            .loads
            .get(&source_raw)
            .ok_or(NvidiaGraphError::Invalid("weights-not-graph"))?;
        if source.dev.generation != generation
            || source.security != context.security
            || source.incarnation != context.device_incarnation
        {
            return Err(NvidiaGraphError::Invalid("weights-other-device"));
        }
        if !source.sealed || source.model_released || source.fenced {
            return Err(NvidiaGraphError::Invalid("weights-not-graph"));
        }
        (
            source
                .span
                .ok_or(NvidiaGraphError::Invalid("weights-empty"))?,
            source.root.clone(),
            Arc::clone(&source.dev.card),
        )
    };
    let record = load_of(
        &mut state,
        load.0.raw,
        context,
        generation,
        generation,
        GroupFunction::ShareGraphWeights,
    )?;
    if record.sealed || record.written || record.shared {
        return Err(NvidiaGraphError::Invalid("weights-after-write"));
    }
    if !Arc::ptr_eq(&record.dev.card, &source_card) {
        return Err(NvidiaGraphError::Invalid("weights-other-device"));
    }
    let own = record
        .span
        .ok_or(NvidiaGraphError::Invalid("weights-empty"))?;
    if source_root.is_none() || record.root != source_root {
        return Err(NvidiaGraphError::Invalid("weights-differ"));
    }
    if own == source_span {
        return Err(NvidiaGraphError::Invalid("weights-after-write"));
    }
    record.span = Some(source_span);
    record.shared = true;
    if let Some(span) = state.spans.get_mut(&source_span) {
        span.holders = span.holders.saturating_add(1);
    }
    // The allocation this load made at its begin goes back: it was never written.
    state.release_span(own, false);
    Ok(())
}

/// `seal_model` for a graph load: every leaf verified, then the run state (fallible: `BUSY`).
///
/// # Errors
/// An unverified leaf; `BUSY` when the card cannot give the run state.
pub(crate) fn seal(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<ModelHandle, NvidiaGraphError> {
    let generation = load.generation();
    let (card, seats, seat_bytes, operands, program, plan, weights) = {
        let mut state = graphs();
        let record = load_of(
            &mut state,
            load.0.raw,
            context,
            generation,
            generation,
            GroupFunction::SealModel,
        )?;
        if record.workspace != workspace.0.raw || workspace.generation() != generation {
            return Err(NvidiaGraphError::Denied);
        }
        if record.sealed {
            return Err(NvidiaGraphError::Invalid("already sealed"));
        }
        if !record.shared && !record.ledger.is_complete() {
            return Err(NvidiaGraphError::Invalid("a weight leaf was not written"));
        }
        let (program, plan, span) = (
            Arc::clone(&record.program),
            Arc::clone(&record.plan),
            record.span,
        );
        (
            Arc::clone(&record.dev.card),
            record.seats,
            record.plan.seat_bytes,
            record.operands,
            program,
            plan,
            // the span is whole at the seal: the load's own leaves written, or a sealed load's it shares
            span.and_then(|span| state.spans.get(&span))
                .and_then(|span| span.buffer.alias(0, span.buffer.len()).ok()),
        )
    };
    let target = card_target(&card)?;
    let run = Run {
        kernels: Kernels::build(&card, target, operands)?,
        seats: (0..seats)
            .map(|_| {
                let bytes =
                    usize::try_from(seat_bytes).map_err(|_| NvidiaGraphError::Invalid("seat"))?;
                card.alloc(bytes).map_err(|_| {
                    NvidiaGraphError::Busy("the card could not give the load its seats")
                })
            })
            .collect::<Result<_, _>>()?,
        streams: (0..seats)
            .map(|_| {
                card.create_stream(crate::driver::StreamKind::blocking())
                    .map_err(|e| NvidiaGraphError::device(&e))
            })
            .collect::<Result<_, _>>()?,
        byte_tables: byte_tables(&card, &program, &plan, weights.as_ref())?,
        prepared: None,
        held: Vec::new(),
        retired: Vec::new(),
        stored_kernels: BTreeMap::new(),
    };
    let mut state = graphs();
    let model = state.raw();
    let record = state
        .loads
        .get_mut(&load.0.raw)
        .ok_or(NvidiaGraphError::Invalid("handle"))?;
    record.run = Some(run);
    record.sealed = true;
    record.model = Some(model);
    state.models.insert(model, load.0.raw);
    Ok(ModelHandle::new(model, generation))
}

/// `abort_model_load` for a graph load: the weights span released and the charge refunded.
///
/// # Errors
/// A foreign or sealed load.
pub(crate) fn abort(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), NvidiaGraphError> {
    let mut state = graphs();
    let generation = load.generation();
    let record = load_of(
        &mut state,
        load.0.raw,
        context,
        generation,
        generation,
        GroupFunction::AbortModelLoad,
    )?;
    if record.workspace != workspace.0.raw {
        return Err(NvidiaGraphError::Denied);
    }
    if record.sealed {
        return Err(NvidiaGraphError::Invalid(
            "a sealed load is released, not aborted",
        ));
    }
    if let Some(record) = state.loads.remove(&load.0.raw) {
        refund(&record.dev.card, record.charge);
        state.workspaces.remove(&record.workspace);
        if let Some(span) = record.span {
            state.release_span(span, false);
        }
    }
    Ok(())
}

fn retire(state: &mut Graphs, raw: u64) {
    let done = state
        .loads
        .get(&raw)
        .is_some_and(|record| record.model_released && record.workspace_released);
    if done && let Some(record) = state.loads.remove(&raw) {
        state.workspaces.remove(&record.workspace);
        if let Some(model) = record.model {
            state.models.remove(&model);
        }
    }
}

/// `release_model` on a graph model: `BUSY` while a run holds the load; otherwise the weights span is released and
/// its charge refunded, unless the load is fenced.
///
/// # Errors
/// `BUSY`, a foreign handle, a second release.
pub(crate) fn release_model(
    model: ModelHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), NvidiaGraphError> {
    let mut state = graphs();
    let raw = *state
        .models
        .get(&model.0.raw)
        .ok_or(NvidiaGraphError::Invalid("model handle"))?;
    let generation = model.generation();
    let record = load_of(
        &mut state,
        raw,
        context,
        generation,
        generation,
        GroupFunction::ReleaseModel,
    )?;
    if record.model_released {
        return Err(NvidiaGraphError::AlreadyReleased);
    }
    if record.running.is_some() || !record.tickets.is_empty() {
        return Err(NvidiaGraphError::Busy("a run holds the load"));
    }
    record.model_released = true;
    let (span, fenced) = (record.span.take(), record.fenced);
    if let Some(span) = span {
        state.release_span(span, fenced);
    }
    retire(&mut state, raw);
    Ok(())
}

/// `release_workspace` on a graph workspace: `BUSY` while a run holds the load; otherwise the seats are released and
/// their charge refunded, unless the load is fenced.
///
/// # Errors
/// `BUSY`, a foreign handle, a second release, an unsealed load (it is aborted instead).
pub(crate) fn release_workspace(
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), NvidiaGraphError> {
    let mut state = graphs();
    let raw = *state
        .workspaces
        .get(&workspace.0.raw)
        .ok_or(NvidiaGraphError::Invalid("workspace handle"))?;
    let generation = workspace.generation();
    let record = load_of(
        &mut state,
        raw,
        context,
        generation,
        generation,
        GroupFunction::ReleaseWorkspace,
    )?;
    if record.workspace_released {
        return Err(NvidiaGraphError::AlreadyReleased);
    }
    if !record.sealed {
        return Err(NvidiaGraphError::Invalid(
            "an unsealed load is aborted, not released",
        ));
    }
    if record.running.is_some() || !record.tickets.is_empty() {
        return Err(NvidiaGraphError::Busy("a run holds the load"));
    }
    record.workspace_released = true;
    if record.fenced {
        // the device may still run on a fenced load's seats and graphs (a call that did not complete): they are kept for
        // the process's life, as a fenced load's span is, and nothing is refunded
        std::mem::forget(record.run.take());
    } else {
        record.run = None;
    }
    // the seats' charge is the load's plan's (the begin's, or the precision plan's when it planned the load again)
    let refund = if record.fenced { 0 } else { record.charge };
    record.charge -= refund;
    let card = Arc::clone(&record.dev.card);
    self::refund(&card, refund);
    retire(&mut state, raw);
    Ok(())
}

// ---- a run --------------------------------------------------------------------------------------

/// A claimed seat: the load's run state, out of the record for the duration of the call.
pub(crate) struct NvidiaGraphClaim {
    load: u64,
    slot: u32,
    program: Arc<GraphProgram>,
    plan: Arc<Plan>,
    weights: Option<DeviceBuffer>,
    max_requests: u32,
    operands: GraphOperands,
    run: Option<Run>,
    in_flight: bool,
}

impl NvidiaGraphClaim {
    /// The most requests one call carries.
    #[must_use]
    pub(crate) const fn max_requests(&self) -> u32 {
        self.max_requests
    }
}

/// Whether `workspace` is a graph workspace.
#[must_use]
pub(crate) fn is_workspace(workspace: WorkspaceHandle) -> bool {
    is_graph_handle(workspace.0.raw)
}

/// Takes the seat a `run_graph` names.
///
/// # Errors
/// A foreign seat, a load that is not runnable, a load another run holds.
pub(crate) fn claim(seat: &SeatContextRepr) -> Result<NvidiaGraphClaim, NvidiaGraphError> {
    claim_for(seat, GroupFunction::RunGraph)
}

/// Takes the seat a `run_graph`, an `enqueue_graph` or a `collect_graph` names: the load's run state, out of its record until
/// [`unclaim`]. A run of a load with a call in flight is `BUSY`; group 47's words admit their tickets themselves.
///
/// # Errors
/// As [`claim`].
pub(crate) fn claim_for(
    seat: &SeatContextRepr,
    function: GroupFunction,
) -> Result<NvidiaGraphClaim, NvidiaGraphError> {
    super::model_tables::admitted(function)
        .map_err(|refusal| NvidiaGraphError::backend(&refusal))?;
    let mut guard = graphs();
    let state = &mut *guard;
    let raw = *state
        .workspaces
        .get(&seat.workspace.0.raw)
        .ok_or(NvidiaGraphError::Invalid("workspace"))?;
    let record = state
        .loads
        .get_mut(&raw)
        .ok_or(NvidiaGraphError::Invalid("workspace"))?;
    crate::plugin::reason::set_current(record.dev.raw);
    if seat.workspace.generation() != record.dev.generation
        || seat.model.generation() != record.dev.generation
        || record.model != Some(seat.model.0.raw)
        || record.security != seat.security
        || record.incarnation != seat.device_incarnation
    {
        return Err(NvidiaGraphError::Denied);
    }
    if !record.sealed || record.model_released || record.workspace_released {
        return Err(NvidiaGraphError::Invalid("the load is not runnable"));
    }
    if record.fenced {
        return Err(NvidiaGraphError::Device(
            "a request of this load did not complete; the load is fenced".to_owned(),
        ));
    }
    if seat.slot >= record.seats {
        return Err(NvidiaGraphError::Invalid("slot past the seats"));
    }
    if function == GroupFunction::RunGraph && !record.tickets.is_empty() {
        return Err(NvidiaGraphError::Busy("a call in flight holds the load"));
    }
    let run = record
        .run
        .take()
        .ok_or(NvidiaGraphError::Busy("a run holds the load"))?;
    record.running = Some(seat.slot);
    Ok(NvidiaGraphClaim {
        load: raw,
        slot: seat.slot,
        program: Arc::clone(&record.program),
        plan: Arc::clone(&record.plan),
        // the weights stay owned by the record; the run reads them through a one-byte-aliased handle of the same span
        weights: record
            .span
            .and_then(|span| state.spans.get(&span))
            .and_then(|span| span.buffer.alias(0, span.buffer.len()).ok()),
        max_requests: record.max_requests,
        operands: record.operands,
        run: Some(run),
        in_flight: false,
    })
}

/// Gives a claimed seat back. A claim whose batch was committed and not proven complete fences the load.
pub(crate) fn unclaim(mut claim: NvidiaGraphClaim) {
    if let Some(record) = graphs().loads.get_mut(&claim.load) {
        record.running = None;
        if claim.in_flight || claim.run.is_none() {
            record.fenced = true;
            // a fenced load's calls can never be collected: their tickets go, so its release is not held and the backend's
            // two calls in flight are not taken forever
            record.tickets.clear();
        }
        record.run = claim.run.take();
    }
}

/// One request's borrowed tensors, as the FFI layer lends them.
pub(crate) struct NvidiaRequestIo<'a> {
    pub(crate) inputs: Vec<(GraphTensorRepr, &'a [u8])>,
    pub(crate) outputs: Vec<(GraphOutputRepr, &'a mut [u8])>,
}

/// What a request answered per output: `(rank, shape, written)`.
pub(crate) type NvidiaOutputAnswer = (u32, [u64; 8], u64);

/// **Runs every request of a call on a claimed seat** (ADR-0045, contract 5.6): every request is checked before
/// any is run, then each runs.
///
/// # Errors
/// `INVALID` for a request that is refused; `DEVICE_LOST` for one that did not complete.
pub(crate) fn run(
    claim: &mut NvidiaGraphClaim,
    requests: &mut [&mut NvidiaRequestIo<'_>],
) -> Result<Vec<Vec<NvidiaOutputAnswer>>, NvidiaGraphError> {
    if requests.is_empty() || requests.len() > claim.max_requests as usize {
        return Err(NvidiaGraphError::Invalid("request count"));
    }
    let program = Arc::clone(&claim.program);
    let mut symbols_of = Vec::with_capacity(requests.len());
    for request in requests.iter() {
        symbols_of.push(check_request(&program, &claim.plan, request)?);
    }
    let seats = claim.run.as_ref().map_or(0, |run| run.seats.len());
    if requests.len() > 1 {
        let equal_bindings = symbols_of.windows(2).all(|pair| pair[0] == pair[1]);
        match serial_reason(requests.len(), seats, equal_bindings, replay_enabled()) {
            None => return execute_overlapped(claim, requests, &symbols_of[0]),
            Some(reason) => note_serial(reason, requests.len()),
        }
    }
    let mut answers = Vec::with_capacity(requests.len());
    for (request, symbols) in requests.iter_mut().zip(&symbols_of) {
        answers.push(execute(claim, request, symbols)?);
    }
    Ok(answers)
}

/// Why a call of several requests runs them one after another instead of overlapped on the load's seats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SerialReason {
    /// The requests carry different symbol bindings, so one prepared state cannot serve them all.
    UnequalBindings,
    /// Graph replay is off: the kernel profile times every launch.
    ReplayOff,
    /// The call has more requests than the load has seats.
    TooFewSeats,
}

impl SerialReason {
    const ALL: [Self; 3] = [Self::UnequalBindings, Self::ReplayOff, Self::TooFewSeats];

    const fn name(self) -> &'static str {
        match self {
            Self::UnequalBindings => "unequal-bindings",
            Self::ReplayOff => "replay-off",
            Self::TooFewSeats => "more-requests-than-seats",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// The reason a call of `requests` requests cannot overlap on `seats` seats, or `None` when it can.
fn serial_reason(
    requests: usize,
    seats: usize,
    equal_bindings: bool,
    replay: bool,
) -> Option<SerialReason> {
    if requests > seats {
        Some(SerialReason::TooFewSeats)
    } else if !equal_bindings {
        Some(SerialReason::UnequalBindings)
    } else if !replay {
        Some(SerialReason::ReplayOff)
    } else {
        None
    }
}

static SERIAL_CALLS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static SERIAL_REQUESTS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Counts a call that ran its requests one after another and names the reason on stderr the first time it happens.
fn note_serial(reason: SerialReason, requests: usize) {
    let index = reason.index();
    SERIAL_REQUESTS[index].fetch_add(requests as u64, Ordering::Relaxed);
    if SERIAL_CALLS[index].fetch_add(1, Ordering::Relaxed) == 0 {
        eprintln!(
            "tenta-nvidia graph: a call of {requests} requests ran one after another ({}); counted in serial_fallbacks",
            reason.name()
        );
    }
}

/// The calls and requests that ran serially since the process started, per reason, in the order
/// `unequal-bindings`, `replay-off`, `more-requests-than-seats`.
#[must_use]
pub fn serial_fallbacks() -> [(&'static str, u64, u64); 3] {
    SerialReason::ALL.map(|reason| {
        (
            reason.name(),
            SERIAL_CALLS[reason.index()].load(Ordering::Relaxed),
            SERIAL_REQUESTS[reason.index()].load(Ordering::Relaxed),
        )
    })
}

fn check_request(
    program: &GraphProgram,
    plan: &Plan,
    request: &NvidiaRequestIo<'_>,
) -> Result<Symbols, NvidiaGraphError> {
    let invalid = NvidiaGraphError::Invalid("request");
    if request.inputs.len() != program.input_count as usize
        || request.outputs.len() != program.outputs.len()
    {
        return Err(invalid);
    }
    let mut shapes: Vec<&[u64]> = Vec::with_capacity(request.inputs.len());
    for (port, (tensor, bytes)) in request.inputs.iter().enumerate() {
        // a folded port of bytes is carried as the bytes it was admitted as
        let dtype = if plan
            .bytes
            .iter()
            .any(|byte| byte.fold.port as usize == port)
        {
            BYTE_PORT_DTYPE
        } else {
            *program.dtypes.get(port).ok_or(invalid.clone())?
        };
        let rank = program.dims.get(port).map_or(0, Vec::len);
        if tensor.port as usize != port
            || tensor.dtype != dtype
            || tensor.rank as usize != rank
            || tensor.reserved != 0
        {
            return Err(invalid);
        }
        let shape = tensor.shape.get(..rank).ok_or(invalid.clone())?;
        shapes.push(shape);
        let width = onnx_graph_dtype_width(dtype).ok_or(invalid.clone())?;
        let expected = shape
            .iter()
            .try_fold(width, |a, d| a.checked_mul(*d))
            .ok_or(invalid.clone())?;
        if bytes.len() as u64 != expected {
            return Err(invalid);
        }
    }
    let symbols = program.bind(&shapes).ok_or(invalid.clone())?;
    for (port, shape) in shapes.iter().enumerate() {
        let dims = program
            .dims_with(u32::try_from(port).map_err(|_| invalid.clone())?, &symbols)
            .ok_or(invalid.clone())?;
        if dims.as_slice() != *shape {
            return Err(invalid);
        }
    }
    for (port, (descriptor, bytes)) in request.outputs.iter().enumerate() {
        let value = *program.outputs.get(port).ok_or(invalid.clone())?;
        let dtype = *program.dtypes.get(value as usize).ok_or(invalid.clone())?;
        let need = program.bytes_with(value, &symbols).ok_or(invalid.clone())?;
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

fn word(value: u64) -> Result<u32, NvidiaGraphError> {
    if value >= kernels::ELEMENT_LIMIT {
        return Err(NvidiaGraphError::Unsupported(
            "a dispatch past the graph kernels' limits",
        ));
    }
    u32::try_from(value)
        .map_err(|_| NvidiaGraphError::Unsupported("a dispatch past the graph kernels' limits"))
}

/// The place of a result no dispatch stores ([`Plan::unstored`]): past every buffer, so a launch that named it would be refused its view.
const UNSTORED: Place = Place::Seat(u64::MAX);

/// Builds every dispatch of the program for `symbols`, one an entry of the load's stated list ([`stated_steps`]) and in its order: the words, the places read and written and the index tables
/// on the card.
#[allow(clippy::too_many_lines)]
fn prepare(
    card: &Arc<Card>,
    program: &GraphProgram,
    plan: &Plan,
    symbols: &Symbols,
    GraphOperands {
        conv: operands,
        matmul: matmuls,
    }: GraphOperands,
) -> Result<Vec<Launch>, NvidiaGraphError> {
    // the card's multiprocessors: a pointwise grid under half of them, or under a wave and a quarter with a short sum, gets a narrower tile
    let sms = u64::from(card.info().multiprocessors.max(1));
    // the card's target: the tiled 3x3 Conv's table is keyed by it
    let target = card_target(card)?;
    let dims = |value: u32| {
        program
            .dims_with(value, symbols)
            .ok_or(NvidiaGraphError::Invalid("a dimension cannot be evaluated"))
    };
    // the extents that are not one (a lone `[1]` when all are)
    let drop_units = |d: &[u64]| -> Vec<u64> {
        let kept: Vec<u64> = d.iter().copied().filter(|x| *x != 1).collect();
        if kept.is_empty() { vec![1] } else { kept }
    };
    // a value's bytes at the width it is stored in: half its dtype's where the plan stores it as binary16 (an `f32` value)
    let bytes = |value: u32| {
        program
            .bytes_with(value, symbols)
            .map(|bytes| match plan.stored(value) {
                kernels::Stored::F32 => bytes,
                kernels::Stored::F16 => bytes / 2,
            })
            .ok_or(NvidiaGraphError::Invalid("a size cannot be evaluated"))
    };
    let upload = |table: &[u32]| -> Result<DeviceBuffer, NvidiaGraphError> {
        let host: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = card
            .alloc(host.len().max(16))
            .map_err(|e| NvidiaGraphError::device(&e))?;
        buffer
            .write(&host)
            .map_err(|e| NvidiaGraphError::device(&e))?;
        Ok(buffer)
    };
    let upload_all = |tables: &[Vec<u32>; 4]| -> Result<Vec<DeviceBuffer>, NvidiaGraphError> {
        tables.iter().map(|t| upload(t)).collect()
    };
    // a result no dispatch stores has no place: the dispatch that names it is a member of a group and is never launched as itself
    let at = |value: u32| -> Result<Operand, NvidiaGraphError> {
        if plan.unstored.contains(&value) {
            return Ok((UNSTORED, bytes(value)?, plan.stored(value)));
        }
        Ok((place(plan, value)?, bytes(value)?, plan.stored(value)))
    };
    // a copy the shared planner composed (`compose_copies`): the gather of its result from its source, through the planner's tables
    let composed_launch = |copy: &ComposedCopy| -> Result<Launch, NvidiaGraphError> {
        let (d, total, tables) =
            composed_gather(copy).ok_or(NvidiaGraphError::Unsupported("a composed copy"))?;
        Ok(Launch {
            kernel: Which::Gather,
            words: vec![d[0], d[1], d[2], total],
            reads: vec![at(copy.source)?],
            write: at(copy.result)?,
            tables: upload_all(&tables)?,
            total: total.into(),
            shared: 0,
            ew: None,
            block: 0,
            function: None,
            scratch: None,
            parts: None,
        })
    };
    // one launch an entry of the stated list, in its order: the launch's index is the entry's
    let mut launches = Vec::with_capacity(plan.fused.steps.len());
    for step in &plan.fused.steps {
        match step {
            FusedStep::PortCopy { port, value } => {
                let out_value = *program
                    .outputs
                    .get(*port)
                    .ok_or(NvidiaGraphError::Invalid("output port"))?;
                let d = dims(*value)?;
                let (words, total) = kernels::gather_words(&d)?;
                let tables = upload_all(&kernels::identity_tables(&d)?)?;
                launches.push(Launch {
                    kernel: Which::Gather,
                    words: vec![words[0], words[1], words[2], word(total.into())?],
                    reads: vec![at(*value)?],
                    write: at(out_value)?,
                    tables,
                    total: total.into(),
                    shared: 0,
                    ew: None,
                    block: 0,
                    function: None,
                    scratch: None,
                    parts: None,
                });
            }
            FusedStep::Node {
                node, reads, write, ..
            } => {
                let folded = plan.pads.get(node);
                // a layer norm the load reads over the channels (`fold_channel_norms`): its step reads `[N, C, W]`
                let over_channels = plan.norms.contains(node);
                // a copy composed onto the source of the copies before it (a Concat's parts are each their own entry)
                if let Some(copy) = plan.composed.get(&launches.len())
                    && !matches!(
                        program.nodes.get(*node).map(|node| &node.op),
                        Some(GraphOp::Concat { .. })
                    )
                {
                    launches.push(composed_launch(copy)?);
                    continue;
                }
                let node = program
                    .nodes
                    .get(*node)
                    .ok_or(NvidiaGraphError::Invalid("node"))?;
                let out_dims = dims(*write)?;
                let total = out_dims
                    .iter()
                    .try_fold(1_u64, |a, d| a.checked_mul(*d))
                    .ok_or(NvidiaGraphError::Unsupported("size"))?;
                let write_at = at(*write)?;
                let read_at = reads
                    .iter()
                    .map(|v| at(*v))
                    .collect::<Result<Vec<_>, _>>()?;
                if let GraphOp::Concat { axis } = &node.op {
                    // one copy a operand into the output, at the elements the operands before it take
                    let rank = i64::try_from(out_dims.len()).unwrap_or(0);
                    if *axis < -rank || *axis >= rank {
                        return Err(NvidiaGraphError::Invalid("concat axis"));
                    }
                    let axis = usize::try_from(if *axis < 0 { *axis + rank } else { *axis })
                        .map_err(|_| NvidiaGraphError::Invalid("concat axis"))?;
                    let mut before = 0_u64;
                    for (value, read) in reads.iter().zip(&read_at) {
                        let operand = dims(*value)?;
                        // the Concat the planner read as one copy runs at the part it names
                        if let Some(copy) = plan.composed.get(&launches.len()) {
                            launches.push(composed_launch(copy)?);
                            before += operand[axis];
                            continue;
                        }
                        let words = kernels::concat_words(&operand, &out_dims, axis, before)?;
                        launches.push(Launch {
                            kernel: Which::ConcatCopy,
                            words: words.to_vec(),
                            reads: vec![*read],
                            write: write_at,
                            tables: Vec::new(),
                            total: u64::from(words[3]),
                            shared: 0,
                            ew: None,
                            block: 0,
                            function: None,
                            scratch: None,
                            parts: None,
                        });
                        before += operand[axis];
                    }
                    continue;
                }
                // the data movers copy four-byte elements: a bool byte (100) goes only through the operators written for it
                if node.dtype == 100
                    && !matches!(
                        node.op,
                        GraphOp::Equal | GraphOp::Where | GraphOp::Cast { .. }
                    )
                {
                    return Err(NvidiaGraphError::Unsupported(
                        "a bool byte through an operator that moves four-byte elements",
                    ));
                }
                let operand_dims = reads
                    .iter()
                    .map(|value| dims(*value))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut launch = Launch {
                    kernel: Which::Relu,
                    words: Vec::new(),
                    reads: read_at,
                    write: write_at,
                    tables: Vec::new(),
                    total,
                    shared: 0,
                    ew: chain_form(&node.op, &operand_dims, &out_dims),
                    block: 0,
                    function: None,
                    scratch: None,
                    parts: None,
                };
                match &node.op {
                    GraphOp::Conv {
                        group,
                        kernel,
                        pads,
                        strides,
                        dilations,
                    } => {
                        // a Pad of one row folded into this Conv: its input `[N, C, W]` read as that row
                        let x = conv_input_dims(
                            dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?,
                            folded,
                        );
                        let w = dims(*reads.get(1).ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let (&[_, c, h, wd], &[m, cg, _, _], &[_, _, ho, wo]) =
                            (x.as_slice(), w.as_slice(), out_dims.as_slice())
                        else {
                            return Err(NvidiaGraphError::Unsupported(
                                "a Conv that is not four-dimensional",
                            ));
                        };
                        if *group == 0 || m % group != 0 {
                            return Err(NvidiaGraphError::Invalid("conv group"));
                        }
                        // a Pad the load folded into this Conv is its padding: positions outside the plane on any side by any amount
                        let pads = folded.map_or(pads, |folded| &folded.pads);
                        let variant = kernels::conv_variant_dilated(
                            *group, *kernel, *pads, *strides, *dilations, c, m,
                        );
                        // a depthwise output of one row runs the general kernel (`kernels::depthwise_runs`)
                        let variant = if variant == kernels::ConvVariant::Depthwise
                            && !kernels::depthwise_runs(ho)
                        {
                            kernels::ConvVariant::General
                        } else {
                            variant
                        };
                        launch.kernel = match variant {
                            kernels::ConvVariant::General => Which::Conv,
                            kernels::ConvVariant::Pointwise => {
                                Which::ConvPointwise(kernels::PointwiseTile::Wide)
                            }
                            kernels::ConvVariant::Depthwise => Which::ConvDepthwise([
                                u32::try_from(kernel[0])
                                    .map_err(|_| NvidiaGraphError::Invalid("conv kernel"))?,
                                u32::try_from(kernel[1])
                                    .map_err(|_| NvidiaGraphError::Invalid("conv kernel"))?,
                            ]),
                            kernels::ConvVariant::Dense => Which::ConvDense,
                            kernels::ConvVariant::Direct3 => Which::ConvDirect3,
                        };
                        launch.total = if variant == kernels::ConvVariant::Depthwise {
                            kernels::conv_depthwise_threads(
                                x.first()
                                    .copied()
                                    .ok_or(NvidiaGraphError::Invalid("operand"))?
                                    * c,
                                ho,
                                wo,
                            )
                        } else {
                            kernels::conv_threads(variant, total, m)
                        };
                        // a one-group 3x3 Conv at stride 1 or 2 runs tiled: the direct kernel's sums, a tile by the shape of one image and the
                        // images of the launch (every row the same bits, `tests/graph_conv_tile3.rs`)
                        let images = x
                            .first()
                            .copied()
                            .ok_or(NvidiaGraphError::Invalid("operand"))?;
                        if variant == kernels::ConvVariant::Direct3
                            && let Some(tile) = kernels::conv_tile3(
                                target,
                                *group,
                                *kernel,
                                *strides,
                                c,
                                ho * wo,
                                m,
                                images,
                            )
                        {
                            launch.kernel = Which::ConvTile3(tile);
                            launch.total = kernels::conv_tile3_threads(tile, images, m, ho, wo);
                        }
                        // a one-group Conv over a one-row input with a one-row kernel that is too long a sum for the dense kernel runs tiled
                        if conv_is_row(*group, *kernel, *pads, *strides, *dilations, c, m, (h, ho))
                        {
                            launch.kernel = Which::ConvRow;
                            launch.total = kernels::pointwise_threads(total, m);
                        }
                        // the pointwise tile is the target's rule over the launch and the card (`kernels::pointwise_tile`; every tile answers
                        // the same bits)
                        if variant == kernels::ConvVariant::Pointwise {
                            let tile = kernels::pointwise_tile(target, c, m, total, sms);
                            launch.kernel = Which::ConvPointwise(tile);
                            launch.total = tile.threads(target, total, m);
                            launch.block = tile.block(target);
                        }
                        // a pointwise Conv whose sum is long beside the tiles of one image runs in parts, then their ordered sum: the parts are a
                        // function of the target and the shape of one image only (`kernels::pointwise_split`; `tests/graph_conv_split.rs`)
                        if variant == kernels::ConvVariant::Pointwise
                            && let Some((tile, parts)) =
                                kernels::pointwise_split(target, c, m, ho * wo)
                        {
                            let bytes = parts
                                .checked_mul(total)
                                .and_then(|elements| elements.checked_mul(4))
                                .filter(|bytes| {
                                    *bytes <= plan.split_region.1
                                        && parts * total <= u64::from(u32::MAX)
                                })
                                .ok_or(NvidiaGraphError::Invalid(
                                    "a split's parts past the seat's region",
                                ))?;
                            launch.kernel = Which::ConvPointwiseSplit(
                                tile,
                                u32::try_from(parts)
                                    .map_err(|_| NvidiaGraphError::Invalid("parts"))?,
                            );
                            launch.total = total;
                            launch.block = 0;
                            launch.scratch = Some((Place::Seat(plan.split_region.0), bytes));
                        }
                        // a one-group Conv with a sum long enough to fill a 16-step runs on the matrix unit when the plan asks for its
                        // operands; the choice follows the shape of one image, never the batch, so an image's bits do not depend on it
                        if let Some(operands) = operands
                            && conv_mma::conv_mma_applies(
                                *group,
                                c,
                                *kernel,
                                m,
                                ho * wo,
                                conv_mma::conv_mma_min_tiles(card.info().compute_capability),
                            )
                            && kernels::launch_config(conv_mma::conv_mma_threads(
                                total,
                                m,
                                conv_mma::conv_mma_tile(target, m, ho * wo),
                            ))
                            .is_ok()
                        {
                            // the tile follows the shape of one image and moves no bit (`conv_mma::conv_mma_tile`)
                            let tile = conv_mma::conv_mma_tile(target, m, ho * wo);
                            launch.kernel = Which::ConvMma(operands, tile);
                            launch.total = conv_mma::conv_mma_threads(total, m, tile);
                            launch.block = conv_mma::CONV_MMA_BLOCK;
                            // a long sum over few tiles of one image is cut along the sum, then combined: the cut follows the sum and
                            // the shape of one image alone, so an image's bits do not depend on the images beside it
                            // (`conv_mma::conv_mma_split_rule`)
                            let sum = c * kernel[0] * kernel[1];
                            if let Some(wanted) =
                                conv_mma::conv_mma_split_rule(target, sum, m, ho * wo)
                            {
                                let (split_k, parts) = conv_mma::conv_mma_split_k(sum, wanted);
                                let bytes = parts
                                    .checked_mul(total)
                                    .and_then(|elements| elements.checked_mul(4))
                                    .filter(|bytes| {
                                        *bytes <= plan.split_region.1
                                            && parts * total <= u64::from(u32::MAX)
                                    })
                                    .ok_or(NvidiaGraphError::Invalid(
                                        "a split's shares past the seat's region",
                                    ))?;
                                launch.kernel = Which::ConvMmaSplit(
                                    u32::try_from(parts)
                                        .map_err(|_| NvidiaGraphError::Invalid("shares"))?,
                                    u32::try_from(split_k)
                                        .map_err(|_| NvidiaGraphError::Invalid("split_k"))?,
                                );
                                launch.total = total;
                                launch.block = 0;
                                launch.scratch = Some((Place::Seat(plan.split_region.0), bytes));
                            }
                        }
                        // a Pad by its border folded into this Conv: the general kernel's edge form, which reads a padding position as the
                        // nearest element inside (`conv_takes_a_pad` folds it only where the Conv runs the general kernel)
                        if folded.is_some_and(|folded| folded.edge) {
                            if !matches!(launch.kernel, Which::Conv) {
                                return Err(NvidiaGraphError::Invalid(
                                    "a border folded into a Conv whose kernel has no edge form",
                                ));
                            }
                            launch.kernel = Which::ConvEdge;
                        }
                        launch.words = [
                            c,
                            h,
                            wd,
                            m,
                            cg,
                            m / group,
                            kernel[0],
                            kernel[1],
                            ho,
                            wo,
                            pads[0],
                            pads[1],
                            strides[0],
                            strides[1],
                            u64::from(reads.len() > 2),
                            total,
                            dilations[0],
                            dilations[1],
                        ]
                        .into_iter()
                        .map(word)
                        .collect::<Result<_, _>>()?;
                        if reads.len() < 3 {
                            // the kernel reads `bias` only when told; point it at the weights (any live buffer)
                            launch.reads.push(launch.reads[1]);
                        }
                    }
                    GraphOp::MaxPool {
                        kernel,
                        pads,
                        strides,
                    } => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let (&[_, _, h, wd], &[n, c, ho, wo]) = (x.as_slice(), out_dims.as_slice())
                        else {
                            return Err(NvidiaGraphError::Unsupported(
                                "a MaxPool that is not four-dimensional",
                            ));
                        };
                        let _ = (n, c);
                        launch.kernel = Which::Pool;
                        launch.words = [
                            h, wd, ho, wo, kernel[0], kernel[1], pads[0], pads[1], strides[0],
                            strides[1], total,
                        ]
                        .into_iter()
                        .map(word)
                        .collect::<Result<_, _>>()?;
                    }
                    GraphOp::Relu => {
                        launch.kernel = Which::Relu;
                        launch.words = vec![word(total)?];
                    }
                    GraphOp::Sigmoid => {
                        launch.kernel = Which::Sigmoid;
                        launch.words = vec![word(total)?];
                    }
                    GraphOp::HardSigmoid { alpha, beta } => {
                        launch.kernel = Which::HardSigmoid;
                        launch.words = vec![*alpha, *beta, word(total)?];
                    }
                    GraphOp::BatchNormalization { epsilon } => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let channels = *x
                            .get(1)
                            .ok_or(NvidiaGraphError::Invalid("batchnorm rank"))?;
                        let plane: u64 = x.get(2..).unwrap_or(&[]).iter().product();
                        launch.kernel = Which::BatchNorm;
                        launch.words = vec![word(plane)?, word(channels)?, *epsilon, word(total)?];
                    }
                    GraphOp::GlobalAveragePool => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let plane: u64 = x.get(2..).unwrap_or(&[]).iter().product();
                        launch.kernel = Which::GlobalAvgPool;
                        launch.total = total * u64::from(kernels::GLOBALAVGPOOL_THREADS);
                        launch.block = kernels::GLOBALAVGPOOL_THREADS;
                        launch.words = vec![word(plane)?, word(total)?];
                    }
                    GraphOp::ConvTranspose { kernel } => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let w = dims(*reads.get(1).ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let (&[_, c, h, wd], &[_, m, _, _], &[_, _, ho, wo]) =
                            (x.as_slice(), w.as_slice(), out_dims.as_slice())
                        else {
                            return Err(NvidiaGraphError::Unsupported(
                                "a ConvTranspose that is not four-dimensional",
                            ));
                        };
                        let per_thread = kernels::convtranspose_per_thread(m);
                        launch.kernel = Which::ConvTranspose(per_thread);
                        launch.total = kernels::convtranspose_threads(
                            total,
                            m,
                            kernel[0] * kernel[1],
                            per_thread,
                        );
                        launch.words = [
                            c,
                            h,
                            wd,
                            m,
                            kernel[0],
                            kernel[1],
                            ho,
                            wo,
                            u64::from(reads.len() > 2),
                            total,
                        ]
                        .into_iter()
                        .map(word)
                        .collect::<Result<_, _>>()?;
                        if reads.len() < 3 {
                            launch.reads.push(launch.reads[1]);
                        }
                    }
                    GraphOp::Resize { scales, linear } => {
                        if *linear {
                            // the plane alone is interpolated (the admission holds the batch and the channels' scales to one)
                            let x =
                                dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                            let (&[n, c, h, w], &[.., sh, sw], &[out_n, out_c, rows, columns]) =
                                (x.as_slice(), scales.as_slice(), out_dims.as_slice())
                            else {
                                return Err(NvidiaGraphError::Invalid(
                                    "a linear Resize takes NCHW",
                                ));
                            };
                            if (n, c) != (out_n, out_c) {
                                return Err(NvidiaGraphError::Invalid(
                                    "a linear Resize's result is not its value's planes",
                                ));
                            }
                            let (Some(row_taps), Some(column_taps)) = (
                                resize_linear_axis(h, rows, f32::from_bits(sh)),
                                resize_linear_axis(w, columns, f32::from_bits(sw)),
                            ) else {
                                return Err(NvidiaGraphError::Invalid("a linear Resize's scale"));
                            };
                            launch.kernel = Which::ResizeLinear;
                            launch.tables = vec![upload(&kernels::resize_linear_table(
                                w,
                                &row_taps,
                                &column_taps,
                            )?)?];
                            launch.words =
                                kernels::resize_linear_words(&x, rows, columns)?.to_vec();
                            launches.push(launch);
                            continue;
                        }
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let (d, t) = kernels::gather_words(&out_dims)?;
                        launch.kernel = Which::Gather;
                        launch.tables =
                            upload_all(&kernels::resize_tables(&x, scales, &out_dims)?)?;
                        launch.words = vec![d[0], d[1], d[2], t];
                    }
                    GraphOp::Transpose { perm } => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        // the common case, a swap of the last two axes: a copy through a tile
                        if let Some([n, rows, columns]) = kernels::swap_last_two(&x, perm)
                            && rows > 1
                            && columns > 1
                        {
                            launch.kernel = Which::TransposeSwap;
                            launch.total = kernels::transpose_swap_threads(n, rows, columns);
                            launch.words = vec![
                                word(rows)?,
                                word(columns)?,
                                word(columns.div_ceil(32))?,
                                word(rows.div_ceil(32))?,
                            ];
                            launches.push(launch);
                            continue;
                        }
                        // unit axes drop out of both sides; the permutation is renumbered over the axes that stay
                        let renumber: Vec<Option<usize>> = {
                            let mut next = 0;
                            x.iter()
                                .map(|e| {
                                    (*e != 1).then(|| {
                                        next += 1;
                                        next - 1
                                    })
                                })
                                .collect()
                        };
                        let perm_kept: Vec<usize> = perm
                            .iter()
                            .filter_map(|axis| renumber.get(*axis).copied().flatten())
                            .collect();
                        let collapse = x.len() > 4;
                        let (x, perm) = if collapse {
                            if perm_kept.is_empty() {
                                (vec![1], vec![0])
                            } else {
                                (drop_units(&x), perm_kept)
                            }
                        } else {
                            (x, perm.clone())
                        };
                        let out_flat = if collapse {
                            drop_units(&out_dims)
                        } else {
                            out_dims.clone()
                        };
                        let (tables, produced) = kernels::transpose_tables(&x, &perm)?;
                        if produced != out_flat {
                            return Err(NvidiaGraphError::Invalid("transpose shape"));
                        }
                        let (d, t) = kernels::gather_words(&out_flat)?;
                        launch.kernel = Which::Gather;
                        launch.tables = upload_all(&tables)?;
                        launch.words = vec![d[0], d[1], d[2], t];
                    }
                    GraphOp::Expand { .. } => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let (d, t) = kernels::gather_words(&out_dims)?;
                        launch.kernel = Which::Gather;
                        launch.tables = upload_all(&kernels::broadcast_tables(&x, &out_dims)?)?;
                        launch.words = vec![d[0], d[1], d[2], t];
                    }
                    GraphOp::Tile { .. } => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let (d, t) = kernels::gather_words(&out_dims)?;
                        launch.kernel = Which::Gather;
                        launch.tables = upload_all(&kernels::tile_tables(&x, &out_dims)?)?;
                        launch.words = vec![d[0], d[1], d[2], t];
                    }
                    GraphOp::Pad { pads, edge, value } => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let before = pads
                            .get(..x.len())
                            .ok_or(NvidiaGraphError::Invalid("pads"))?;
                        let (d, t) = kernels::gather_words(&out_dims)?;
                        if *edge {
                            launch.kernel = Which::Gather;
                            launch.tables =
                                upload_all(&kernels::pad_edge_tables(&x, before, &out_dims)?)?;
                            launch.words = vec![d[0], d[1], d[2], t];
                        } else {
                            let (offsets, masks) =
                                kernels::pad_constant_tables(&x, before, &out_dims)?;
                            launch.kernel = Which::Pad;
                            let mut tables = upload_all(&offsets)?;
                            tables.extend(upload_all(&masks)?);
                            launch.tables = tables;
                            launch.words = vec![d[0], d[1], d[2], t, *value];
                        }
                    }
                    GraphOp::Fill { value, .. } => {
                        launch.kernel = Which::Fill;
                        launch.words = vec![*value, word(total)?];
                    }
                    GraphOp::Embedding => {
                        let table =
                            dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let [rows, row] = table.as_slice() else {
                            return Err(NvidiaGraphError::Invalid("embedding table rank"));
                        };
                        // the offset into the table is a 32-bit word in the kernel
                        if rows
                            .checked_mul(*row)
                            .is_none_or(|n| n > u64::from(u32::MAX))
                        {
                            return Err(NvidiaGraphError::Unsupported(
                                "an embedding table of 2^32 elements",
                            ));
                        }
                        launch.kernel = Which::Embedding;
                        launch.words = vec![word(*row)?, word(*rows)?, word(total)?];
                    }
                    GraphOp::ConstantList { values, .. } => {
                        // the list is a table on the card; the kernel copies it
                        launch.kernel = Which::ConstList;
                        launch.tables = vec![upload(values)?];
                        launch.words = vec![word(total)?];
                    }
                    GraphOp::Sqrt => {
                        launch.kernel = Which::Sqrt;
                        launch.words = vec![word(total)?];
                    }
                    GraphOp::Pow => {
                        launch.kernel = Which::Square;
                        launch.words = vec![word(total)?];
                    }
                    GraphOp::ReduceMean => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let n = *x.last().ok_or(NvidiaGraphError::Invalid("reduce rank"))?;
                        launch.kernel = Which::ReduceMean;
                        launch.words = vec![word(n)?, word(total)?];
                    }
                    GraphOp::ArgMax | GraphOp::ReduceMax => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let n = *x.last().ok_or(NvidiaGraphError::Invalid("pick rank"))?;
                        launch.kernel = if matches!(node.op, GraphOp::ArgMax) {
                            Which::ArgMax
                        } else {
                            Which::ReduceMax
                        };
                        // a block a row: the grid is the rows, one result a row
                        launch.total = total * u64::from(kernels::GRAPH_KERNEL_BLOCK);
                        launch.words = vec![word(n)?, word(total)?];
                    }
                    GraphOp::ReduceSum => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let n = *x.last().ok_or(NvidiaGraphError::Invalid("reduce rank"))?;
                        launch.kernel = Which::ReduceSum;
                        launch.words = vec![word(n)?, word(total)?];
                    }
                    GraphOp::LayerNorm { epsilon } if over_channels => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let (&[n, c, w], true) = (x.as_slice(), columns_take(&x)) else {
                            return Err(NvidiaGraphError::Unsupported(
                                "a layer norm over the channels the columns kernel does not take",
                            ));
                        };
                        // a block so many columns of a row as the shape's table names: the grid is the rows' tiles, the shared memory the
                        // tile and its statistics
                        let cols = kernels::layernorm_columns_cols(c, w);
                        let blocks_w = w.div_ceil(u64::from(cols));
                        launch.kernel = Which::LayerNormColumns(cols);
                        launch.total = n * blocks_w * u64::from(kernels::GRAPH_KERNEL_BLOCK);
                        launch.shared =
                            u32::try_from(kernels::layernorm_columns_shared_bytes(c, cols))
                                .map_err(|_| {
                                    NvidiaGraphError::Unsupported("a layer-norm column")
                                })?;
                        launch.words = vec![
                            word(c)?,
                            word(w)?,
                            word(blocks_w)?,
                            *epsilon,
                            u32::from(reads.len() == 3),
                        ];
                    }
                    GraphOp::LayerNorm { epsilon } => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let n = *x
                            .last()
                            .ok_or(NvidiaGraphError::Invalid("layernorm rank"))?;
                        let rows = total / n.max(1);
                        if n <= kernels::LAYERNORM_ROWS_MAX_N {
                            // a block a row: the grid is the rows, the shared memory the row and its two statistics
                            launch.kernel = Which::LayerNormRows;
                            launch.total = rows * u64::from(kernels::GRAPH_KERNEL_BLOCK);
                            launch.shared = u32::try_from(kernels::layernorm_rows_shared_bytes(n))
                                .map_err(|_| NvidiaGraphError::Unsupported("a layer-norm row"))?;
                        } else {
                            launch.kernel = Which::LayerNorm;
                            launch.total = rows;
                        }
                        launch.words =
                            vec![word(n)?, word(rows)?, *epsilon, u32::from(reads.len() == 3)];
                    }
                    GraphOp::Softmax => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let n = *x.last().ok_or(NvidiaGraphError::Invalid("softmax rank"))?;
                        let rows = total / n.max(1);
                        if n <= kernels::softmax_thread_max_n(target) {
                            // a thread a row: the choice is the target's row and the row's own length, and every choice computes the row's bits
                            launch.kernel = Which::SoftmaxThread;
                            launch.total = kernels::softmax_thread_threads(rows);
                        } else if n <= kernels::LAYERNORM_ROWS_MAX_N {
                            // a block a row, as the layer norm: the grid is the rows, the shared memory the row and two words
                            launch.kernel = Which::SoftmaxRows;
                            launch.total = rows * u64::from(kernels::GRAPH_KERNEL_BLOCK);
                            launch.shared = u32::try_from(kernels::layernorm_rows_shared_bytes(n))
                                .map_err(|_| NvidiaGraphError::Unsupported("a softmax row"))?;
                        } else {
                            launch.kernel = Which::Softmax;
                            launch.total = rows * u64::from(kernels::GRAPH_KERNEL_BLOCK);
                        }
                        launch.words = vec![word(n)?, word(rows)?];
                    }
                    GraphOp::AveragePool { kernel, strides } => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let (&[_, _, h, wd], &[_, _, ho, wo]) = (x.as_slice(), out_dims.as_slice())
                        else {
                            return Err(NvidiaGraphError::Unsupported(
                                "an AveragePool that is not four-dimensional",
                            ));
                        };
                        launch.kernel = Which::AveragePool;
                        launch.words = [
                            h, wd, ho, wo, kernel[0], kernel[1], strides[0], strides[1], total,
                        ]
                        .into_iter()
                        .map(word)
                        .collect::<Result<_, _>>()?;
                    }
                    GraphOp::MatMul => {
                        let a = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let b = dims(*reads.get(1).ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        if !(2..=4).contains(&a.len())
                            || !(2..=4).contains(&b.len())
                            || out_dims.len() < 2
                        {
                            return Err(NvidiaGraphError::Unsupported("a MatMul past rank four"));
                        }
                        let (m, n) = (out_dims[out_dims.len() - 2], out_dims[out_dims.len() - 1]);
                        let k = a[a.len() - 1];
                        // the batch axes as two (the output's last two), a missing or unit axis with stride zero
                        let batch = &out_dims[..out_dims.len() - 2];
                        let at = |axis_from_end: usize| -> u64 {
                            batch
                                .len()
                                .checked_sub(axis_from_end)
                                .map_or(1, |i| batch[i])
                        };
                        let (bd1, bd0) = (at(2), at(1));
                        let strides_of = |d: &[u64], rows: u64, cols: u64| -> [u64; 2] {
                            let own = &d[..d.len() - 2];
                            let mat = rows * cols;
                            let axis = |from_end: usize| -> u64 {
                                // the operand's batch axis aligned with the output's `from_end`-th batch axis from the end
                                let Some(i) = own.len().checked_sub(from_end) else {
                                    return 0;
                                };
                                if own[i] == 1 {
                                    return 0;
                                }
                                mat * own[i + 1..].iter().product::<u64>()
                            };
                            [axis(2), axis(1)]
                        };
                        let [a1, a0] = strides_of(&a, m, k);
                        let [b1, b0] = strides_of(&b, k, n);
                        launch.kernel = Which::MatMul;
                        launch.words = [m, n, k, bd0, a1, a0, b1, b0, total]
                            .into_iter()
                            .map(word)
                            .collect::<Result<_, _>>()?;
                        let _ = bd1;
                        let batches = total / (m * n).max(1);
                        let mma_threads = conv_mma::matmul_mma_blocks(m, n, batches)
                            .saturating_mul(u64::from(conv_mma::CONV_MMA_BLOCK));
                        if let Some(matmul) = matmuls
                            && conv_mma::matmul_mma_applies(matmul, m, n)
                            && kernels::launch_config(mma_threads).is_ok()
                        {
                            // one f16 term an operand, or the pairs on both (a speech graph's words): a MatMul on the matrix unit, a
                            // block a batch's tile, the words the exact kernel's; the choice follows the plan and the shape of one
                            // batch's product (`conv_mma::matmul_mma_applies`), never the batches, a grid past the launch's limit
                            // staying exact
                            launch.kernel = Which::MatMulMma(matmul);
                            launch.block = conv_mma::CONV_MMA_BLOCK;
                            launch.total = mma_threads;
                        } else if k >= MATMUL_TILED_MIN_K
                            && total.saturating_mul(k) >= MATMUL_TILED_MIN_MACS
                        {
                            // a sum long enough to repay the tile runs tiled
                            launch.kernel = Which::MatMulTiled;
                            launch.block = kernels::matmul_tiled_block();
                            launch.total = kernels::matmul_tiled_blocks(m, n, batches)
                                * u64::from(launch.block);
                        }
                    }
                    GraphOp::Reshape
                    | GraphOp::Identity
                    | GraphOp::Squeeze { .. }
                    | GraphOp::Unsqueeze { .. } => {
                        let flat = if out_dims.len() > 4 {
                            drop_units(&out_dims)
                        } else {
                            out_dims.clone()
                        };
                        let (d, t) = kernels::gather_words(&flat)?;
                        launch.kernel = Which::Gather;
                        launch.tables = upload_all(&kernels::identity_tables(&flat)?)?;
                        launch.words = vec![d[0], d[1], d[2], t];
                    }
                    GraphOp::Slice {
                        starts,
                        ends,
                        axes,
                        steps,
                    } => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let rank = i64::try_from(x.len()).unwrap_or(0);
                        let collapse = x.len() > 4;
                        let renumber: Vec<Option<usize>> = if collapse {
                            let mut next = 0;
                            x.iter()
                                .map(|e| {
                                    (*e != 1).then(|| {
                                        next += 1;
                                        next - 1
                                    })
                                })
                                .collect()
                        } else {
                            (0..x.len()).map(Some).collect()
                        };
                        // a selection on a unit axis keeps that axis whole (its result is the unit), so it drops with the axis
                        let selection: Vec<(usize, i64, i64, i64)> = starts
                            .iter()
                            .zip(ends)
                            .zip(axes)
                            .zip(steps)
                            .filter_map(|(((start, end), axis), step)| {
                                if *axis < -rank || *axis >= rank {
                                    return Some(Err(NvidiaGraphError::Invalid("slice axis")));
                                }
                                let Ok(axis) =
                                    usize::try_from(if *axis < 0 { *axis + rank } else { *axis })
                                else {
                                    return Some(Err(NvidiaGraphError::Invalid("slice axis")));
                                };
                                renumber
                                    .get(axis)
                                    .copied()
                                    .flatten()
                                    .map(|axis| Ok((axis, *start, *end, *step)))
                            })
                            .collect::<Result<_, _>>()?;
                        let x_flat = if collapse { drop_units(&x) } else { x.clone() };
                        let out_flat = if collapse {
                            drop_units(&out_dims)
                        } else {
                            out_dims.clone()
                        };
                        let (tables, produced) = kernels::slice_tables(&x_flat, &selection)?;
                        // the tables index the sliced shape as it is (a unit result on a wide axis stays an axis of the tables)
                        let same = if collapse {
                            drop_units(&produced) == out_flat
                        } else {
                            produced == out_flat
                        };
                        if !same {
                            return Err(NvidiaGraphError::Invalid("slice shape"));
                        }
                        let (d, t) = kernels::gather_words(&produced)?;
                        launch.kernel = Which::Gather;
                        launch.tables = upload_all(&tables)?;
                        launch.words = vec![d[0], d[1], d[2], t];
                    }
                    GraphOp::Concat { .. } => {
                        return Err(NvidiaGraphError::Invalid("concat"));
                    }
                    GraphOp::Erf
                    | GraphOp::Tanh
                    | GraphOp::Sin
                    | GraphOp::Cos
                    | GraphOp::Exp
                    | GraphOp::Reciprocal
                    | GraphOp::Softplus => {
                        launch.kernel = match node.op {
                            GraphOp::Erf => Which::Erf,
                            GraphOp::Tanh => Which::Tanh,
                            GraphOp::Sin => Which::Sin,
                            GraphOp::Cos => Which::Cos,
                            GraphOp::Exp => Which::Exp,
                            GraphOp::Reciprocal => Which::Reciprocal,
                            _ => Which::Softplus,
                        };
                        launch.words = vec![word(total)?];
                    }
                    GraphOp::Clip { lo, hi } => {
                        launch.kernel = Which::Clip;
                        launch.words = vec![
                            lo.unwrap_or(0),
                            hi.unwrap_or(0),
                            u32::from(lo.is_some()),
                            u32::from(hi.is_some()),
                            word(total)?,
                        ];
                    }
                    GraphOp::Cast { from, to } => {
                        launch.kernel = match (from, to) {
                            (66, 66) => Which::CastFF,
                            (66, 100) => Which::CastFU,
                            (100, 66) => Which::CastUF,
                            (100, 100) => Which::CastUU,
                            _ => {
                                return Err(NvidiaGraphError::Unsupported(
                                    "a Cast between these types",
                                ));
                            }
                        };
                        launch.words = vec![word(total)?];
                    }
                    GraphOp::Where => {
                        let c = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let x = dims(*reads.get(1).ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let y = dims(*reads.get(2).ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let aligned = |operand: &[u64]| -> Vec<u64> {
                            let lead = out_dims.len().saturating_sub(operand.len());
                            let padded: Vec<u64> = std::iter::repeat_n(1, lead)
                                .chain(operand.iter().copied())
                                .collect();
                            let kept: Vec<u64> = padded
                                .iter()
                                .zip(&out_dims)
                                .filter(|(_, o)| **o != 1)
                                .map(|(e, _)| *e)
                                .collect();
                            if kept.is_empty() { vec![1] } else { kept }
                        };
                        let (c, x, y) = if out_dims.len() > 4 {
                            (aligned(&c), aligned(&x), aligned(&y))
                        } else {
                            (c, x, y)
                        };
                        let out_dims = if out_dims.len() > 4 {
                            drop_units(&out_dims)
                        } else {
                            out_dims.clone()
                        };
                        let (d, t) = kernels::gather_words(&out_dims)?;
                        launch.kernel = Which::Where;
                        let mut tables = upload_all(&kernels::broadcast_tables(&c, &out_dims)?)?;
                        tables.extend(upload_all(&kernels::broadcast_tables(&x, &out_dims)?)?);
                        tables.extend(upload_all(&kernels::broadcast_tables(&y, &out_dims)?)?);
                        launch.tables = tables;
                        launch.words = vec![d[0], d[1], d[2], t];
                    }
                    GraphOp::Add
                    | GraphOp::Mul
                    | GraphOp::Sub
                    | GraphOp::Div
                    | GraphOp::PRelu
                    | GraphOp::Equal => {
                        let a = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        let b = dims(*reads.get(1).ok_or(NvidiaGraphError::Invalid("operand"))?)?;
                        // operands that are periodic broadcasts of the result need no index tables
                        let periodic = (
                            kernels::periodic_words(&a, &out_dims),
                            kernels::periodic_words(&b, &out_dims),
                        );
                        if let (Some(pa), Some(pb)) = periodic
                            && matches!(
                                node.op,
                                GraphOp::Add | GraphOp::Mul | GraphOp::Sub | GraphOp::Div
                            )
                        {
                            launch.kernel = match node.op {
                                GraphOp::Mul => Which::MulPeriodic,
                                GraphOp::Sub => Which::SubPeriodic,
                                GraphOp::Div => Which::DivPeriodic,
                                _ => Which::AddPeriodic,
                            };
                            launch.words = vec![pa[0], pa[1], pb[0], pb[1], word(total)?];
                            launches.push(launch);
                            continue;
                        }
                        // unit axes of the result are units of both operands too: drop them from all three
                        let aligned = |operand: &[u64]| -> Vec<u64> {
                            let lead = out_dims.len().saturating_sub(operand.len());
                            let padded: Vec<u64> = std::iter::repeat_n(1, lead)
                                .chain(operand.iter().copied())
                                .collect();
                            let kept: Vec<u64> = padded
                                .iter()
                                .zip(&out_dims)
                                .filter(|(_, o)| **o != 1)
                                .map(|(e, _)| *e)
                                .collect();
                            if kept.is_empty() { vec![1] } else { kept }
                        };
                        let (a, b) = if out_dims.len() > 4 {
                            (aligned(&a), aligned(&b))
                        } else {
                            (a, b)
                        };
                        let out_dims = if out_dims.len() > 4 {
                            drop_units(&out_dims)
                        } else {
                            out_dims.clone()
                        };
                        let (d, t) = kernels::gather_words(&out_dims)?;
                        launch.kernel = match node.op {
                            GraphOp::Mul => Which::Mul,
                            GraphOp::Sub => Which::Sub,
                            GraphOp::Div => Which::Div,
                            GraphOp::PRelu => Which::PRelu,
                            GraphOp::Equal => Which::Equal,
                            _ => Which::Add,
                        };
                        let mut tables = upload_all(&kernels::broadcast_tables(&a, &out_dims)?)?;
                        tables.extend(upload_all(&kernels::broadcast_tables(&b, &out_dims)?)?);
                        launch.tables = tables;
                        launch.words = vec![d[0], d[1], d[2], t];
                    }
                }
                launches.push(launch);
            }
        }
    }
    if crate::diagnostics::launch_trace_on() {
        for (n, l) in launches.iter().enumerate() {
            eprintln!(
                "launch {n} {:?} total={} words={:?} reads={:?} write={:?} ew={:?}",
                l.kernel, l.total, l.words, l.reads, l.write, l.ew
            );
        }
    }
    Ok(launches)
}

/// Writes a request's inputs into seat `slot`, at the staging layout's offsets.
fn stage_inputs(
    claim: &NvidiaGraphClaim,
    slot: usize,
    request: &NvidiaRequestIo<'_>,
) -> Result<(), NvidiaGraphError> {
    stage_inputs_on(claim, slot, request, false)
}

/// [`stage_inputs`], each copy ordered on the seat's own stream where `ordered` (a call in flight: the copy then waits for no other
/// seat's work); the bytes are read before it returns either way. **The ports of the staging layout cross in one copy**: they lie back to
/// back in the seat's input area, so their bytes are laid out once on the host at their offsets (the alignment gaps zero, which no
/// dispatch reads) and written by one copy and one wait, where each port was a copy and a wait of its own (seven a Supertonic-3 estimator
/// step); a folded port of bytes is written at its own staging, as before.
fn stage_inputs_on(
    claim: &NvidiaGraphClaim,
    slot: usize,
    request: &NvidiaRequestIo<'_>,
    ordered: bool,
) -> Result<(), NvidiaGraphError> {
    let run = claim
        .run
        .as_ref()
        .ok_or(NvidiaGraphError::Invalid("run state"))?;
    let seat = run
        .seats
        .get(slot)
        .ok_or(NvidiaGraphError::Invalid("slot past the seats"))?;
    let stream = run
        .streams
        .get(slot)
        .ok_or(NvidiaGraphError::Invalid("slot past the seats"))?;
    let write = |at: usize, bytes: &[u8]| -> Result<(), NvidiaGraphError> {
        seat.view(at, bytes.len())
            .and_then(|view| {
                if ordered {
                    view.write_on(bytes, stream)
                } else {
                    view.write(bytes)
                }
            })
            .map_err(|e| NvidiaGraphError::device(&e))
    };
    // the layout's ports, by their offset in the input area
    let mut laid: Vec<(usize, &[u8])> = Vec::with_capacity(request.inputs.len());
    for (port, (_, bytes)) in request.inputs.iter().enumerate() {
        if bytes.is_empty() {
            continue;
        }
        let folded = claim
            .plan
            .bytes
            .iter()
            .find(|byte| byte.fold.port as usize == port);
        if let Some(byte) = folded {
            let at =
                usize::try_from(byte.staged_at).map_err(|_| NvidiaGraphError::Invalid("input"))?;
            write(at, bytes)?;
            continue;
        }
        let offset = claim
            .plan
            .layout
            .inputs
            .get(port)
            .copied()
            .ok_or(NvidiaGraphError::Invalid("input"))?;
        laid.push((
            usize::try_from(offset).map_err(|_| NvidiaGraphError::Invalid("input"))?,
            bytes,
        ));
    }
    let (Some(first), Some(end)) = (
        laid.iter().map(|(at, _)| *at).min(),
        laid.iter()
            .map(|(at, bytes)| at.checked_add(bytes.len()))
            .try_fold(0_usize, |end, at| at.map(|at| end.max(at))),
    ) else {
        return Ok(());
    };
    let mut host = vec![0_u8; end - first];
    for (at, bytes) in &laid {
        host[at - first..at - first + bytes.len()].copy_from_slice(bytes);
    }
    let input_at =
        usize::try_from(claim.plan.input_at).map_err(|_| NvidiaGraphError::Invalid("input"))?;
    write(
        input_at
            .checked_add(first)
            .ok_or(NvidiaGraphError::Invalid("input"))?,
        &host,
    )
}

/// **The tables of a load's folded ports of bytes** (ADR-0045 amendment of 2026-11-30, the byte input), on the card: the planner's
/// [`byte_table`] (the host's own operations over the chain's constants, read back from the load's weights), 256 `f32` a channel. Computed once,
/// at the seal, where a load whose constants cannot be read is refused.
fn byte_tables(
    card: &Arc<Card>,
    program: &GraphProgram,
    plan: &Plan,
    weights: Option<&DeviceBuffer>,
) -> Result<Vec<DeviceBuffer>, NvidiaGraphError> {
    let constant = |value: u32| -> Option<Vec<f32>> {
        let weight = usize::try_from(value.checked_sub(program.input_count)?).ok()?;
        let offset = usize::try_from(*plan.weight_offsets.get(weight)?).ok()?;
        let count = program
            .max_dims(value)?
            .iter()
            .try_fold(1_u64, |a, d| a.checked_mul(*d))?;
        let mut raw = vec![0_u8; usize::try_from(count.checked_mul(4)?).ok()?];
        weights?.view(offset, raw.len()).ok()?.read(&mut raw).ok()?;
        Some(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect(),
        )
    };
    plan.bytes
        .iter()
        .map(|byte| {
            let table = byte_table(&byte.fold, constant)
                .filter(|table| table.len() as u64 == byte.fold.channels * BYTE_VALUES as u64)
                .ok_or(NvidiaGraphError::Invalid("a port of bytes' constants"))?;
            let host: Vec<u8> = table.iter().flat_map(|value| value.to_le_bytes()).collect();
            let on_card = card
                .alloc(host.len())
                .map_err(|e| NvidiaGraphError::device(&e))?;
            on_card
                .write(&host)
                .map_err(|e| NvidiaGraphError::device(&e))?;
            Ok(on_card)
        })
        .collect()
}

/// **The dispatches that read a load's ports of bytes**, one a port, before every other: each reads the request's staged bytes and writes the
/// table's value of each where the nodes read the port. `tables` are the load's ([`byte_tables`]), the same for every seat.
fn byte_lookups(
    program: &GraphProgram,
    plan: &Plan,
    symbols: &Symbols,
    tables: &[DeviceBuffer],
) -> Result<Vec<Launch>, NvidiaGraphError> {
    let mut launches = Vec::with_capacity(plan.bytes.len());
    for (at, byte) in plan.bytes.iter().enumerate() {
        let table = tables
            .get(at)
            .and_then(|table| table.alias(0, table.len()).ok())
            .ok_or(NvidiaGraphError::Invalid("a port of bytes' table"))?;
        let dims = program
            .dims_with(byte.fold.port, symbols)
            .ok_or(NvidiaGraphError::Invalid("a dimension cannot be evaluated"))?;
        let total = dims.iter().product::<u64>();
        // the bytes a channel of one image: everything past axis 1
        let plane = dims.iter().skip(2).product::<u64>().max(1);
        let stored = plan.stored(byte.fold.port);
        launches.push(Launch {
            kernel: Which::ByteTable,
            words: vec![word(plane)?, word(byte.fold.channels)?, word(total)?],
            reads: vec![(Place::Seat(byte.staged_at), total, kernels::Stored::F32)],
            write: (
                place(plan, byte.fold.port)?,
                total * u64::from(stored.bytes()),
                stored,
            ),
            tables: vec![table],
            total,
            shared: 0,
            ew: None,
            block: 0,
            function: None,
            scratch: None,
            parts: None,
        });
    }
    Ok(launches)
}

/// Makes the dispatches of `symbols` ready; a new binding drops the captured graphs of every seat.
fn ensure_prepared(
    claim: &mut NvidiaGraphClaim,
    symbols: &Symbols,
) -> Result<(), NvidiaGraphError> {
    let program = Arc::clone(&claim.program);
    let plan = Arc::clone(&claim.plan);
    let operands = claim.operands;
    let run = claim
        .run
        .as_mut()
        .ok_or(NvidiaGraphError::Invalid("run state"))?;
    if run.prepared.as_ref().is_none_or(|p| &p.symbols != symbols) {
        // a binding a call in flight replays is kept until the call is collected: its graphs and tables stay live
        if let Some(old) = run.prepared.take()
            && run.held.iter().any(|held| *held)
        {
            run.retired.push(old);
        }
        let card = Arc::clone(
            run.seats
                .first()
                .ok_or(NvidiaGraphError::Invalid("run state"))?
                .card(),
        );
        let written = prepare(&card, &program, &plan, symbols, operands)?;
        let mut launches = byte_lookups(&program, &plan, symbols, &run.byte_tables)?;
        launches.extend(grouped_launches(
            &card,
            &program,
            &plan,
            symbols,
            written,
            operands.conv,
            &mut run.stored_kernels,
        )?);
        // a matrix-unit Conv with no tail, and a matrix-unit MatMul, of operands stored as `f32` run the load's kernels
        for launch in &mut launches {
            if let Which::ConvMma(_, tile) = launch.kernel
                && launch.function.is_none()
            {
                launch.function = Some(Arc::clone(
                    run.kernels
                        .conv_mma
                        .iter()
                        .find(|(row, _)| *row == tile)
                        .map(|(_, function)| function)
                        .ok_or(NvidiaGraphError::Invalid("the matrix-unit Conv kernel"))?,
                ));
            }
            if matches!(launch.kernel, Which::MatMulMma(_)) && launch.function.is_none() {
                launch.function =
                    Some(Arc::clone(run.kernels.matmul_mma.as_ref().ok_or(
                        NvidiaGraphError::Invalid("the matrix-unit MatMul kernel"),
                    )?));
            }
        }
        if crate::diagnostics::graph_profile_on() {
            eprintln!(
                "graph plan: {} steps (a Concat is one), {} groups of {} members, {} copies placed, {} run; arena {} bytes a seat",
                plan.fused.steps.len(),
                plan.groups.len(),
                plan.groups
                    .iter()
                    .map(|group| group.members.len())
                    .sum::<usize>(),
                plan.elided.len(),
                launches.len(),
                plan.fused.arena.arena_bytes_per_seat
            );
        }
        run.prepared = Some(Prepared {
            symbols: symbols.clone(),
            launches,
            graphs: (0..run.seats.len()).map(|_| None).collect(),
        });
    }
    Ok(())
}

/// Queues seat `slot`'s dispatches on the seat's own stream without waiting: by the seat's captured graph where replay is on (captured
/// once, a capture the driver refuses falls back to direct launches), else by direct launches on the default stream. Answers whether the
/// seat's stream holds the work, so that is the stream to wait on.
fn queue_seat(claim: &mut NvidiaGraphClaim, slot: usize) -> Result<bool, NvidiaGraphError> {
    let weights = claim.weights.as_ref();
    let run = claim
        .run
        .as_mut()
        .ok_or(NvidiaGraphError::Invalid("run state"))?;
    let seat = run
        .seats
        .get(slot)
        .ok_or(NvidiaGraphError::Invalid("slot past the seats"))?;
    let stream = run
        .streams
        .get(slot)
        .ok_or(NvidiaGraphError::Invalid("slot past the seats"))?;
    let prepared = run
        .prepared
        .as_mut()
        .ok_or(NvidiaGraphError::Invalid("run state"))?;
    if replay_enabled() {
        if prepared.graphs[slot].is_none() {
            // a capture that was skipped (`None`), refused, or whose launches failed records nothing: the run then
            // falls to the plain launches below, which report a launch's error themselves. A graph is kept only
            // of a capture every launch of which was recorded: an incomplete one would be replayed on every later
            // run of the seat
            let begun = stream.begin_capture().unwrap_or_else(|refused| {
                // the plain launches below surface a real fault; the refused begin is said once
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    eprintln!("tenta-backend-nvidia graph capture not begun: {refused}");
                });
                None
            });
            let captured = begun.and_then(|capture| {
                let launched = launch_all(
                    &run.kernels,
                    &prepared.launches,
                    seat,
                    weights,
                    Some(stream),
                );
                let ended = capture.end();
                launched.ok().and(ended.ok())
            });
            if let Some(template) = captured
                && let Ok(graph) = template.instantiate()
            {
                prepared.graphs[slot] = Some(graph);
            }
        }
        if let Some(graph) = &prepared.graphs[slot] {
            graph
                .launch(stream)
                .map_err(|e| NvidiaGraphError::device(&e))?;
            return Ok(true);
        }
    }
    launch_all(&run.kernels, &prepared.launches, seat, weights, None)?;
    Ok(false)
}

/// Waits for what [`queue_seat`] queued.
fn finish_seat(
    claim: &NvidiaGraphClaim,
    slot: usize,
    on_stream: bool,
) -> Result<(), NvidiaGraphError> {
    let run = claim
        .run
        .as_ref()
        .ok_or(NvidiaGraphError::Invalid("run state"))?;
    let device = |e: DriverError| NvidiaGraphError::device(&e);
    if on_stream {
        run.streams
            .get(slot)
            .ok_or(NvidiaGraphError::Invalid("slot past the seats"))?
            .synchronize()
            .map_err(device)?;
    } else {
        let card = run
            .seats
            .get(slot)
            .ok_or(NvidiaGraphError::Invalid("slot past the seats"))?
            .card();
        card.synchronize().map_err(device)?;
        // `--diagnostics nvidia-kernel-profile` (no replay then): the time of each kernel of this run, by name (diagnostic,
        // to stderr)
        if crate::diagnostics::kernel_profile_on() {
            if let Ok(rows) = crate::driver::profile::report() {
                for (name, launches, ms) in rows.iter().take(24) {
                    eprintln!("graph profile {name}: {launches} launches, {ms:.3} ms");
                }
            }
            if let Ok(each) = crate::driver::profile::each() {
                for (n, (name, ms)) in each.iter().enumerate() {
                    eprintln!("graph launch {n} {name} {:.1} us", ms * 1e3);
                }
            }
            crate::driver::profile::reset();
        }
    }
    Ok(())
}

/// Reads the request's outputs from seat `slot` into the caller's buffers.
fn read_outputs(
    claim: &NvidiaGraphClaim,
    slot: usize,
    request: &mut NvidiaRequestIo<'_>,
    symbols: &Symbols,
) -> Result<Vec<NvidiaOutputAnswer>, NvidiaGraphError> {
    read_outputs_on(claim, slot, request, symbols, false)
}

/// [`read_outputs`], each copy ordered on the seat's own stream where `ordered` (a call in flight: the copy waits for that stream
/// alone, never for another call's).
fn read_outputs_on(
    claim: &NvidiaGraphClaim,
    slot: usize,
    request: &mut NvidiaRequestIo<'_>,
    symbols: &Symbols,
    ordered: bool,
) -> Result<Vec<NvidiaOutputAnswer>, NvidiaGraphError> {
    let run = claim
        .run
        .as_ref()
        .ok_or(NvidiaGraphError::Invalid("run state"))?;
    let seat = run
        .seats
        .get(slot)
        .ok_or(NvidiaGraphError::Invalid("slot past the seats"))?;
    let stream = run
        .streams
        .get(slot)
        .ok_or(NvidiaGraphError::Invalid("slot past the seats"))?;
    let mut answers = Vec::with_capacity(request.outputs.len());
    for (port, (_, out)) in request.outputs.iter_mut().enumerate() {
        let value = *claim
            .program
            .outputs
            .get(port)
            .ok_or(NvidiaGraphError::Invalid("output"))?;
        let need = claim
            .program
            .bytes_with(value, symbols)
            .ok_or(NvidiaGraphError::Invalid("output"))?;
        let at = claim.plan.output_at
            + claim
                .plan
                .layout
                .outputs
                .get(port)
                .copied()
                .ok_or(NvidiaGraphError::Invalid("output"))?;
        let (at, need_len) = (
            usize::try_from(at).map_err(|_| NvidiaGraphError::Invalid("output"))?,
            usize::try_from(need).map_err(|_| NvidiaGraphError::Invalid("output"))?,
        );
        if need_len > 0 {
            let target = out
                .get_mut(..need_len)
                .ok_or(NvidiaGraphError::Invalid("output capacity"))?;
            seat.view(at, need_len)
                .and_then(|view| {
                    if ordered {
                        view.read_on(target, stream)
                    } else {
                        view.read(target)
                    }
                })
                .map_err(|e| NvidiaGraphError::device(&e))?;
        }
        let shape = claim
            .program
            .dims_with(value, symbols)
            .ok_or(NvidiaGraphError::Invalid("output"))?;
        let mut padded = [0_u64; 8];
        for (slot, d) in padded.iter_mut().zip(&shape) {
            *slot = *d;
        }
        answers.push((u32::try_from(shape.len()).unwrap_or(0), padded, need));
    }
    Ok(answers)
}

/// One request on the seat the call names.
fn execute(
    claim: &mut NvidiaGraphClaim,
    request: &mut NvidiaRequestIo<'_>,
    symbols: &Symbols,
) -> Result<Vec<NvidiaOutputAnswer>, NvidiaGraphError> {
    let slot = claim.slot as usize;
    let profile = crate::diagnostics::graph_profile_on();
    let started = std::time::Instant::now();
    stage_inputs(claim, slot, request)?;
    let staged = started.elapsed();
    ensure_prepared(claim, symbols)?;
    let prepared = started.elapsed();
    // whether this run records the seat's graph before it replays it: its queueing and device times are then the
    // capture's too
    let captures = profile
        && claim
            .run
            .as_ref()
            .and_then(|run| run.prepared.as_ref())
            .and_then(|prepared| prepared.graphs.get(slot))
            .is_some_and(Option::is_none);
    let events = if profile {
        run_events(claim, slot)
    } else {
        None
    };
    // the instrument's own events are left out of the run's spans
    let bracketed = started.elapsed();
    claim.in_flight = true;
    let on_stream = queue_seat(claim, slot)?;
    let queued = started.elapsed();
    if let Some((_, end)) = &events {
        let stream = on_stream
            .then(|| claim.run.as_ref().and_then(|run| run.streams.get(slot)))
            .flatten();
        // an event the driver refuses leaves the line without its device time
        let _ = end.record(stream);
    }
    let ended = started.elapsed();
    finish_seat(claim, slot, on_stream)?;
    let finished = started.elapsed();
    claim.in_flight = false;
    let answers = read_outputs(claim, slot, request, symbols)?;
    if profile {
        let read = started.elapsed();
        let device = events.filter(|_| on_stream).and_then(|(start, end)| {
            end.synchronize()
                .ok()
                .and(end.elapsed_ms_since(&start).ok())
        });
        let launches = claim
            .run
            .as_ref()
            .and_then(|run| run.prepared.as_ref())
            .map_or(0, |prepared| prepared.launches.len());
        let micros = |span: std::time::Duration| span.as_micros();
        let device_us = device.map(|ms| f64::from(ms) * 1000.0);
        eprintln!(
            "tenta-backend-nvidia graph profile slot={slot} dispatches={launches} replayed={on_stream} \
             captured={captures} stage_us={} prepare_us={} queue_us={} wait_us={} read_us={} device_us={} \
             beyond_device_us={}",
            micros(staged),
            micros(prepared - staged),
            micros(queued - bracketed),
            micros(finished - ended),
            micros(read - finished),
            device_us.map_or_else(|| "-".to_owned(), |us| format!("{us:.0}")),
            device_us.map_or_else(
                || "-".to_owned(),
                |us| format!("{:.0}", (finished - bracketed).as_secs_f64() * 1e6 - us)
            ),
        );
    }
    Ok(answers)
}

/// The two events `--diagnostics nvidia-graph-profile` brackets a run by, the first recorded on seat `slot`'s stream
/// before the run is queued; `None` where the driver refuses one (the line then names no device time).
fn run_events(
    claim: &NvidiaGraphClaim,
    slot: usize,
) -> Option<(crate::driver::Event, crate::driver::Event)> {
    let run = claim.run.as_ref()?;
    let card = run.seats.get(slot)?.card();
    let start = card.create_event().ok()?;
    let end = start.same_card_event().ok()?;
    start.record(run.streams.get(slot)).ok()?;
    Some((start, end))
}

/// **Several requests of one call at once, a seat and a stream each** (request `i` on seat `i`; they share the load's weights and its
/// prepared dispatches, which are read only, and no scratch): every input is written, every seat's graph is queued on its own stream, each
/// stream is waited for, then every output is read. A request's bits are those of the same request alone on a seat.
/// The requests of one call on their own seats and streams; the caller has checked that replay is on.
fn execute_overlapped(
    claim: &mut NvidiaGraphClaim,
    requests: &mut [&mut NvidiaRequestIo<'_>],
    symbols: &Symbols,
) -> Result<Vec<Vec<NvidiaOutputAnswer>>, NvidiaGraphError> {
    for (slot, request) in requests.iter().enumerate() {
        stage_inputs(claim, slot, request)?;
    }
    ensure_prepared(claim, symbols)?;
    claim.in_flight = true;
    let mut queued = Vec::with_capacity(requests.len());
    for slot in 0..requests.len() {
        queued.push(queue_seat(claim, slot)?);
    }
    for (slot, on_stream) in queued.into_iter().enumerate() {
        finish_seat(claim, slot, on_stream)?;
    }
    claim.in_flight = false;
    let mut answers = Vec::with_capacity(requests.len());
    for (slot, request) in requests.iter_mut().enumerate() {
        answers.push(read_outputs(claim, slot, request, symbols)?);
    }
    Ok(answers)
}

/// **A call in flight** (group 47): its first seat, the symbols each request bound, and the event its work on each seat ends with
/// (`None` where the request ran to its end at the enqueue).
struct GraphTicket {
    ticket: u64,
    slot: u32,
    symbols: Vec<Symbols>,
    ends: Vec<Option<crate::driver::Event>>,
}

/// The calls in flight on the backend, every load's.
fn tickets_in_flight(state: &Graphs) -> usize {
    state
        .loads
        .values()
        .map(|record| record.tickets.len())
        .sum()
}

/// **Group 47's enqueue** (ABI 67, the ADR-0013 amendment of 2026-12-01) on a claimed seat: request `i` runs on seat `slot + i`, and the
/// call holds those seats until it is collected. Every request is checked before anything runs. A call whose requests bind one set of
/// symbols (and replays graphs) is queued on its seats' own streams, its inputs copied there before the enqueue returns, and an event
/// is recorded at its end on each; any other runs to its end here, as `run_graph` runs it, and is collected the same way. A ticket
/// already in flight on the load, or seats past the load, are `INVALID`; a third call on the backend, or a seat a live call holds, is
/// the ordinary `BUSY`, with no effect. A binding replaced while another call is in flight is kept until that call is collected.
///
/// # Errors
/// As above; `DEVICE_LOST` for a queue the device refused (the claim then fences the load).
pub(crate) fn enqueue(
    claim: &mut NvidiaGraphClaim,
    ticket: u64,
    requests: &[&mut NvidiaRequestIo<'_>],
) -> Result<(), NvidiaGraphError> {
    let count = requests.len();
    if count == 0 || count > claim.max_requests as usize {
        return Err(NvidiaGraphError::Invalid("request count"));
    }
    let first = claim.slot as usize;
    let seats = claim.run.as_ref().map_or(0, |run| run.seats.len());
    if first + count > seats {
        return Err(NvidiaGraphError::Invalid("seats past the load"));
    }
    {
        let mut state = graphs();
        let record = state
            .loads
            .get(&claim.load)
            .ok_or(NvidiaGraphError::Invalid("workspace"))?;
        if record.tickets.iter().any(|live| live.ticket == ticket) {
            return Err(NvidiaGraphError::Invalid("a ticket already in flight"));
        }
        if tickets_in_flight(&state) >= tenta_device::plugin::graph::GRAPH_MAX_IN_FLIGHT {
            return Err(NvidiaGraphError::Busy("two calls are in flight"));
        }
        if claim.run.as_ref().is_some_and(|run| {
            run.held
                .get(first..first + count)
                .is_some_and(|held| held.iter().any(|held| *held))
        }) {
            return Err(NvidiaGraphError::Busy("a call in flight holds the seats"));
        }
        // the slot is taken under the lock that counted it: a call of another load checked meanwhile sees it; until the call
        // is queued the ticket holds no request, so a collect of it is refused by its count
        state
            .loads
            .get_mut(&claim.load)
            .ok_or(NvidiaGraphError::Invalid("workspace"))?
            .tickets
            .push(GraphTicket {
                ticket,
                slot: claim.slot,
                symbols: Vec::new(),
                ends: Vec::new(),
            });
    }
    let queued = queue_call(claim, first, requests);
    let mut state = graphs();
    let record = state
        .loads
        .get_mut(&claim.load)
        .ok_or(NvidiaGraphError::Invalid("workspace"))?;
    match queued {
        Ok((symbols, ends)) => {
            if let Some(live) = record.tickets.iter_mut().find(|live| live.ticket == ticket) {
                live.symbols = symbols;
                live.ends = ends;
            }
            Ok(())
        }
        Err(refusal) => {
            record.tickets.retain(|live| live.ticket != ticket);
            Err(refusal)
        }
    }
}

/// **One call queued on the seats from `first`** (group 47's enqueue on a claim, without the load record's ticket): each request checked,
/// then queued on its seat's stream with an end event where the requests bind one set of symbols and graphs replay, else run to its end
/// here. The seats are marked held. Answers each request's symbols and end event.
///
/// # Errors
/// A refused request, or a queue the device refused (the claim then stays in flight).
fn queue_call(
    claim: &mut NvidiaGraphClaim,
    first: usize,
    requests: &[&mut NvidiaRequestIo<'_>],
) -> Result<(Vec<Symbols>, Vec<Option<crate::driver::Event>>), NvidiaGraphError> {
    let count = requests.len();
    let program = Arc::clone(&claim.program);
    let mut symbols_of = Vec::with_capacity(count);
    for request in requests {
        symbols_of.push(check_request(&program, &claim.plan, request)?);
    }
    let ordered = replay_enabled() && symbols_of.windows(2).all(|pair| pair[0] == pair[1]);
    let mut ends = Vec::with_capacity(count);
    if ordered {
        for (at, request) in requests.iter().enumerate() {
            stage_inputs_on(claim, first + at, request, true)?;
        }
        ensure_prepared(claim, &symbols_of[0])?;
        claim.in_flight = true;
        for at in 0..count {
            let slot = first + at;
            let on_stream = queue_seat(claim, slot)?;
            let run = claim
                .run
                .as_ref()
                .ok_or(NvidiaGraphError::Invalid("run state"))?;
            let stream = run.streams.get(slot).filter(|_| on_stream);
            let end = run
                .seats
                .get(slot)
                .ok_or(NvidiaGraphError::Invalid("slot past the seats"))?
                .card()
                .create_event()
                .and_then(|end| end.record(stream).map(|()| end))
                .map_err(|e| NvidiaGraphError::device(&e))?;
            ends.push(Some(end));
        }
    } else {
        for (at, (request, symbols)) in requests.iter().zip(&symbols_of).enumerate() {
            let slot = first + at;
            stage_inputs(claim, slot, request)?;
            ensure_prepared(claim, symbols)?;
            claim.in_flight = true;
            let on_stream = queue_seat(claim, slot)?;
            finish_seat(claim, slot, on_stream)?;
            claim.in_flight = false;
            ends.push(None);
        }
    }
    let run = claim
        .run
        .as_mut()
        .ok_or(NvidiaGraphError::Invalid("run state"))?;
    run.held.resize(run.seats.len(), false);
    for held in &mut run.held[first..first + count] {
        *held = true;
    }
    // the call's work is the ticket's now: giving the claim back does not fence the load
    claim.in_flight = false;
    Ok((symbols_of, ends))
}

/// **Group 47's poll**: whether the call `ticket` of the load `seat` names has finished, with no wait: `pending` while any of its seats'
/// end events has not completed, `failed` with `DEVICE_LOST` where the device reports one failed.
///
/// # Errors
/// `INVALID` for a ticket the load does not hold; a foreign seat as [`claim`].
pub(crate) fn poll(
    seat: &SeatContextRepr,
    ticket: u64,
) -> Result<tenta_device::plugin::repr::StepStateRepr, NvidiaGraphError> {
    use tenta_device::plugin::repr::StepStateRepr;
    super::model_tables::admitted(GroupFunction::PollGraph)
        .map_err(|refusal| NvidiaGraphError::backend(&refusal))?;
    let state = graphs();
    let raw = *state
        .workspaces
        .get(&seat.workspace.0.raw)
        .ok_or(NvidiaGraphError::Invalid("workspace"))?;
    let record = state
        .loads
        .get(&raw)
        .ok_or(NvidiaGraphError::Invalid("workspace"))?;
    if seat.workspace.generation() != record.dev.generation
        || record.security != seat.security
        || record.incarnation != seat.device_incarnation
    {
        return Err(NvidiaGraphError::Denied);
    }
    let live = record
        .tickets
        .iter()
        .find(|live| live.ticket == ticket)
        .ok_or(NvidiaGraphError::Invalid("no such ticket"))?;
    let mut done = true;
    for end in live.ends.iter().flatten() {
        match end.is_done() {
            Ok(true) => {}
            Ok(false) => done = false,
            Err(_) => return Ok(StepStateRepr::failed(Status::DEVICE_LOST.0)),
        }
    }
    Ok(if done {
        StepStateRepr::done()
    } else {
        StepStateRepr::pending()
    })
}

/// **Group 47's collect** on a claimed seat: waits for the call `ticket`, writes its outputs into the destinations exactly as `run_graph`
/// would, and retires the ticket and its seats. Destinations that cannot hold an output are `INVALID` and keep the ticket in flight; a
/// wait the device fails leaves the claim in flight, so the load is fenced as the claim goes back.
///
/// # Errors
/// As above.
pub(crate) fn collect(
    claim: &mut NvidiaGraphClaim,
    ticket: u64,
    requests: &mut [&mut NvidiaRequestIo<'_>],
) -> Result<Vec<Vec<NvidiaOutputAnswer>>, NvidiaGraphError> {
    let (slot, symbols, ends) = {
        let mut state = graphs();
        let record = state
            .loads
            .get_mut(&claim.load)
            .ok_or(NvidiaGraphError::Invalid("workspace"))?;
        let live = record
            .tickets
            .iter_mut()
            .find(|live| live.ticket == ticket)
            .ok_or(NvidiaGraphError::Invalid("no such ticket"))?;
        if live.slot != claim.slot || requests.len() != live.symbols.len() {
            return Err(NvidiaGraphError::Invalid("the call's seats or requests"));
        }
        // every destination holds its output before anything is waited for or retired
        for (request, symbols) in requests.iter().zip(&live.symbols) {
            if request.outputs.len() != claim.program.outputs.len() {
                return Err(NvidiaGraphError::Invalid("output"));
            }
            for (value, (_, out)) in claim.program.outputs.iter().zip(&request.outputs) {
                let need = claim
                    .program
                    .bytes_with(*value, symbols)
                    .ok_or(NvidiaGraphError::Invalid("output"))?;
                if usize::try_from(need).map_or(true, |need| need > out.len()) {
                    return Err(NvidiaGraphError::Invalid("output capacity"));
                }
            }
        }
        (
            live.slot as usize,
            live.symbols.clone(),
            std::mem::take(&mut live.ends),
        )
    };
    let answers = finish_call(claim, slot, &symbols, &ends, requests)?;
    if let Some(record) = graphs().loads.get_mut(&claim.load) {
        record.tickets.retain(|live| live.ticket != ticket);
    }
    Ok(answers)
}

/// **One call waited for and read** (group 47's collect on a claim, without the load record's ticket): its end events waited for, each
/// request's outputs read from its seat on that seat's stream, its seats no longer held, and the bindings kept for it dropped once no seat
/// is held. A failed wait leaves the claim in flight.
///
/// # Errors
/// A failed wait or read.
fn finish_call(
    claim: &mut NvidiaGraphClaim,
    slot: usize,
    symbols: &[Symbols],
    ends: &[Option<crate::driver::Event>],
    requests: &mut [&mut NvidiaRequestIo<'_>],
) -> Result<Vec<Vec<NvidiaOutputAnswer>>, NvidiaGraphError> {
    // the wait: a failure leaves the claim in flight, which fences the load as it goes back
    claim.in_flight = true;
    for end in ends.iter().flatten() {
        end.synchronize()
            .map_err(|e| NvidiaGraphError::device(&e))?;
    }
    let mut answers = Vec::with_capacity(requests.len());
    for (at, (request, symbols)) in requests.iter_mut().zip(symbols).enumerate() {
        answers.push(read_outputs_on(claim, slot + at, request, symbols, true)?);
    }
    claim.in_flight = false;
    let run = claim
        .run
        .as_mut()
        .ok_or(NvidiaGraphError::Invalid("run state"))?;
    for held in run.held.iter_mut().skip(slot).take(symbols.len()) {
        *held = false;
    }
    if !run.held.iter().any(|held| *held) {
        run.retired.clear();
    }
    Ok(answers)
}

#[cfg(test)]
mod seat_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// **A mask over the frames is a tail input read at its image's pixel** (`conv_mma::TailInput::Position`): a `[N, 1, T]` operand of a Conv
    /// of `[N, M, 1, T]` reads `n T + t`, a `[N, M, 1]` one per filter and image has no class (no tail kernel indexes it), and a pixel vector
    /// shared by the images (`[1, 1, T]`, periodic words) has none either.
    ///
    /// **Mutation caught.** Position taken for any `outer` (the `[N, M, 1]` operand) or for any period.
    #[test]
    fn a_mask_over_the_frames_is_read_at_its_image_and_pixel() {
        let class = |operand: &[u64], out: &[u64]| {
            let total = out.iter().product();
            tail_class(
                kernels::chain_operand_words(operand, out)?,
                total,
                out[1],
                out[2..].iter().product(),
            )
        };
        assert_eq!(
            class(&[2, 1, 160], &[2, 512, 160]),
            Some(conv_mma::TailInput::Position)
        );
        assert_eq!(
            class(&[2, 1, 1, 160], &[2, 512, 1, 160]),
            Some(conv_mma::TailInput::Position)
        );
        assert_eq!(
            class(&[1, 512, 1], &[2, 512, 160]),
            Some(conv_mma::TailInput::Channel)
        );
        assert_eq!(
            class(&[2, 512, 160], &[2, 512, 160]),
            Some(conv_mma::TailInput::Element)
        );
        assert_eq!(class(&[2, 512, 1], &[2, 512, 160]), None);
        // one value a pixel of every image (a MatMul's bias over its columns)
        assert_eq!(
            class(&[1, 1, 160], &[2, 512, 160]),
            Some(conv_mma::TailInput::Pixel)
        );
        assert_eq!(
            class(&[512], &[2, 96, 1, 512]),
            Some(conv_mma::TailInput::Pixel)
        );
        assert_eq!(class(&[2, 1, 80, 1], &[2, 512, 80, 2]), None);
    }

    /// **A MatMul heads a group as a Conv of `[batches, m, 1, n]`** (every MatMul kernel runs a tail): its result is read as that Conv's, so
    /// its `[n]` bias is one value a pixel and its scalar scale one value, and the backend's lowering bounds which MatMul is taken.
    ///
    /// **Mutation.** Fold the batches into the rows, swap the rows and the columns, or take a MatMul of rank five: an assertion fails.
    #[test]
    fn a_matmul_is_read_as_a_conv_of_its_batches() {
        assert_eq!(matmul_as_conv(&[2, 96, 256]), Some(vec![2, 96, 1, 256]));
        assert_eq!(matmul_as_conv(&[2, 4, 96, 96]), Some(vec![8, 96, 1, 96]));
        assert_eq!(matmul_as_conv(&[96, 256]), Some(vec![1, 96, 1, 256]));
        assert_eq!(matmul_as_conv(&[256]), None);
        assert!(matmul_takes_a_tail(
            &[2, 96, 256],
            &[256, 512],
            &[2, 96, 512]
        ));
        assert!(!matmul_takes_a_tail(
            &[1, 2, 2, 96, 256],
            &[256, 512],
            &[1, 2, 2, 96, 512]
        ));
        assert!(!matmul_takes_a_tail(&[256], &[256, 512], &[512]));
    }

    /// **A graph load is bounded by the card, never by a class cap** (the ADR-0047 amendment of 2026-12-01): on a 24 GiB card a load of
    /// 3 GiB (past the 2 GiB cap decision S6-3 set) is asked of the account, and one past the card's whole memory less the driver's headroom
    /// is `UNSUPPORTED`, as is a demand that overflows.
    ///
    /// **Mutation.** Bring back a 2 GiB cap, leave the headroom out, or answer a load past the card `BUSY`: an assertion fails.
    #[test]
    fn a_graph_load_is_bounded_by_the_card_never_a_class_cap() {
        const CARD: u64 = 24 << 30;
        assert_eq!(load_demand(GRANULE, 512, 2 << 30, CARD).unwrap(), 3 << 30);
        let whole = CARD - super::super::placement::DRIVER_HEADROOM;
        assert_eq!(
            load_demand(GRANULE, 1, whole - GRANULE, CARD).unwrap(),
            whole
        );
        for (seat, seats, span) in [
            (GRANULE, 1, whole),
            (GRANULE, 1, CARD),
            (u64::MAX, 2, 0),
            (GRANULE, 1, u64::MAX),
        ] {
            assert!(matches!(
                load_demand(seat, seats, span, CARD),
                Err(NvidiaGraphError::Unsupported(
                    "the card's memory can never hold this load"
                ))
            ));
        }
    }

    /// A program of `f32` values for the plan tests: `dims` a value (the one input first, then `weights` weights), `nodes` as `(operation,
    /// operands)` in order, each writing the next value, the last value the output port.
    fn written_program(
        dims: &[&[u64]],
        weights: u32,
        nodes: Vec<(GraphOp, Vec<u32>)>,
    ) -> GraphProgram {
        use tenta_schedule::graph::{Dim, GraphNode};
        let last = u32::try_from(dims.len() - 1).unwrap();
        GraphProgram {
            input_count: 1,
            weight_count: weights,
            dtypes: vec![66; dims.len()],
            dims: dims
                .iter()
                .map(|extents| extents.iter().map(|extent| Dim::Static(*extent)).collect())
                .collect(),
            expressions: Vec::new(),
            nodes: nodes
                .into_iter()
                .enumerate()
                .map(|(index, (op, operands))| GraphNode {
                    op,
                    dtype: 66,
                    operands,
                    result: u32::try_from(index + 1).unwrap() + weights,
                })
                .collect(),
            outputs: vec![last],
            input_symbols: vec![vec![0; 4]],
            symbol_bounds: BTreeMap::new(),
            work_per_request: 0,
        }
    }

    /// The channel Slice `[from, to)` of a `[1, C, H, W]` value.
    fn channels(from: i64, to: i64) -> GraphOp {
        GraphOp::Slice {
            starts: vec![from],
            ends: vec![to],
            axes: vec![1],
            steps: vec![1],
        }
    }

    /// The arena offset of `value` in `plan`.
    fn arena_at(plan: &Plan, value: u32) -> u64 {
        match place(plan, value).expect("a place") {
            Place::Seat(offset) => offset,
            Place::Weights(_) => panic!("a weight"),
        }
    }

    /// **A split block runs no copy** (the ADR-0045 amendment of 2026-11-30, placed copies, on this backend's list): a value (computed by two
    /// elementwise dispatches, one group), its two halves, a computation on the second and the Concat of the three are nine dispatches as
    /// `prepare` writes them (a Concat is one an operand), and three launches under the load's plan: both Slices and the three parts go, the
    /// halves are the value's own bytes, the value lies where the result holds it and the computed part where the result holds that. A load
    /// that places no copy keeps them. A Slice with a step stays a dispatch.
    ///
    /// **Mutation.** Map the planner's elided indices through anything but the dispatches that stay, state a part as reading every operand, or
    /// keep the plan before the placement: an assertion fails.
    #[test]
    fn a_split_block_runs_no_copy_under_the_loads_plan() {
        let whole: &[u64] = &[1, 64, 8, 8];
        let half: &[u64] = &[1, 32, 8, 8];
        let joined: &[u64] = &[1, 96, 8, 8];
        let program = written_program(
            &[whole, whole, whole, half, half, half, joined, joined],
            0,
            vec![
                (GraphOp::Relu, vec![0]),
                (GraphOp::Sigmoid, vec![1]),
                (channels(0, 32), vec![2]),
                (channels(32, 64), vec![2]),
                (GraphOp::Sigmoid, vec![4]),
                (GraphOp::Concat { axis: 1 }, vec![3, 4, 5]),
                (GraphOp::Relu, vec![6]),
            ],
        );
        let stated = stated_steps(&program, &fuse_views(&program).expect("a list"));
        assert_eq!(stated.len(), 9);
        assert_eq!(
            stated[6].step.reads,
            [4],
            "a part reads its own operand alone"
        );
        assert_eq!(
            stated[3].step.copy,
            PlacedCopy::Window {
                source: 2,
                at: 8192
            }
        );
        assert_eq!(
            stated[7].step.copy,
            PlacedCopy::Part {
                operand: 5,
                at: 16384
            }
        );
        let plan = plan_of(
            &program,
            &[],
            Vec::new(),
            Rules::ALL,
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        // the group ahead of the copies is one dispatch of the list the planner places: the elided are named by the stated list's own indices
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(
            plan.elided.iter().copied().collect::<Vec<_>>(),
            [2, 3, 5, 6, 7]
        );
        assert_eq!(plan.unstored.iter().copied().collect::<Vec<_>>(), [1]);
        let result = arena_at(&plan, 6);
        assert_eq!(
            [2, 3, 4, 5].map(|value| arena_at(&plan, value)),
            [result, result, result + 8192, result + 16384]
        );
        assert!(plan.input_at >= result + 24576);
        // a load that places none: every value its own bytes
        let unplaced = plan_of(
            &program,
            &[],
            Vec::new(),
            Rules {
                placing: false,
                ..Rules::ALL
            },
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        assert!(unplaced.elided.is_empty());
        assert_ne!(arena_at(&unplaced, 2), arena_at(&unplaced, 6));
        // every second channel is no run of bytes
        let strided = written_program(
            &[whole, whole, half, half],
            0,
            vec![
                (GraphOp::Relu, vec![0]),
                (
                    GraphOp::Slice {
                        starts: vec![0],
                        ends: vec![64],
                        axes: vec![1],
                        steps: vec![2],
                    },
                    vec![1],
                ),
                (GraphOp::Relu, vec![2]),
            ],
        );
        assert!(
            plan_of(
                &strided,
                &[],
                Vec::new(),
                Rules::ALL,
                Target::Sm86,
                kernels::Stored::F32
            )
            .expect("a plan")
            .elided
            .is_empty()
        );
    }

    /// **The placements of a half arena** (the ADR-0045 amendment of 2026-12-02 on the placed copies): under storage `1` a split block's
    /// value, its two Slice windows, the computed part and the Concat's result are one binary16 region, every window and part at its
    /// offset in half-width bytes (a channel run of 32 x 8 x 8 values at 4,096 bytes where `f32` holds it at 8,192); the computed part, a
    /// view of the half root, is read as binary16 by the step after it; the output port stays `f32`. A Concat into an output port places
    /// none of its parts there: its windows stay views of a half root, and its three parts stay dispatches, each a copy from binary16
    /// into the `f32` port.
    ///
    /// **Mutation.** Offset a window or a part by its `f32` bytes in a half region, store a view at another width than its root, place a
    /// Concat's parts into an output port, or store a port as binary16: an assertion fails.
    #[test]
    fn a_half_arena_places_windows_and_parts_at_half_width() {
        let whole: &[u64] = &[1, 64, 8, 8];
        let half: &[u64] = &[1, 32, 8, 8];
        let joined: &[u64] = &[1, 96, 8, 8];
        let program = written_program(
            &[whole, whole, whole, half, half, half, joined, joined],
            0,
            vec![
                (GraphOp::Relu, vec![0]),
                (GraphOp::Sigmoid, vec![1]),
                (channels(0, 32), vec![2]),
                (channels(32, 64), vec![2]),
                (GraphOp::Sigmoid, vec![4]),
                (GraphOp::Concat { axis: 1 }, vec![3, 4, 5]),
                (GraphOp::Relu, vec![6]),
            ],
        );
        let plan_at = |program: &GraphProgram, storage| {
            plan_of(program, &[], Vec::new(), Rules::ALL, Target::Sm86, storage).expect("a plan")
        };
        let (exact, halved) = (
            plan_at(&program, kernels::Stored::F32),
            plan_at(&program, kernels::Stored::F16),
        );
        // the same placement, at half the width
        assert_eq!(exact.elided, halved.elided);
        assert_eq!(
            halved.half.iter().copied().collect::<Vec<_>>(),
            [2, 3, 4, 5, 6]
        );
        let result = arena_at(&halved, 6);
        assert_eq!(
            [2, 3, 4, 5].map(|value| arena_at(&halved, value)),
            [result, result, result + 4096, result + 8192]
        );
        let exact_result = arena_at(&exact, 6);
        assert_eq!(
            [4, 5].map(|value| arena_at(&exact, value)),
            [exact_result + 8192, exact_result + 16384]
        );
        // a window and a part are stored as their root is, and read so by the step after them
        for value in [3, 4, 5] {
            assert_eq!(halved.stored(value), halved.stored(6), "value {value}");
        }
        assert_eq!(halved.stored(4), kernels::Stored::F16);
        // the ports stay f32
        assert_eq!(halved.stored(0), kernels::Stored::F32);
        assert_eq!(halved.stored(7), kernels::Stored::F32);
        assert!(halved.seat_bytes < exact.seat_bytes);
        // a Concat into the output port
        let to_port = written_program(
            &[whole, whole, half, half, half, joined],
            0,
            vec![
                (GraphOp::Relu, vec![0]),
                (channels(0, 32), vec![1]),
                (channels(32, 64), vec![1]),
                (GraphOp::Sigmoid, vec![3]),
                (GraphOp::Concat { axis: 1 }, vec![2, 3, 4]),
            ],
        );
        let (exact, halved) = (
            plan_at(&to_port, kernels::Stored::F32),
            plan_at(&to_port, kernels::Stored::F16),
        );
        assert_eq!(exact.elided, halved.elided);
        // the windows go, the three parts stay dispatches: binary16 in, the f32 port out
        assert_eq!(halved.elided.iter().copied().collect::<Vec<_>>(), [1, 2]);
        assert_eq!(
            halved.half.iter().copied().collect::<Vec<_>>(),
            [1, 2, 3, 4]
        );
        let root = arena_at(&halved, 1);
        assert_eq!(
            [2, 3, 4].map(|value| arena_at(&halved, value)),
            [root, root + 4096, root + 8192]
        );
        assert_eq!(halved.stored(5), kernels::Stored::F32);
        assert!(!halved.half.contains(&5));
    }

    /// **A half load's charge is its half seats, and its release leaves the account empty**: the begin's grant on the card's graph
    /// account (the `f32` seats and the span, rounded up to the account's granule), the storage word's [`recharge`] to the half plan's
    /// seats, then the release's two refunds (the span's and the seats'), on a real account of the graph class; a plan past the charge
    /// the same way, its difference granted at the granule.
    ///
    /// **Mutation.** Keep the begin's charge where the half plan is smaller (the charge is not the half seats), give no surplus back
    /// while answering the half charge (the account holds `(f32 - half) x seats` after the release), or grant a larger plan's
    /// difference without answering it in the charge: an assertion fails.
    #[test]
    fn a_half_loads_charge_is_its_half_seats_and_its_release_gives_all_back() {
        use tenta_cache::device_ledger::{AccountClass, DeviceLedger, OwnerKey};
        const ACCOUNT_GRANULE: u64 = 2 << 20;
        let ledger = DeviceLedger::new();
        let account = ledger
            .open(
                OwnerKey::UNNAMED,
                AccountClass::Graph { cap: 1 << 40 },
                ACCOUNT_GRANULE,
            )
            .expect("a graph account");
        // two images of 4 MiB in `f32` held in the arena (unfused): seats of several of the card's granules
        let program = computed_filters_of(256);
        let rules = Rules {
            grouping: false,
            ..Rules::ALL
        };
        let seat = |storage| {
            let plan =
                plan_of(&program, &[], Vec::new(), rules, Target::Sm86, storage).expect("a plan");
            round_up(plan.seat_bytes, GRANULE).expect("a seat")
        };
        let (exact, half) = (seat(kernels::Stored::F32), seat(kernels::Stored::F16));
        assert!(
            half < exact,
            "the half seat is the smaller: {half} against {exact}"
        );
        let seats = 7_u64;
        let span = 3 * GRANULE;
        for (from, to) in [(exact, half), (half, exact)] {
            // the begin, as `begin` charges it
            let grant = account.request(from * seats + span).expect("granted");
            let mut charge = grant.bytes() - span;
            account.mapped(grant);
            // the precision plan's storage word
            charge = recharge(&account, charge, to * seats).expect("recharged");
            if to < from {
                assert_eq!(charge, to * seats, "the charge is the half seats");
            }
            assert!(charge >= to * seats);
            assert_eq!(
                account.own_mapped(),
                span + charge,
                "the account maps the span and the charge"
            );
            // the release: the span's refund and the seats'
            account.unmapped(span);
            account.unmapped(charge);
            assert_eq!(
                account.own_mapped(),
                0,
                "the release gives everything back ({from} -> {to})"
            );
        }
    }

    /// A Conv whose filters are computed (a Relu of the weight), then a Sigmoid and a Relu into the output port: the computed filters are
    /// an arena value a kernel reads as a weight.
    fn computed_filters() -> GraphProgram {
        computed_filters_of(8)
    }

    /// [`computed_filters`] with an image of `side` by `side` pixels.
    fn computed_filters_of(side: u64) -> GraphProgram {
        let image: &[u64] = &[1, 16, side, side];
        written_program(
            &[
                &[1, 8, side + 2, side + 2],
                &[16, 8, 3, 3],
                &[16],
                &[16, 8, 3, 3],
                image,
                image,
                image,
            ],
            2,
            vec![
                (GraphOp::Relu, vec![1]),
                (
                    GraphOp::Conv {
                        group: 1,
                        kernel: [3, 3],
                        pads: [0; 4],
                        strides: [1, 1],
                        dilations: [1, 1],
                    },
                    vec![0, 3, 2],
                ),
                (GraphOp::Sigmoid, vec![4]),
                (GraphOp::Relu, vec![5]),
            ],
        )
    }

    /// **The storage word states a width exactly on the dispatches that write a float arena value** (the ADR-0050 amendment of 2026-12-02,
    /// on this backend's lists): under storage `1` the Conv and the Sigmoid, whose results lie between two steps, state `2`; the Relu of the
    /// weight states nothing (its result is the Conv's filters, which the kernel reads as `f32`), nor does the dispatch that writes the output
    /// port, nor one that writes an integer value. The half plan holds those two values as binary16 and no other, and its arena is smaller.
    /// Under storage `0` no dispatch states a width and the plan is the one before the word: the same places, groups and seat.
    ///
    /// **Mutation.** State a width on the port's or the weight's writer, read an integer value as half, state one under storage `0`, or
    /// leave the arena at its `f32` size: an assertion fails.
    #[test]
    fn the_storage_word_states_a_width_on_the_float_arena_writers_alone() {
        let program = computed_filters();
        let fused = fuse_views(&program).expect("a list");
        let views = views_of(&program, &fused);
        let half = half_values(&program, &fused.arena, &views);
        assert_eq!(half.iter().copied().collect::<Vec<_>>(), [4, 5]);
        let mut stated = stated_steps(&program, &fused);
        state_widths(
            stated.iter_mut().map(|stated| &mut stated.step),
            &half,
            &fused.arena,
        );
        assert_eq!(
            stated
                .iter()
                .map(|stated| (stated.step.write, stated.step.stored_width))
                .collect::<Vec<_>>(),
            [
                (Some(3), None),
                (Some(4), Some(2)),
                (Some(5), Some(2)),
                (Some(6), None)
            ]
        );
        // storage 0 states nothing
        let mut exact = stated_steps(&program, &fused);
        state_widths(
            exact.iter_mut().map(|stated| &mut stated.step),
            &BTreeSet::new(),
            &fused.arena,
        );
        assert!(
            exact
                .iter()
                .all(|stated| stated.step.stored_width.is_none())
        );
        // an integer value between two steps is no float: no width
        let mut integer = program.clone();
        integer.dtypes[5] = 98;
        let fused_integer = fuse_views(&integer).expect("a list");
        let half_integer = half_values(&integer, &fused_integer.arena, &views);
        assert_eq!(half_integer.iter().copied().collect::<Vec<_>>(), [4]);
        // the plans: storage 0 is the plan before the word; storage 1 holds the two values as binary16 in a smaller arena
        let rules = Rules {
            grouping: false,
            ..Rules::ALL
        };
        let f32_plan = plan_of(
            &program,
            &[],
            Vec::new(),
            rules,
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        let half_plan = plan_of(
            &program,
            &[],
            Vec::new(),
            rules,
            Target::Sm86,
            kernels::Stored::F16,
        )
        .expect("a plan");
        assert!(f32_plan.half.is_empty());
        assert_eq!(half_plan.half.iter().copied().collect::<Vec<_>>(), [4, 5]);
        assert_eq!(
            (0..7)
                .map(|value| half_plan.stored(value))
                .collect::<Vec<_>>(),
            [
                kernels::Stored::F32,
                kernels::Stored::F32,
                kernels::Stored::F32,
                kernels::Stored::F32,
                kernels::Stored::F16,
                kernels::Stored::F16,
                kernels::Stored::F32
            ]
        );
        assert!(
            half_plan.fused.arena.arena_bytes_per_seat < f32_plan.fused.arena.arena_bytes_per_seat,
            "half {} against f32 {}",
            half_plan.fused.arena.arena_bytes_per_seat,
            f32_plan.fused.arena.arena_bytes_per_seat
        );
        // the whole planner under storage 0: the same plan as a plan made before the word (every rule)
        let before = plan_of(
            &program,
            &[],
            Vec::new(),
            Rules::ALL,
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        let grouped = plan_of(
            &program,
            &[],
            Vec::new(),
            Rules::ALL,
            Target::Sm86,
            kernels::Stored::F16,
        )
        .expect("a plan");
        assert!(before.half.is_empty() && !grouped.half.contains(&3));
        assert!(
            grouped.fused.arena.arena_bytes_per_seat <= before.fused.arena.arena_bytes_per_seat
        );
    }

    /// A `[1, 8, 10, 10]` input through a 3x3 Conv of 16 filters, a scale a filter, a hard swish (the hard sigmoid and the product with what
    /// it read) and a last node `last` over the swish.
    fn conv_and_swish(last: GraphOp) -> GraphProgram {
        let image: &[u64] = &[1, 16, 8, 8];
        written_program(
            &[
                &[1, 8, 10, 10],
                &[16, 8, 3, 3],
                &[16],
                &[1, 16, 1, 1],
                image,
                image,
                image,
                image,
                image,
            ],
            3,
            vec![
                (
                    GraphOp::Conv {
                        group: 1,
                        kernel: [3, 3],
                        pads: [0; 4],
                        strides: [1, 1],
                        dilations: [1, 1],
                    },
                    vec![0, 1, 2],
                ),
                (GraphOp::Mul, vec![4, 3]),
                (
                    GraphOp::HardSigmoid {
                        alpha: 0x3E2A_AAAB,
                        beta: 0x3F00_0000,
                    },
                    vec![5],
                ),
                (GraphOp::Mul, vec![5, 6]),
                (last, vec![7]),
            ],
        )
    }

    /// **A Conv and the elementwise dispatches behind it are one launch, decided at the load** (the ADR-0045 amendment of 2026-11-30, grouped
    /// steps, with this backend's `takes`): a Conv, a scale a filter, a hard swish and a Relu are five dispatches and one group; its chain names
    /// the Conv's result and the scale as its two inputs, holds the scaled value in a register for the product, and classes the scale as one
    /// value a filter; the four results the group does not store have no place. With an `erf` last the epilogue takes it too (the Conv and
    /// four members). A load that groups nothing keeps five dispatches, and a seat no larger.
    ///
    /// **Mutation.** Number a held result by its member instead of its step, read the last result as a held one, class the scale as the
    /// output's shape, keep an `erf` out of an epilogue, or leave a result the group does not store in the plan: an assertion fails.
    #[test]
    fn a_conv_and_the_dispatches_behind_it_are_one_group() {
        let step = |op, lhs, rhs| kernels::ChainStep { op, lhs, rhs };
        let hard = kernels::ChainOp::HardSigmoid {
            alpha: 0x3E2A_AAAB,
            beta: 0x3F00_0000,
        };
        let (acc, input) = (kernels::ChainSrc::Acc, kernels::ChainSrc::In);
        let program = conv_and_swish(GraphOp::Relu);
        let plan = plan_of(
            &program,
            &[],
            Vec::new(),
            Rules::ALL,
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        let [group] = plan.groups.as_slice() else {
            panic!("{} groups", plan.groups.len());
        };
        assert!(group.head);
        assert_eq!(
            group
                .members
                .iter()
                .map(|member| member.step)
                .collect::<Vec<_>>(),
            [0, 1, 2, 3, 4]
        );
        assert_eq!(group.shape, 4, "the chain is read on the Conv's result");
        assert_eq!(
            plan.unstored.iter().copied().collect::<Vec<_>>(),
            [4, 5, 6, 7]
        );
        assert!(
            place(&plan, 5).is_err(),
            "a result the group holds in a register has no place"
        );
        let out = [1, 16, 8, 8];
        let forms = |program: &GraphProgram| -> Vec<Option<Ew>> {
            program
                .nodes
                .iter()
                .map(|node| {
                    let operands: Vec<Vec<u64>> = node
                        .operands
                        .iter()
                        .map(|value| program.max_dims(*value).unwrap())
                        .collect();
                    chain_form(&node.op, &operands, &out)
                })
                .collect()
        };
        let chain = group_chain(&group.members, &forms(&program), &group.values, &out, true)
            .expect("the group's chain");
        assert_eq!(
            chain.inputs,
            [
                (GroupInput::Head, [1, 1024, u32::MAX]),
                (
                    GroupInput::Memory {
                        member: 1,
                        operand: 1
                    },
                    [64, 16, u32::MAX]
                )
            ]
        );
        assert_eq!(
            chain.steps,
            [
                step(kernels::ChainOp::Mul, input(0), input(1)),
                step(hard, acc, acc),
                step(kernels::ChainOp::Mul, kernels::ChainSrc::Step(0), acc),
                step(kernels::ChainOp::Relu, acc, acc),
            ]
        );
        assert_eq!(
            chain.tail,
            Some(vec![
                conv_mma::TailInput::Conv,
                conv_mma::TailInput::Channel
            ])
        );
        // the same members with no Conv before them are a chain of their own: the first operand is then memory too
        let alone = group_chain(
            &group.members[1..],
            &forms(&program)[1..],
            &group.values[1..],
            &out,
            false,
        );
        assert!(
            alone.is_none(),
            "a member's operand names a member before the chain"
        );
        // an erf is a step of an epilogue as any other (the GELU after a pointwise Conv): the group takes it
        let erf = conv_and_swish(GraphOp::Erf);
        let plan = plan_of(
            &erf,
            &[],
            Vec::new(),
            Rules::ALL,
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(plan.groups[0].members.len(), 5);
        assert_eq!(
            plan.unstored.iter().copied().collect::<Vec<_>>(),
            [4, 5, 6, 7]
        );
        // a load that groups nothing
        let ungrouped = plan_of(
            &program,
            &[],
            Vec::new(),
            Rules {
                grouping: false,
                ..Rules::ALL
            },
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        assert!(ungrouped.groups.is_empty() && ungrouped.unstored.is_empty());
        assert!(place(&ungrouped, 5).is_ok());
        let grouped = plan_of(
            &program,
            &[],
            Vec::new(),
            Rules::ALL,
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        assert!(grouped.input_at <= ungrouped.input_at);
    }

    /// **A member that reads the stream through a view is a member all the same, and the view has no place either**: a Conv, an Identity of
    /// its result (a view, no dispatch) and a Relu of the view are one group; the Conv's result and its view are both results no dispatch
    /// stores, so the Relu's own dispatch, which a binding writes before the group's launch is made of it, names no place of the plan.
    ///
    /// **Mutation.** Leave the view out of the unstored results: the last assertion fails (a binding would be refused its place).
    #[test]
    fn a_member_reads_the_stream_through_a_view() {
        let image: &[u64] = &[1, 16, 8, 8];
        let program = written_program(
            &[
                &[1, 8, 10, 10],
                &[16, 8, 3, 3],
                &[16],
                image,
                image,
                image,
                image,
            ],
            2,
            vec![
                (
                    GraphOp::Conv {
                        group: 1,
                        kernel: [3, 3],
                        pads: [0; 4],
                        strides: [1, 1],
                        dilations: [1, 1],
                    },
                    vec![0, 1, 2],
                ),
                (GraphOp::Identity, vec![3]),
                (GraphOp::Relu, vec![4]),
                (GraphOp::Sigmoid, vec![5]),
            ],
        );
        let plan = plan_of(
            &program,
            &[],
            Vec::new(),
            Rules::ALL,
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        let [group] = plan.groups.as_slice() else {
            panic!("{} groups", plan.groups.len());
        };
        assert!(group.head);
        assert_eq!(
            group.members.len(),
            3,
            "the Conv, the Relu of its view, the Sigmoid"
        );
        assert_eq!(group.values[1], [4], "the Relu reads the view");
        // every value a member's own dispatch names is a place of the plan or a result no dispatch stores
        // (a written program places no weight: values 1 and 2 are left out)
        let named = group.values.iter().flatten().copied().chain([3, 4, 5]);
        for value in named.filter(|value| !(1..=2).contains(value)) {
            assert!(
                plan.unstored.contains(&value) || place(&plan, value).is_ok(),
                "value {value} has no place and is not known as unstored"
            );
        }
        assert_eq!(plan.unstored.iter().copied().collect::<Vec<_>>(), [3, 4, 5]);
    }

    /// **A one-row Conv and the erf GELU on the Squeeze of its row are one group** (the ADR-0045 amendment of 2026-12-01, a group across
    /// axes of one): a `[1, 8, 1, 12]` input, a pointwise Conv to `[1, 16, 1, 12]`, a Squeeze to `[1, 16, 12]`, then `x / s`, `erf`, `+ c`,
    /// `x *`, `* h` and a product by a `[16, 1]` scale, as Supertonic-3's estimator. The six elementwise steps are the Conv's epilogue, the
    /// chain read on the Conv's own dimensions: its inputs are the Conv's result, three values and one value a filter, and an `erf` is among
    /// its steps.
    ///
    /// **Mutation.** Read the chain on the last member's dimensions (`[1, 16, 12]`), refuse an `erf` in an epilogue, or compare the
    /// dimensions as written in the planner: no group, or no tail.
    #[test]
    fn a_one_row_conv_takes_the_gelu_on_its_squeeze() {
        let row: &[u64] = &[1, 16, 12];
        let program = written_program(
            &[
                &[1, 8, 1, 12],
                &[16, 8, 1, 1],
                &[16],
                &[1],
                &[1],
                &[1],
                &[16, 1],
                &[1, 16, 1, 12],
                row,
                row,
                row,
                row,
                row,
                row,
                row,
            ],
            6,
            vec![
                (
                    GraphOp::Conv {
                        group: 1,
                        kernel: [1, 1],
                        pads: [0; 4],
                        strides: [1, 1],
                        dilations: [1, 1],
                    },
                    vec![0, 1, 2],
                ),
                (GraphOp::Squeeze { axes: vec![2] }, vec![7]),
                (GraphOp::Div, vec![8, 3]),
                (GraphOp::Erf, vec![9]),
                (GraphOp::Add, vec![10, 4]),
                (GraphOp::Mul, vec![8, 11]),
                (GraphOp::Mul, vec![12, 5]),
                (GraphOp::Mul, vec![13, 6]),
            ],
        );
        let plan = plan_of(
            &program,
            &[],
            Vec::new(),
            Rules::ALL,
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        let [group] = plan.groups.as_slice() else {
            panic!("{} groups", plan.groups.len());
        };
        assert!(group.head);
        assert_eq!(group.members.len(), 7, "the Conv and six elementwise steps");
        assert_eq!(group.shape, 7, "the chain is read on the Conv's result");
        let stated = stated_steps(&program, &plan.fused);
        let forms: Vec<Option<Ew>> = group
            .members
            .iter()
            .map(|member| {
                let node = &program.nodes[stated[member.step].node.expect("a node")];
                let operands: Vec<Vec<u64>> = node
                    .operands
                    .iter()
                    .map(|value| program.max_dims(*value).unwrap())
                    .collect();
                chain_form(&node.op, &operands, &program.max_dims(node.result).unwrap())
            })
            .collect();
        let chain = group_chain(
            &group.members,
            &forms,
            &group.values,
            &program.max_dims(group.shape).unwrap(),
            true,
        )
        .expect("the group's chain");
        assert_eq!(
            chain.tail,
            Some(vec![
                conv_mma::TailInput::Conv,
                conv_mma::TailInput::Scalar,
                conv_mma::TailInput::Scalar,
                conv_mma::TailInput::Scalar,
                conv_mma::TailInput::Channel,
            ])
        );
        assert!(
            chain
                .steps
                .iter()
                .any(|step| step.op == kernels::ChainOp::Erf)
        );
        // read on the last member's dimensions, the chain has no tail
        assert!(group_chain(&group.members, &forms, &group.values, row, true).is_none());
    }

    /// **A Pad before a Conv is the Conv's padding** (the ADR-0045 amendment of 2026-11-30, a Pad is its Conv's padding, with this backend's
    /// `takes`): a Pad by `+0.0` of one row above, two columns left, three rows below and four columns right before a 3x3 Conv is no step of
    /// the list the load runs; the Conv reads the Pad's input with that padding, and still takes the Relu behind it. A load that folds nothing
    /// keeps the Pad. A 1x1 Conv (the pointwise kernel reads no padding), a row Conv, and a Pad by its border before the dense kernel keep
    /// theirs; a Pad by its border before a Conv of the general kernel and a Pad of one row of `[N, C, W]` read through its view are taken.
    ///
    /// **Mutation.** Keep the Pad's step in the list, leave the Conv reading the Pad's result, take a Pad by its border before a kernel with no
    /// edge form, refuse the one row of three axes, or take a fold whose Conv would run another kernel than over the padded tensor: an
    /// assertion fails.
    #[test]
    fn a_pad_before_a_conv_is_the_convs_padding() {
        let conv = |kernel: [u64; 2]| GraphOp::Conv {
            group: 1,
            kernel,
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
        };
        let pad = |edge: bool| GraphOp::Pad {
            pads: vec![0, 0, 1, 2, 0, 0, 3, 4],
            edge,
            value: 0,
        };
        let padded = |edge: bool, kernel: [u64; 2], out: &[u64]| {
            written_program(
                &[
                    &[1, 8, 10, 10],
                    &[16, 8, kernel[0], kernel[1]],
                    &[16],
                    &[1, 8, 14, 16],
                    out,
                    out,
                ],
                2,
                vec![
                    (pad(edge), vec![0]),
                    (conv(kernel), vec![3, 1, 2]),
                    (GraphOp::Relu, vec![4]),
                ],
            )
        };
        let program = padded(false, [3, 3], &[1, 16, 12, 14]);
        let plan = plan_of(
            &program,
            &[],
            Vec::new(),
            Rules::ALL,
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        assert_eq!(
            plan.pads.iter().collect::<Vec<_>>(),
            [(
                &1,
                &FoldedPad {
                    pads: [1, 2, 3, 4],
                    edge: false
                }
            )],
            "the Conv's node and its padding, top, left, bottom, right"
        );
        let steps: Vec<(usize, Vec<u32>)> = plan
            .fused
            .steps
            .iter()
            .filter_map(|step| match step {
                FusedStep::Node { node, reads, .. } => Some((*node, reads.clone())),
                FusedStep::PortCopy { .. } => None,
            })
            .collect();
        assert_eq!(steps, [(1, vec![0, 1, 2]), (2, vec![4])]);
        assert_eq!(plan.groups.len(), 1, "the folded Conv still takes its Relu");
        assert!(plan.groups[0].head);
        // a load that folds nothing
        let unfolded = plan_of(
            &program,
            &[],
            Vec::new(),
            Rules {
                folding: false,
                ..Rules::ALL
            },
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        assert!(unfolded.pads.is_empty());
        assert_eq!(unfolded.fused.steps.len(), 3);
        // the Pads that stay
        let pads_of = |program: &GraphProgram| {
            plan_of(
                program,
                &[],
                Vec::new(),
                Rules::ALL,
                Target::Sm86,
                kernels::Stored::F32,
            )
            .expect("a plan")
            .pads
            .len()
        };
        assert_eq!(
            pads_of(&padded(true, [3, 3], &[1, 16, 12, 14])),
            0,
            "a border before the dense kernel"
        );
        assert_eq!(
            pads_of(&padded(false, [1, 1], &[1, 16, 14, 16])),
            0,
            "a 1x1 Conv"
        );
        let fold = |pads: [u64; 4], edge: bool| PadFold {
            pad: 0,
            conv: 1,
            source: 0,
            pads,
            edge,
        };
        // the row kernel: 512 channels by three taps over one row, padded on the left and the right
        assert!(!conv_takes_a_pad(
            &conv([1, 3]),
            &fold([0, 1, 0, 1], false),
            &[1, 512, 1, 98],
            &[1, 512, 1, 96],
            &[1, 2048, 1, 96],
        ));
        // the same Conv over few channels runs the dense kernel either way
        assert!(conv_takes_a_pad(
            &conv([1, 3]),
            &fold([0, 1, 0, 1], false),
            &[1, 8, 1, 98],
            &[1, 8, 1, 96],
            &[1, 16, 1, 96],
        ));
        // one row of three axes is read as the row the Conv reads through its view
        assert!(conv_takes_a_pad(
            &conv([1, 3]),
            &fold([0, 1, 0, 1], false),
            &[1, 8, 1, 98],
            &[1, 8, 96],
            &[1, 16, 1, 96],
        ));
        // the Conv's own read of three axes is no plane a kernel reads
        assert!(!conv_takes_a_pad(
            &conv([1, 3]),
            &fold([0, 1, 0, 1], false),
            &[1, 8, 98],
            &[1, 8, 96],
            &[1, 16, 96],
        ));
        // a border before a 3x5 Conv of two groups, which runs the general kernel: its edge form
        let grouped = GraphOp::Conv {
            group: 2,
            kernel: [3, 5],
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
        };
        assert!(conv_takes_a_pad(
            &grouped,
            &fold([1, 2, 3, 4], true),
            &[1, 8, 14, 16],
            &[1, 8, 10, 10],
            &[1, 16, 12, 12],
        ));
        // a border before the row kernel's Conv, before a one-group Conv the matrix unit may run, before the depthwise kernel of several
        // output rows: none has the edge form
        assert!(!conv_takes_a_pad(
            &conv([1, 3]),
            &fold([0, 1, 0, 1], true),
            &[1, 512, 1, 98],
            &[1, 512, 96],
            &[1, 2048, 1, 96],
        ));
        assert!(!conv_takes_a_pad(
            &conv([5, 5]),
            &fold([2, 2, 2, 2], true),
            &[1, 8, 14, 14],
            &[1, 8, 10, 10],
            &[1, 16, 10, 10],
        ));
        let depthwise = |rows: u64| GraphOp::Conv {
            group: 8,
            kernel: [rows, 5],
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
        };
        assert!(!conv_takes_a_pad(
            &depthwise(5),
            &fold([2, 2, 2, 2], true),
            &[1, 8, 14, 14],
            &[1, 8, 10, 10],
            &[1, 8, 10, 10],
        ));
        assert!(!conv_takes_a_pad(
            &GraphOp::Relu,
            &fold([1, 2, 3, 4], false),
            &[1, 8, 14, 16],
            &[1, 8, 10, 10],
            &[1, 16, 12, 14],
        ));
    }

    /// **The estimator's cross-attention key is one gather** (the shared `compose_copies`, with this backend's [`composed_take`]): a `[2, 5, 8]`
    /// value split on its last axis, each half unsqueezed to `[1, 2, 5, 4]`, joined on axis 0 and swapped on its last two axes, is one
    /// composed copy at the Transpose's entry of the stated list, reading the split's source; both Slices and both parts are elided, their
    /// results have no place, and the plan's arena is no larger, under `f32` and under half storage. A load without the rule composes nothing.
    /// [`composed_gather`] drops the unit axes into the first wide axis's table and refuses a fifth wide axis.
    ///
    /// **Mutation.** Leave a part's launch in the list, let the composed copy read the Concat's result, or keep a unit axis's offset out of the
    /// tables: an assertion fails.
    #[test]
    fn a_split_joined_and_swapped_is_one_gather() {
        let program = written_program(
            &[
                &[2, 5, 8],
                &[2, 5, 8],
                &[2, 5, 4],
                &[2, 5, 4],
                &[1, 2, 5, 4],
                &[1, 2, 5, 4],
                &[2, 2, 5, 4],
                &[2, 2, 4, 5],
                &[2, 2, 4, 5],
            ],
            0,
            vec![
                (GraphOp::Mul, vec![0, 0]),
                (
                    GraphOp::Slice {
                        starts: vec![0],
                        ends: vec![4],
                        axes: vec![2],
                        steps: vec![1],
                    },
                    vec![1],
                ),
                (
                    GraphOp::Slice {
                        starts: vec![4],
                        ends: vec![8],
                        axes: vec![-1],
                        steps: vec![1],
                    },
                    vec![1],
                ),
                (GraphOp::Unsqueeze { axes: vec![0] }, vec![2]),
                (GraphOp::Unsqueeze { axes: vec![0] }, vec![3]),
                (GraphOp::Concat { axis: 0 }, vec![4, 5]),
                (
                    GraphOp::Transpose {
                        perm: vec![0, 1, 3, 2],
                    },
                    vec![6],
                ),
                (GraphOp::Relu, vec![7]),
            ],
        );
        let plan_with = |composing: bool, storage: kernels::Stored| {
            plan_of(
                &program,
                &[],
                Vec::new(),
                Rules {
                    composing,
                    ..Rules::ALL
                },
                Target::Sm121a,
                storage,
            )
            .expect("a plan")
        };
        for storage in [kernels::Stored::F32, kernels::Stored::F16] {
            let (composed, kept) = (plan_with(true, storage), plan_with(false, storage));
            // the stated list: the Mul, the two Slices, the two parts, the Transpose, the Relu
            let [(at, copy)] = composed.composed.iter().collect::<Vec<_>>()[..] else {
                panic!("{storage:?}: {:?}", composed.composed);
            };
            assert_eq!((*at, copy.at, copy.source, copy.result), (5, 5, 1, 7));
            assert!(
                [1, 2, 3, 4].iter().all(|at| composed.elided.contains(at)),
                "{storage:?}: {:?}",
                composed.elided
            );
            assert!(
                [2, 3, 4, 5, 6]
                    .iter()
                    .all(|value| composed.unstored.contains(value)),
                "{storage:?}: {:?}",
                composed.unstored
            );
            assert!(
                composed.fused.arena.arena_bytes_per_seat <= kept.fused.arena.arena_bytes_per_seat
            );
            assert!(kept.composed.is_empty());
            assert_eq!(composed.stored(1), composed.stored(7), "{storage:?}");
            // element (p, b, d, t) of the key is the source's (b, t, 4 p + d)
            let (words, total, tables) = composed_gather(copy).expect("a gather");
            assert_eq!((words, total), ([2, 4, 5], 80));
            let read = |at: [usize; 4]| -> u32 { (0..4).map(|axis| tables[axis][at[axis]]).sum() };
            for (p, b, d, t) in [(0, 0, 0, 0), (1, 0, 2, 3), (1, 1, 3, 4), (0, 1, 1, 2)] {
                assert_eq!(
                    read([p, b, d, t]),
                    u32::try_from(b * 40 + t * 8 + 4 * p + d).unwrap()
                );
            }
        }
        // the unit axes' offsets go into the first wide axis; a fifth wide axis is refused
        let copy = |tables: Vec<Vec<u64>>| ComposedCopy {
            at: 0,
            source: 0,
            result: 1,
            tables,
        };
        let (words, total, tables) =
            composed_gather(&copy(vec![vec![7], vec![0, 1], vec![3], vec![0, 10, 20]])).unwrap();
        assert_eq!((words, total), ([1, 2, 3], 6));
        assert_eq!(tables, [vec![0], vec![0], vec![10, 11], vec![0, 10, 20]]);
        assert!(composed_gather(&copy(vec![vec![0, 1]; 5])).is_none());
        assert!(composed_gather(&copy(vec![vec![0, kernels::ELEMENT_LIMIT]])).is_none());
    }

    /// **A layer norm between two swaps of the last two axes is one launch over the channels** (the shared `fold_channel_norms`, with this
    /// backend's [`columns_take`]): Supertonic-3's `Transpose -> LayerNorm -> Transpose` over `[1, C, 160]` with a scale and a bias, behind a
    /// Mul and before a Relu, is one step of the norm's node at the second Transpose's place, reading the Mul's result, the scale and the bias
    /// and writing the second Transpose's result, under `f32` and under half storage; neither Transpose is a step, the Relu is no member of a
    /// group with it, and the plan's arena is no larger. A load without the rule keeps the three steps; 1,024 channels (past the columns
    /// kernel's tile) and a row of 96 (below its gate, `kernels::LAYERNORM_COLUMNS_MIN_W`) keep them too.
    ///
    /// **Mutation.** Leave a Transpose in the list, let the folded step read the norm's input, take any channel count, or let the folded norm
    /// head a group: an assertion fails.
    #[test]
    fn a_norm_between_two_swaps_is_one_launch_over_the_channels() {
        let program = |c: u64, w: u64| {
            written_program(
                &[
                    &[1, c, w],
                    &[c],
                    &[c],
                    &[1, c, w],
                    &[1, w, c],
                    &[1, w, c],
                    &[1, c, w],
                    &[1, c, w],
                ],
                2,
                vec![
                    (GraphOp::Mul, vec![0, 0]),
                    (
                        GraphOp::Transpose {
                            perm: vec![0, 2, 1],
                        },
                        vec![3],
                    ),
                    (
                        GraphOp::LayerNorm {
                            epsilon: 1e-6_f32.to_bits(),
                        },
                        vec![4, 1, 2],
                    ),
                    (
                        GraphOp::Transpose {
                            perm: vec![0, 2, 1],
                        },
                        vec![5],
                    ),
                    (GraphOp::Relu, vec![6]),
                ],
            )
        };
        let plan_with = |program: &GraphProgram, norms: bool, storage: kernels::Stored| {
            plan_of(
                program,
                &[],
                Vec::new(),
                Rules {
                    norms,
                    ..Rules::ALL
                },
                Target::Sm121a,
                storage,
            )
            .expect("a plan")
        };
        let nodes_of = |plan: &Plan| -> Vec<(usize, Vec<u32>, u32)> {
            plan.fused
                .steps
                .iter()
                .filter_map(|step| match step {
                    FusedStep::Node {
                        node, reads, write, ..
                    } => Some((*node, reads.clone(), *write)),
                    FusedStep::PortCopy { .. } => None,
                })
                .collect()
        };
        for storage in [kernels::Stored::F32, kernels::Stored::F16] {
            let (folded, kept) = (
                plan_with(&program(512, 160), true, storage),
                plan_with(&program(512, 160), false, storage),
            );
            assert_eq!(folded.norms, BTreeSet::from([2]), "{storage:?}");
            assert_eq!(
                nodes_of(&folded),
                [(0, vec![0, 0], 3), (2, vec![3, 1, 2], 6), (4, vec![6], 7)],
                "{storage:?}"
            );
            assert!(folded.groups.is_empty(), "{storage:?}: {:?}", folded.groups);
            assert!(
                folded.fused.arena.arena_bytes_per_seat <= kept.fused.arena.arena_bytes_per_seat
            );
            assert!(kept.norms.is_empty());
            assert_eq!(nodes_of(&kept).len(), 5);
            assert!(
                plan_with(&program(1024, 160), true, storage)
                    .norms
                    .is_empty()
            );
            // a row below the columns kernel's gate keeps its swaps
            assert!(plan_with(&program(512, 96), true, storage).norms.is_empty());
        }
        assert!(!columns_take(&[2, 512, 96]));
        assert!(columns_take(&[1, 512, 160]));
        assert!(columns_take(&[2, 512, 160]));
        assert!(!columns_take(&[1, 512, 159]));
        assert!(columns_take(&[1, 1, 256]));
        assert!(!columns_take(&[1, 513, 160]));
        assert!(!columns_take(&[0, 512, 160]));
        assert!(!columns_take(&[1, 1, 512, 160]));
    }

    /// **A border Pad before Supertonic-3's one-row depthwise Conv is the Conv's padding** (the ADR-0045 amendment of 2026-11-30, a Pad is its
    /// Conv's padding; the estimator's 28 `Pad(edge) -> depthwise Conv`): `[1, 512, W]` padded by its border sixteen positions either side,
    /// read through an Unsqueeze as `[1, 512, 1, W + 32]` by a depthwise `[1, 5]` Conv at dilation 8, is no step of the list the load runs; the
    /// Conv reads `[1, 512, W]` with the padding `[0, 16, 0, 16]` by its border, and still takes the Relu behind it. The same Pad before a Conv
    /// that pads by its own is the planner's refusal (zeros outside a border are no border), and the Pad stays.
    ///
    /// **Mutation.** Refuse a source of three axes, refuse the border before the general kernel, carry the fold without its border, or take
    /// the Conv's own padding beside a border: an assertion fails.
    #[test]
    fn a_border_pad_before_the_voices_depthwise_conv_is_its_padding() {
        let program = |own: u64| {
            written_program(
                &[
                    &[1, 512, 96],
                    &[512, 1, 1, 5],
                    &[512],
                    &[1, 512, 128],
                    &[1, 512, 1, 128],
                    &[1, 512, 1, 96 + 2 * own],
                    &[1, 512, 1, 96 + 2 * own],
                ],
                2,
                vec![
                    (
                        GraphOp::Pad {
                            pads: vec![0, 0, 16, 0, 0, 16],
                            edge: true,
                            value: 0,
                        },
                        vec![0],
                    ),
                    (GraphOp::Unsqueeze { axes: vec![2] }, vec![3]),
                    (
                        GraphOp::Conv {
                            group: 512,
                            kernel: [1, 5],
                            pads: [0, own, 0, own],
                            strides: [1, 1],
                            dilations: [1, 8],
                        },
                        vec![4, 1, 2],
                    ),
                    (GraphOp::Relu, vec![5]),
                ],
            )
        };
        let plan_with = |program: &GraphProgram, folding: bool| {
            plan_of(
                program,
                &[],
                Vec::new(),
                Rules {
                    folding,
                    ..Rules::ALL
                },
                Target::Sm121a,
                kernels::Stored::F32,
            )
            .expect("a plan")
        };
        let plan = plan_with(&program(0), true);
        assert_eq!(
            plan.pads.iter().collect::<Vec<_>>(),
            [(
                &2,
                &FoldedPad {
                    pads: [0, 16, 0, 16],
                    edge: true
                }
            )]
        );
        let conv_reads = plan.fused.steps.iter().find_map(|step| match step {
            FusedStep::Node { node: 2, reads, .. } => Some(reads.clone()),
            _ => None,
        });
        assert_eq!(
            conv_reads,
            Some(vec![0, 1, 2]),
            "the Conv reads the Pad's input"
        );
        assert!(
            !plan
                .fused
                .steps
                .iter()
                .any(|step| matches!(step, FusedStep::Node { node: 0, .. })),
            "the Pad is no step"
        );
        assert_eq!(plan.groups.len(), 1, "the folded Conv still takes its Relu");
        assert!(plan.groups[0].head);
        assert!(plan_with(&program(0), false).pads.is_empty());
        // a Conv with padding of its own keeps its border Pad
        assert!(plan_with(&program(1), true).pads.is_empty());
        // every dilation of the estimator, on its own word
        for dilation in [1, 2, 4, 8] {
            let conv = GraphOp::Conv {
                group: 512,
                kernel: [1, 5],
                pads: [0; 4],
                strides: [1, 1],
                dilations: [1, dilation],
            };
            let fold = PadFold {
                pad: 0,
                conv: 1,
                source: 0,
                pads: [0, 2 * dilation, 0, 2 * dilation],
                edge: true,
            };
            assert!(conv_takes_a_pad(
                &conv,
                &fold,
                &[1, 512, 1, 96 + 4 * dilation],
                &[1, 512, 96],
                &[1, 512, 1, 96],
            ));
        }
    }

    /// **A batch normalization is five steps of a chain** (the 3090's `ChainOp::SqrtPlus`, `cddf26f47`): `x - mean`, `sqrt(var + epsilon)`, the
    /// quotient of the two, the product by `scale`, the sum with `bias`, the order of `graph_batchnorm_f32` that `tests/graph_chain_batchnorm.rs` holds
    /// bit for bit; its four per-channel operands are read one value a channel, so in a Conv's epilogue each is a filter's value. A step after it
    /// reads its last step's result, and a per-channel operand of another shape refuses the form.
    ///
    /// **Mutation.** The steps in another order or reading other operands, the per-channel words of the whole tensor, a member's result taken
    /// from its first step instead of its last, or a per-channel operand of any shape taken: an assertion fails.
    #[test]
    fn a_batch_normalization_is_five_chain_steps() {
        let out = [1_u64, 16, 8, 8];
        let x = vec![1_u64, 16, 8, 8];
        let channel = vec![16_u64];
        let epsilon = 1e-5_f32.to_bits();
        let batchnorm = GraphOp::BatchNormalization { epsilon };
        let form = chain_form(
            &batchnorm,
            &[
                x.clone(),
                channel.clone(),
                channel.clone(),
                channel.clone(),
                channel.clone(),
            ],
            &out,
        )
        .expect("a batch normalization's form");
        assert_eq!(
            form.operands,
            [
                [1, 1024, u32::MAX],
                [64, 16, u32::MAX],
                [64, 16, u32::MAX],
                [64, 16, u32::MAX],
                [64, 16, u32::MAX]
            ]
        );
        assert!(
            chain_form(
                &batchnorm,
                &[
                    x.clone(),
                    vec![1, 16],
                    channel.clone(),
                    channel.clone(),
                    channel.clone()
                ],
                &out
            )
            .is_none(),
            "a per-channel operand of another shape"
        );
        // a Conv, the batch normalization of its result, a Relu of that: one epilogue
        let value = GroupSource::Value;
        let members = [
            GroupMember {
                step: 0,
                operands: vec![value(1), value(2)],
            },
            GroupMember {
                step: 1,
                operands: vec![
                    GroupSource::Member(0),
                    value(11),
                    value(12),
                    value(13),
                    value(14),
                ],
            },
            GroupMember {
                step: 2,
                operands: vec![GroupSource::Member(1)],
            },
        ];
        let values = vec![vec![1, 2], vec![3, 11, 12, 13, 14], vec![4]];
        let forms = [None, Some(form), chain_form(&GraphOp::Relu, &[x], &out)];
        let chain = group_chain(&members, &forms, &values, &out, true).expect("the group's chain");
        let step = |op, lhs, rhs| kernels::ChainStep { op, lhs, rhs };
        let (input, acc) = (kernels::ChainSrc::In, kernels::ChainSrc::Acc);
        assert_eq!(
            chain.steps,
            [
                step(kernels::ChainOp::Sub, input(0), input(3)),
                step(
                    kernels::ChainOp::SqrtPlus { addend: epsilon },
                    input(4),
                    input(4)
                ),
                step(kernels::ChainOp::Div, kernels::ChainSrc::Step(0), acc),
                step(kernels::ChainOp::Mul, acc, input(1)),
                step(kernels::ChainOp::Add, acc, input(2)),
                step(kernels::ChainOp::Relu, acc, acc),
            ]
        );
        assert_eq!(
            chain.tail,
            Some(vec![
                conv_mma::TailInput::Conv,
                conv_mma::TailInput::Channel,
                conv_mma::TailInput::Channel,
                conv_mma::TailInput::Channel,
                conv_mma::TailInput::Channel
            ])
        );
        // a member after it that reads the normalization's result and the Conv's: the first is the fifth step's, the second the head's input
        let both = [
            members[0].clone(),
            members[1].clone(),
            GroupMember {
                step: 2,
                operands: vec![GroupSource::Member(1), GroupSource::Member(0)],
            },
        ];
        let sum = Some(Ew::one(kernels::ChainOp::Add, vec![[1, 1024, u32::MAX]; 2]));
        let forms = [None, forms[1].clone(), sum];
        let chain = group_chain(
            &both,
            &forms,
            &[vec![1, 2], vec![3, 11, 12, 13, 14], vec![5, 3]],
            &out,
            true,
        )
        .expect("the group's chain");
        assert_eq!(
            chain.steps.last(),
            Some(&step(kernels::ChainOp::Add, acc, input(0)))
        );
    }

    /// **What the chain kernels run is this backend's word, and nothing else is taken**: a member's result read by a later member any other way
    /// than whole and in order, a thirteenth step, a ninth input, and in an epilogue an input the tail kernel cannot index each refuse the
    /// group; the row Conv (a one-row kernel past the dense kernel's taps over a one-row input) has no epilogue and every other Conv has.
    ///
    /// **Mutation.** Drop any of the four refusals, or take the row Conv for a head: an assertion fails.
    #[test]
    fn a_group_the_kernels_do_not_run_is_not_taken() {
        let out = [1, 16, 8, 8];
        let identity = [1, 1024, u32::MAX];
        let binary = |words: [[u32; 3]; 2]| Some(Ew::one(kernels::ChainOp::Add, words.to_vec()));
        let value = GroupSource::Value;
        let member = |step: usize, operands: Vec<GroupSource>| GroupMember { step, operands };
        // two sums: the second reads the first's result and a value
        let pair = [
            member(0, vec![value(10), value(11)]),
            member(1, vec![GroupSource::Member(0), value(12)]),
        ];
        let values = vec![vec![10, 11], vec![20, 12]];
        let whole = [binary([identity; 2]), binary([identity; 2])];
        let chain = group_chain(&pair, &whole, &values, &out, false).expect("a chain");
        assert_eq!(
            (chain.inputs.len(), chain.steps.len(), &chain.tail),
            (3, 2, &None)
        );
        // the first's result read one value a filter is no register
        let by_filter = [
            binary([identity; 2]),
            binary([[64, 16, u32::MAX], identity]),
        ];
        assert!(group_chain(&pair, &by_filter, &values, &out, false).is_none());
        // a member with no form
        assert!(group_chain(&pair, &[binary([identity; 2]), None], &values, &out, false).is_none());
        // thirteen steps, and twelve
        let long = |count: usize| -> (Vec<GroupMember>, Vec<Option<Ew>>, Vec<Vec<u32>>) {
            let members = (0..count)
                .map(|at| {
                    member(
                        at,
                        if at == 0 {
                            vec![value(10), value(10)]
                        } else {
                            vec![GroupSource::Member(at - 1), value(10)]
                        },
                    )
                })
                .collect();
            (
                members,
                vec![binary([identity; 2]); count],
                (0..count).map(|_| vec![10, 10]).collect(),
            )
        };
        let (members, forms, read) = long(CHAIN_MAX_STEPS);
        assert!(group_chain(&members, &forms, &read, &out, false).is_some());
        let (members, forms, read) = long(CHAIN_MAX_STEPS + 1);
        assert!(group_chain(&members, &forms, &read, &out, false).is_none());
        // nine inputs, and eight
        let wide = |inputs: u32| -> (Vec<GroupMember>, Vec<Option<Ew>>, Vec<Vec<u32>>) {
            let count = (inputs - 1) as usize;
            let members = (0..count)
                .map(|at| {
                    let own = 30 + u32::try_from(at).unwrap();
                    member(
                        at,
                        if at == 0 {
                            vec![value(29), value(own)]
                        } else {
                            vec![GroupSource::Member(at - 1), value(own)]
                        },
                    )
                })
                .collect();
            (
                members,
                vec![binary([identity; 2]); count],
                (0..count)
                    .map(|at| vec![29, 30 + u32::try_from(at).unwrap()])
                    .collect(),
            )
        };
        let (members, forms, read) = wide(8);
        assert!(group_chain(&members, &forms, &read, &out, false).is_some());
        let (members, forms, read) = wide(9);
        assert!(group_chain(&members, &forms, &read, &out, false).is_none());
        // an epilogue: an operand read by a period that is no filter count
        let behind = [
            member(0, vec![value(1), value(2), value(3)]),
            member(1, vec![GroupSource::Member(0), value(12)]),
        ];
        let read = vec![vec![1, 2, 3], vec![20, 12]];
        let tail = |words: [u32; 3]| [None, binary([identity, words])];
        assert_eq!(
            group_chain(&behind, &tail([64, 16, u32::MAX]), &read, &out, true)
                .expect("a tail")
                .tail,
            Some(vec![
                conv_mma::TailInput::Conv,
                conv_mma::TailInput::Channel
            ])
        );
        assert!(group_chain(&behind, &tail([3, 7, u32::MAX]), &read, &out, true).is_none());
        // a mask over the pixels, `[1, 1, 8, 8]` against `[1, 16, 8, 8]`, is read at its image's pixel; one whose period is no image's is not
        assert_eq!(
            group_chain(&behind, &tail([1, 64, 1024]), &read, &out, true)
                .expect("a tail")
                .tail,
            Some(vec![
                conv_mma::TailInput::Conv,
                conv_mma::TailInput::Position
            ])
        );
        assert!(group_chain(&behind, &tail([1, 32, 1024]), &read, &out, true).is_none());
        assert!(group_chain(&behind, &tail([1, 64, 512]), &read, &out, true).is_none());
        // the Convs with an epilogue
        let conv = |kernel: [u64; 2]| GraphOp::Conv {
            group: 1,
            kernel,
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
        };
        assert!(conv_takes_a_tail(
            &conv([3, 3]),
            None,
            &[1, 8, 10, 10],
            &out
        ));
        assert!(conv_takes_a_tail(
            &conv([1, 1]),
            None,
            &[1, 512, 1, 96],
            &[1, 2048, 1, 96]
        ));
        assert!(!conv_takes_a_tail(
            &conv([1, 3]),
            None,
            &[1, 512, 1, 98],
            &[1, 2048, 1, 96]
        ));
        assert!(conv_takes_a_tail(
            &conv([1, 3]),
            None,
            &[1, 8, 1, 98],
            &[1, 16, 1, 96]
        ));
        assert!(!conv_takes_a_tail(
            &GraphOp::Relu,
            None,
            &[1, 8, 10, 10],
            &out
        ));
    }

    /// **A port that would start off its element width is refused at load**: a pick's `int64` result after an `f32` port of one element would start
    /// at byte 4 of the output area, where the kernel's 8-byte store faults; the same two ports the other way round start at 0 and 8.
    #[test]
    fn a_port_off_its_element_width_is_refused_by_name() {
        use tenta_schedule::graph::{Dim, GraphNode};
        let program = |outputs: Vec<u32>| GraphProgram {
            input_count: 1,
            weight_count: 0,
            dtypes: vec![66, 98, 66],
            dims: vec![
                vec![Dim::Static(1), Dim::Static(3)],
                vec![Dim::Static(1), Dim::Static(1)],
                vec![Dim::Static(1), Dim::Static(1)],
            ],
            expressions: Vec::new(),
            nodes: vec![
                GraphNode {
                    op: GraphOp::ArgMax,
                    dtype: 66,
                    operands: vec![0],
                    result: 1,
                },
                GraphNode {
                    op: GraphOp::ReduceMax,
                    dtype: 66,
                    operands: vec![0],
                    result: 2,
                },
            ],
            outputs,
            input_symbols: vec![vec![0; 2]],
            symbol_bounds: BTreeMap::new(),
            work_per_request: 0,
        };
        assert!(
            plan_of(
                &program(vec![1, 2]),
                &[],
                Vec::new(),
                Rules::ALL,
                Target::Sm86,
                kernels::Stored::F32
            )
            .is_ok()
        );
        assert!(matches!(
            plan_of(
                &program(vec![2, 1]),
                &[],
                Vec::new(),
                Rules::ALL,
                Target::Sm86,
                kernels::Stored::F32
            ),
            Err(NvidiaGraphError::Unsupported(
                "a port that does not start at a multiple of its element width"
            ))
        ));
    }

    /// **A port of bytes plans its staging after the outputs, is carried as bytes, and is refused where its table would be an output** (ADR-0045
    /// amendment of 2026-11-30, the byte input): a `[1, 3, 5, 7]` port of bytes behind a `Cast` and a Relu folds to an `f32` port; the plan keeps
    /// the float layout for the port's values (420 bytes) and gives the request's 105 bytes a part of the seat's buffer past the outputs, inside
    /// the seat; a request is held to the byte's dtype and to one byte an element. A program whose output is the `Cast`'s result folds to a port
    /// that is an output, which the plan refuses by name. The same program planned with no port of bytes has no such part.
    ///
    /// **Mutation.** Stage the bytes inside the float layout, size the part by the float tensor's bytes or by nothing, hold a request to the
    /// folded dtype, or drop the refusal: an assertion fails.
    #[test]
    fn a_port_of_bytes_plans_its_staging_and_is_carried_as_bytes() {
        use tenta_device::plugin::repr::{MutSliceRepr, SliceRepr};
        use tenta_schedule::graph::{Dim, GraphNode};
        let admitted = |outputs: Vec<u32>| GraphProgram {
            input_count: 1,
            weight_count: 0,
            dtypes: vec![BYTE_PORT_DTYPE, 66, 66],
            dims: vec![
                vec![
                    Dim::Static(1),
                    Dim::Static(3),
                    Dim::Static(5),
                    Dim::Static(7)
                ];
                3
            ],
            expressions: Vec::new(),
            nodes: vec![
                GraphNode {
                    op: GraphOp::Cast {
                        from: BYTE_PORT_DTYPE,
                        to: 66,
                    },
                    dtype: 66,
                    operands: vec![0],
                    result: 1,
                },
                GraphNode {
                    op: GraphOp::Relu,
                    dtype: 66,
                    operands: vec![1],
                    result: 2,
                },
            ],
            outputs,
            input_symbols: vec![vec![0; 4]],
            symbol_bounds: BTreeMap::new(),
            work_per_request: 0,
        };
        let fold = fold_byte_ports(&admitted(vec![2])).expect("the port folds");
        assert_eq!(fold.ports.len(), 1);
        let plan = plan_of(
            &fold.program,
            &fold.ports,
            Vec::new(),
            Rules::ALL,
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        let [byte] = &plan.bytes[..] else {
            panic!("one port of bytes");
        };
        assert_eq!(plan.layout.input_bytes, 420, "the port's values are f32");
        assert!(
            byte.staged_at >= plan.output_at + plan.layout.output_bytes,
            "the bytes are staged past the outputs"
        );
        assert_eq!(byte.staged_at % 256, 0);
        assert_eq!(
            plan.seat_bytes,
            byte.staged_at + 256,
            "105 bytes, to the granule"
        );
        // a request: the port's bytes under the byte's dtype
        let tensor = |dtype: u32| GraphTensorRepr {
            struct_size: std::mem::size_of::<GraphTensorRepr>(),
            port: 0,
            dtype,
            rank: 4,
            reserved: 0,
            shape: [1, 3, 5, 7, 0, 0, 0, 0],
            bytes: SliceRepr::empty(),
        };
        let output = GraphOutputRepr {
            struct_size: std::mem::size_of::<GraphOutputRepr>(),
            port: 0,
            dtype: 66,
            rank: 0,
            reserved: 0,
            shape: [0; 8],
            bytes: MutSliceRepr::empty(),
            written: 0,
        };
        let checked = |dtype: u32, bytes: usize| {
            let (input, mut out) = (vec![0_u8; bytes], vec![0_u8; 420]);
            check_request(
                &fold.program,
                &plan,
                &NvidiaRequestIo {
                    inputs: vec![(tensor(dtype), input.as_slice())],
                    outputs: vec![(output, out.as_mut_slice())],
                },
            )
            .is_ok()
        };
        assert!(checked(BYTE_PORT_DTYPE, 105));
        assert!(!checked(BYTE_PORT_DTYPE, 420), "one byte an element");
        assert!(!checked(66, 420), "the port is carried as bytes");
        assert!(!checked(66, 105));
        // the Cast's result as the output: the folded port would be the output
        let fold = fold_byte_ports(&admitted(vec![1]));
        assert!(
            match fold {
                Err(GraphRefusal::PortDtype { port: 0 }) => true,
                Ok(fold) => matches!(
                    plan_of(
                        &fold.program,
                        &fold.ports,
                        Vec::new(),
                        Rules::ALL,
                        Target::Sm86,
                        kernels::Stored::F32
                    ),
                    Err(NvidiaGraphError::Unsupported(
                        "an output port that is a port of bytes' table"
                    ))
                ),
                Err(_) => false,
            },
            "a table that would be the model's output is refused"
        );
        // the same program with no port of bytes plans no part for them: the seat ends where the bytes began
        let folded = fold_byte_ports(&admitted(vec![2])).expect("the port folds");
        let plain = plan_of(
            &folded.program,
            &[],
            Vec::new(),
            Rules::ALL,
            Target::Sm86,
            kernels::Stored::F32,
        )
        .expect("a plan");
        assert!(plain.bytes.is_empty());
        assert_eq!(plain.seat_bytes, byte.staged_at);
    }

    /// **ArgMax and ReduceMax run through the graph executor and answer `GreedyPickRepr::of_row` bit for bit** (a program of the two nodes over
    /// `[rows, last]`: the index an `int64`, the value an `f32`): rows with NaN, both infinities, both zeros and ties, and the recognition head's
    /// `[160, 18385]`; each of several rows alone is the same bits as among the others. Opens the card.
    #[test]
    #[ignore = "opens the card"]
    fn the_picks_run_through_the_executor_and_follow_the_rule() {
        use tenta_device::plugin::repr::{
            GraphOutputRepr, GraphTensorRepr, GreedyPickRepr, MutSliceRepr, SliceRepr,
        };
        use tenta_schedule::graph::{Dim, GraphNode};
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let pick = |x: &[f32], rows: u64, last: u64| -> (Vec<u64>, Vec<u32>) {
            let shape = |n| vec![Dim::Static(rows), Dim::Static(n)];
            let program = Arc::new(GraphProgram {
                input_count: 1,
                weight_count: 0,
                dtypes: vec![66, 98, 66],
                dims: vec![shape(last), shape(1), shape(1)],
                expressions: Vec::new(),
                nodes: vec![
                    GraphNode {
                        op: GraphOp::ArgMax,
                        dtype: 66,
                        operands: vec![0],
                        result: 1,
                    },
                    GraphNode {
                        op: GraphOp::ReduceMax,
                        dtype: 66,
                        operands: vec![0],
                        result: 2,
                    },
                ],
                outputs: vec![1, 2],
                input_symbols: vec![vec![0; 2]],
                symbol_bounds: BTreeMap::new(),
                work_per_request: 0,
            });
            let plan = Arc::new(
                plan_of(
                    &program,
                    &[],
                    Vec::new(),
                    Rules::ALL,
                    Target::Sm86,
                    kernels::Stored::F32,
                )
                .expect("a plan"),
            );
            let mut claim = NvidiaGraphClaim {
                load: 0,
                slot: 0,
                program: Arc::clone(&program),
                plan: Arc::clone(&plan),
                weights: None,
                max_requests: 1,
                operands: GraphOperands::default(),
                run: Some(Run {
                    kernels: Kernels::build(
                        &card,
                        card_target(&card).expect("a target"),
                        GraphOperands::default(),
                    )
                    .expect("kernels"),
                    seats: vec![card.alloc(plan.seat_bytes as usize).expect("a seat")],
                    streams: vec![
                        card.create_stream(crate::driver::StreamKind::blocking())
                            .expect("a stream"),
                    ],
                    byte_tables: Vec::new(),
                    prepared: None,
                    held: Vec::new(),
                    retired: Vec::new(),
                    stored_kernels: BTreeMap::new(),
                }),
                in_flight: false,
            };
            let input: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut padded = [0_u64; 8];
            padded[0] = rows;
            padded[1] = last;
            let tensor = GraphTensorRepr {
                struct_size: std::mem::size_of::<GraphTensorRepr>(),
                port: 0,
                dtype: 66,
                rank: 2,
                reserved: 0,
                shape: padded,
                bytes: SliceRepr::empty(),
            };
            let output = |port: u32, dtype: u32| GraphOutputRepr {
                struct_size: std::mem::size_of::<GraphOutputRepr>(),
                port,
                dtype,
                rank: 0,
                reserved: 0,
                shape: [0; 8],
                bytes: MutSliceRepr::empty(),
                written: 0,
            };
            let (mut indices, mut values) =
                (vec![0_u8; rows as usize * 8], vec![0_u8; rows as usize * 4]);
            let mut io = NvidiaRequestIo {
                inputs: vec![(tensor, input.as_slice())],
                outputs: vec![
                    (output(0, 98), indices.as_mut_slice()),
                    (output(1, 66), values.as_mut_slice()),
                ],
            };
            let answers = run(&mut claim, &mut [&mut io]).expect("a run");
            assert_eq!(answers[0][0].1[..2], [rows, 1]);
            assert_eq!(answers[0][0].2, rows * 8);
            drop(io);
            (
                indices
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| u64::from_le_bytes(*c))
                    .collect(),
                values
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect(),
            )
        };
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut cases: Vec<(Vec<f32>, u64, u64)> = Vec::new();
        for last in [1_u64, 5, 33, 64, 255, 256, 257, 512] {
            let rows = 9;
            let x = (0..rows * last)
                .map(|_| match next() % 9 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => 0.0,
                    4 => -0.0,
                    5 => (next() % 3) as f32,
                    _ => (next() >> 40) as f32 / (1_u64 << 24) as f32 - 0.5,
                })
                .collect();
            cases.push((x, rows, last));
        }
        let (rows, last) = (160_u64, 18385_u64);
        let mut head: Vec<f32> = (0..rows * last)
            .map(|_| (next() >> 40) as f32 / (1_u64 << 24) as f32 * 1e-3)
            .collect();
        for r in 0..rows as usize {
            head[r * last as usize + r * 97] = 0.5 + r as f32 * 1e-3;
        }
        head[last as usize + 5] = 0.9;
        head[last as usize + 18000] = 0.9;
        for v in &mut head[3 * last as usize..4 * last as usize] {
            *v = f32::NAN;
        }
        cases.push((head, rows, last));
        for (x, rows, last) in &cases {
            let (indices, values) = pick(x, *rows, *last);
            for (r, row) in x.chunks_exact(*last as usize).enumerate() {
                let want = GreedyPickRepr::of_row(row);
                assert_eq!(
                    indices[r],
                    u64::from(want.token),
                    "index of row {r} of {rows}x{last}"
                );
                assert_eq!(values[r], want.value, "value of row {r} of {rows}x{last}");
            }
            for r in [0_usize, 3, *rows as usize - 1] {
                let row = &x[r * *last as usize..(r + 1) * *last as usize];
                let (alone_index, alone_value) = pick(row, 1, *last);
                assert_eq!(
                    (alone_index[0], alone_value[0]),
                    (indices[r], values[r]),
                    "row {r} alone"
                );
            }
        }
        assert!(cases.last().is_some_and(|(x, _, last)| {
            let (indices, _) = pick(x, 160, *last);
            indices[3] == u64::from(u32::MAX)
        }));
    }

    /// **Several requests of one call, a seat and a stream each, answer the bits of the same requests one at a time** (YuNet's real head and
    /// manifest, pseudo-random weights and four different frames, four seats): every output port of every request equal, the four seats'
    /// graphs captured on their own streams, and the frames' answers different from one another. Opens the card.
    #[test]
    #[ignore = "opens the card"]
    fn requests_on_several_seats_equal_the_same_requests_alone() {
        use tenta_device::plugin::repr::{
            GraphOutputRepr, GraphTensorRepr, MutSliceRepr, SliceRepr,
        };
        const SEATS: usize = 4;
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../crates/reference/tests/fixtures/s3-onnx/heads/yunet.bin"
        ))
        .expect("the YuNet head");
        let (descriptor, _) = profile_of(1).expect("profile");
        let (head, _) = decode_onnx_graph_head(&bytes, &descriptor, &OnnxGraphParseLimits::FIXED)
            .expect("a head");
        let program = Arc::new(
            admit(
                1,
                &head,
                &backend_realizations(NVIDIA_GRAPH_BACKEND_ID),
                SEATS as u32,
            )
            .expect("an admitted program"),
        );
        let manifest = ExecutionManifest::decode(&head.manifest).expect("a manifest");
        let span = LeafLedger::of_span(&manifest, 0)
            .expect("a ledger")
            .span_length() as usize;
        let plan = Arc::new(
            plan_of(
                &program,
                &[],
                weight_offsets(&head, &manifest).expect("offsets"),
                Rules::ALL,
                Target::Sm86,
                kernels::Stored::F32,
            )
            .expect("a plan"),
        );
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1_u64 << 24) as f32 - 0.5
        };
        let weights = card.alloc(span.max(16)).expect("weights");
        weights
            .write(
                &(0..span / 4)
                    .flat_map(|_| next().to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .expect("written");
        let claim = || {
            let seats = (0..SEATS)
                .map(|_| card.alloc(plan.seat_bytes as usize).expect("a seat"))
                .collect();
            let streams = (0..SEATS)
                .map(|_| {
                    card.create_stream(crate::driver::StreamKind::blocking())
                        .expect("a stream")
                })
                .collect();
            NvidiaGraphClaim {
                load: 0,
                slot: 0,
                program: Arc::clone(&program),
                plan: Arc::clone(&plan),
                weights: Some(weights.alias(0, weights.len()).expect("weights")),
                max_requests: SEATS as u32,
                operands: GraphOperands::default(),
                run: Some(Run {
                    kernels: Kernels::build(
                        &card,
                        card_target(&card).expect("a target"),
                        GraphOperands::default(),
                    )
                    .expect("kernels"),
                    seats,
                    streams,
                    byte_tables: Vec::new(),
                    prepared: None,
                    held: Vec::new(),
                    retired: Vec::new(),
                    stored_kernels: BTreeMap::new(),
                }),
                in_flight: false,
            }
        };
        let symbols = Symbols::new();
        let shape_of = |value: u32| program.dims_with(value, &symbols).expect("dims");
        let frames: Vec<Vec<u8>> = (0..SEATS)
            .map(|_| {
                let elements: u64 = shape_of(0).iter().product();
                (0..elements)
                    .flat_map(|_| (next() + 0.5).to_le_bytes())
                    .collect()
            })
            .collect();
        let input_shape = shape_of(0);
        let mut padded = [0_u64; 8];
        for (slot, d) in padded.iter_mut().zip(&input_shape) {
            *slot = *d;
        }
        let tensor = GraphTensorRepr {
            struct_size: std::mem::size_of::<GraphTensorRepr>(),
            port: 0,
            dtype: program.dtypes[0],
            rank: input_shape.len() as u32,
            reserved: 0,
            shape: padded,
            bytes: SliceRepr::empty(),
        };
        let outputs_of = |_: usize| -> Vec<(GraphOutputRepr, Vec<u8>)> {
            program
                .outputs
                .iter()
                .enumerate()
                .map(|(port, value)| {
                    (
                        GraphOutputRepr {
                            struct_size: std::mem::size_of::<GraphOutputRepr>(),
                            port: port as u32,
                            dtype: program.dtypes[*value as usize],
                            rank: 0,
                            reserved: 0,
                            shape: [0; 8],
                            bytes: MutSliceRepr::empty(),
                            written: 0,
                        },
                        vec![0_u8; program.bytes_with(*value, &symbols).expect("size") as usize],
                    )
                })
                .collect()
        };
        let call = |claim: &mut NvidiaGraphClaim, which: &[usize]| -> Vec<Vec<Vec<u8>>> {
            let mut buffers: Vec<Vec<(GraphOutputRepr, Vec<u8>)>> =
                which.iter().map(|k| outputs_of(*k)).collect();
            let mut ios: Vec<NvidiaRequestIo<'_>> = which
                .iter()
                .zip(buffers.iter_mut())
                .map(|(k, buffer)| NvidiaRequestIo {
                    inputs: vec![(tensor, frames[*k].as_slice())],
                    outputs: buffer
                        .iter_mut()
                        .map(|(repr, bytes)| (*repr, bytes.as_mut_slice()))
                        .collect(),
                })
                .collect();
            let mut refs: Vec<&mut NvidiaRequestIo<'_>> = ios.iter_mut().collect();
            run(claim, &mut refs).expect("a run");
            drop(ios);
            buffers
                .into_iter()
                .map(|buffer| buffer.into_iter().map(|(_, bytes)| bytes).collect())
                .collect()
        };
        let mut alone = claim();
        let solo: Vec<Vec<Vec<u8>>> = (0..SEATS)
            .map(|k| call(&mut alone, &[k]).remove(0))
            .collect();
        let mut together = claim();
        let many = call(&mut together, &(0..SEATS).collect::<Vec<_>>());
        assert_eq!(many.len(), SEATS);
        for k in 0..SEATS {
            assert!(
                solo[k] == many[k],
                "request {k} differs between alone and together"
            );
        }
        assert!(
            solo[0] != solo[1],
            "different frames must answer different bits"
        );
        let graphs = &together
            .run
            .as_ref()
            .and_then(|r| r.prepared.as_ref())
            .expect("prepared")
            .graphs;
        assert!(
            graphs.iter().all(Option::is_some),
            "each seat replays a graph of its own stream"
        );
    }

    /// **The capability row names the profile it loads and nothing else**: `f32` only, no registry code, schedule
    /// class 1, and the profile `is_graph_profile` recognises.
    #[test]
    fn the_capability_row_is_the_onnx_graph_profile_in_f32() {
        let row = capability(&profile_of(1).unwrap().1).unwrap();
        assert!(is_graph_profile(&row.profile));
        assert_eq!(
            (row.supported_encodings, row.supported_schedule_classes),
            (1, 1)
        );
        assert!(
            row.supported_registry_encodings
                .iter()
                .all(|word| *word == 0)
        );
    }

    /// **A graph handle never meets a handle of `models()`**: the tag is above any counter the model state reaches.
    #[test]
    fn graph_handles_carry_their_tag() {
        let mut state = Graphs::default();
        let (a, b) = (state.raw(), state.raw());
        assert!(is_graph_handle(a) && is_graph_handle(b) && a != b);
        assert!(!is_graph_handle(1) && !is_graph_handle(u64::from(u32::MAX)));
    }

    /// **Each refusal crosses as the status ADR-0045 gives it**: `UNSUPPORTED` only at load, `BUSY` for a held class,
    /// `DEVICE_LOST` for a card that did not complete.
    #[test]
    fn refusals_cross_as_their_status() {
        assert_eq!(
            NvidiaGraphError::Unsupported("x").status(),
            Status::UNSUPPORTED
        );
        assert_eq!(NvidiaGraphError::Busy("x").status(), Status::BUSY);
        assert_eq!(NvidiaGraphError::Invalid("x").status(), Status::INVALID);
        assert_eq!(NvidiaGraphError::Denied.status(), Status::DENIED);
        assert_eq!(
            NvidiaGraphError::Device(String::new()).status(),
            Status::DEVICE_LOST
        );
    }

    /// **The group is declared**, so the host serves graph models on this backend by the ABI's own rule.
    #[test]
    fn the_backend_declares_the_tensor_graph_group() {
        assert!(crate::plugin::capability::serves_tensor_graphs());
    }
}
