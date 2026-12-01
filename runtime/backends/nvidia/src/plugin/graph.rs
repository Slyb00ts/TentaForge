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
//! **The places of the list a binding runs are the shared planner's** (the ADR-0045 amendment of 2026-11-30, placed copies): after this
//! backend's own fusions (`fuse_chains`, `conv_tails`) the list is stated by value and `place_copies` answers the copies that go (a Slice that
//! is one run of its source's bytes, an operand of a Concat that lands as one run of the result's, as `slice_run` and `concat_part_run` say
//! them) and the arena plan of the dispatches that stay; a list with a Conv tail and no copy to place is planned as stated
//! (`plan_stated_steps`). The seat is the load's own plan, so a planned list that needs more arena than that keeps the load's places
//! (`plan_list`). Which dispatches run as one (`group_steps`) and which Pads fold (`fold_pads`) are not adopted here yet.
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
    ArenaPlan, CopyPlacement, FusedProgram, FusedStep, GraphOp, GraphProgram, GraphRefusal,
    NVIDIA_GRAPH_BACKEND_ID, PlacedCopy, PlacedStep, StagingLayout, ValueLocation, admit,
    backend_realizations, concat_part_run, fuse_views, place_copies, plan_stated_steps, slice_run,
};

/// The tag every graph handle's raw value carries, so it never meets a handle of `models()`.
const HANDLE_TAG: u64 = 1 << 62;

/// **The graph class cap** (S6 packet §8 rule 1): the device bytes of every live graph load on one card together (the
/// card's `Graph { cap }` account), a cap and not a reservation, the figure the host's `graph_class_quota` answers for a
/// GPU backend's device.
pub(crate) const NVIDIA_GRAPH_CLASS_CAP: u64 = 2 << 30;

/// The graph class cap, for the host to compare its own quota with (ADR-0045 amendment of 2026-11-01).
#[must_use]
pub const fn graph_class_cap() -> u64 {
    NVIDIA_GRAPH_CLASS_CAP
}

/// The unit a seat's answered arena is rounded to (the card's allocation granule).
const GRANULE: u64 = 2 << 20;

/// Whether a Conv multiplies `f16` operand pairs where the plan names none (the `NATIVE` choice of the activation roles): it
/// does not, the half format is asked for by name, so that what a model's pins record is what it runs.
pub(crate) const DEFAULT_CONV_HALF: bool = false;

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
    [1, 2, 3, 4, 5, 6, 7]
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
    /// Each elided view's result and the value whose bytes it is (`fuse_views`'s own rule).
    views: BTreeMap<u32, u32>,
    /// The dispatches that copy one run of bytes, as the planner's `slice_run` and `concat_part_run` say it, by `(the step of
    /// fused.steps, the dispatch of that step)` (a Concat is a dispatch an operand, every other node one). Empty on a load that
    /// places no copy.
    copies: BTreeMap<(usize, usize), PlacedCopy>,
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
/// With `placing` (every load outside a test's control) the plan names the copies that are one run of bytes ([`stated_steps`]). The shared
/// `place_copies` (the ADR-0045 amendment of 2026-11-30, placed copies) is asked at each binding, over the list that binding runs
/// ([`plan_list`]), and its plan must fit the arena of the seat the load allocates, which is this plan's.
fn plan_of(
    program: &GraphProgram,
    byte_ports: &[BytePort],
    weight_offsets: Vec<u64>,
    placing: bool,
) -> Result<Plan, NvidiaGraphError> {
    // a table's values live in the seat's copy of the inputs, which no output is read from
    if byte_ports
        .iter()
        .any(|byte| program.outputs.contains(&byte.port))
    {
        return Err(NvidiaGraphError::Unsupported(
            "an output port that is a port of bytes' table",
        ));
    }
    let fused = fuse_views(program).map_err(NvidiaGraphError::Admission)?;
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
    let views = views_of(program, &fused);
    let stated = if placing {
        stated_steps(program, &fused)
    } else {
        Vec::new()
    };
    let copies: BTreeMap<(usize, usize), PlacedCopy> = stated
        .iter()
        .filter(|(_, step)| step.copy != PlacedCopy::None)
        .map(|(name, step)| (*name, step.copy))
        .collect();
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
    Ok(Plan {
        fused,
        layout,
        weight_offsets,
        input_at,
        output_at,
        seat_bytes: seat_bytes.max(256),
        bytes,
        views,
        copies,
    })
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

/// **The dispatches [`prepare`] writes for a load, by value**, each with its `(step of fused.steps, dispatch of that step)`: a Concat is a
/// dispatch an operand, each reading its own operand's bytes alone, every other node one dispatch and a port's copy one. A Slice that takes one
/// run of its source's bytes and an operand of a Concat that lands as one run of the result's are named as the shared planner says them
/// (`slice_run` over the node's four lists entry by entry, `concat_part_run`); this backend keeps no rule of its own.
fn stated_steps(program: &GraphProgram, fused: &FusedProgram) -> Vec<((usize, usize), PlacedStep)> {
    let mut stated = Vec::with_capacity(fused.steps.len());
    for (index, step) in fused.steps.iter().enumerate() {
        match step {
            FusedStep::PortCopy { value, .. } => stated.push((
                (index, 0),
                PlacedStep {
                    reads: vec![*value],
                    write: None,
                    copy: PlacedCopy::None,
                },
            )),
            FusedStep::Node {
                node, reads, write, ..
            } => match program.nodes.get(*node).map(|node| &node.op) {
                Some(GraphOp::Concat { axis }) => {
                    for (part, operand) in reads.iter().enumerate() {
                        stated.push((
                            (index, part),
                            PlacedStep {
                                reads: vec![*operand],
                                write: Some(*write),
                                copy: concat_part_run(program, *write, *axis, reads, part).map_or(
                                    PlacedCopy::None,
                                    |at| PlacedCopy::Part {
                                        operand: *operand,
                                        at,
                                    },
                                ),
                            },
                        ));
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
                    stated.push((
                        (index, 0),
                        PlacedStep {
                            reads: reads.clone(),
                            write: Some(*write),
                            copy: window.unwrap_or(PlacedCopy::None),
                        },
                    ));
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

fn place(plan: &Plan, value: u32) -> Result<Place, NvidiaGraphError> {
    place_in(plan, &plan.fused.arena, value)
}

/// Where `value` lives under the arena plan `arena` (the load's own, or the one a binding's list was planned with).
fn place_in(plan: &Plan, arena: &ArenaPlan, value: u32) -> Result<Place, NvidiaGraphError> {
    let located = arena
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

/// One dispatch, prepared for a binding: the kernel, its words and the tables it reads.
struct Launch {
    kernel: Which,
    /// The words after the pointers, in the kernel's order.
    words: Vec<u32>,
    /// The value read, in operand order, and the value written (with the byte length each is checked against).
    reads: Vec<(Place, u64)>,
    write: (Place, u64),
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
    /// The steps of a fused chain (`Which::Chain`), which a matrix-unit Conv before it may take into its epilogue.
    steps: Vec<kernels::ChainStep>,
    /// The dispatch by value, as the shared planner reads it.
    named: Named,
}

/// A dispatch by value: what the shared planner's `PlacedStep` says of it, one entry a read.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Named {
    /// The value at each read, in the reads' order (`None`: bytes no value of the plan names, the staging of a port of bytes).
    reads: Vec<Option<u32>>,
    /// The value written (`None`: an output port's staging by a copy).
    write: Option<u32>,
    /// Whether the dispatch copies one run of bytes ([`Plan::copies`]).
    copy: PlacedCopy,
}

impl Named {
    /// A dispatch that computes, reading `reads` and writing `write`.
    fn of(reads: &[u32], write: Option<u32>) -> Self {
        Self {
            reads: reads.iter().copied().map(Some).collect(),
            write,
            copy: PlacedCopy::None,
        }
    }

    /// The dispatch as the planner reads it.
    fn step(&self) -> PlacedStep {
        PlacedStep {
            reads: self.reads.iter().flatten().copied().collect(),
            write: self.write,
            copy: self.copy,
        }
    }
}

/// An elementwise dispatch a chain can absorb.
#[derive(Clone, Debug)]
struct Ew {
    op: kernels::ChainOp,
    operands: Vec<[u32; 3]>,
}

#[derive(Clone, Copy, Debug)]
enum Which {
    Conv,
    ConvDense,
    ConvDirect3,
    /// The tiled 3x3 kernel of one group at stride 1 or 2 (`graph_conv_tile3`), the direct kernel's sums.
    ConvTile3(kernels::Tile3),
    /// The implicit GEMM on the matrix unit over 16-bit operands (`graph_conv_mma`), for a one-group Conv when the load's plan asks for 16-bit operands.
    ConvMma,
    Mul,
    ConcatCopy,
    ConvPointwise,
    /// The pointwise kernel with a thread one pixel by four filters (twice the blocks), for a Conv whose wide tiles leave multiprocessors idle.
    ConvPointwiseNarrow,
    /// The pointwise kernel with blocks of 128 threads (32 filters by 32 pixels).
    ConvPointwiseHalf,
    /// The tiled kernel for a one-group Conv over a one-row input with a one-row kernel (the vocoder's `[2048, 512, 1, 3]`).
    ConvRow,
    ConvDepthwise3,
    Pool,
    Relu,
    Sigmoid,
    Gather,
    Add,
    HardSigmoid,
    BatchNorm,
    GlobalAvgPool,
    ConvTranspose,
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
    /// Softmax over the last axis, a block a row.
    SoftmaxRows,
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
    conv_pointwise: Function,
    conv_pointwise_narrow: Function,
    conv_pointwise_half: Function,
    conv_row: Function,
    conv_depthwise3: Function,
    conv_dense: Function,
    conv_direct3: Function,
    /// The tiled 3x3 kernels: `[stride - 1][filters a thread - 1]`.
    conv_tile3: [[Function; 2]; 2],
    /// The matrix-unit Conv; none when the plan asks for `f32`.
    conv_mma: Option<Arc<Function>>,
    pool: Function,
    relu: Function,
    sigmoid: Function,
    gather: Function,
    add: Function,
    hardsigmoid: Function,
    batchnorm: Function,
    globalavgpool: Function,
    convtranspose: Function,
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
    softmax_rows: Function,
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
        matrix_unit_conv: bool,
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
            mul: load(kernels::mul_f32(target))?,
            concat_copy: load(kernels::concat_copy_f32(target))?,
            conv: load(kernels::conv_f32(target, None))?,
            conv_pointwise: load(kernels::conv_pointwise_f32(target, None))?,
            conv_pointwise_narrow: load(kernels::conv_pointwise_narrow_f32(target, None))?,
            conv_pointwise_half: load(kernels::conv_pointwise_half_f32(target, None))?,
            conv_row: load(kernels::conv_row_f32(target))?,
            conv_depthwise3: load(kernels::conv_depthwise3_f32(target, None))?,
            conv_dense: load(kernels::conv_dense_f32(target, None))?,
            conv_direct3: load(kernels::conv_direct3_f32(target, None))?,
            conv_tile3: {
                let tile = |stride, filters| {
                    load(kernels::conv_tile3_f32(
                        target,
                        kernels::Tile3 { stride, filters },
                        None,
                    ))
                };
                [[tile(1, 1)?, tile(1, 2)?], [tile(2, 1)?, tile(2, 2)?]]
            },
            conv_mma: matrix_unit_conv
                .then(|| load(conv_mma::conv_mma(target, None)).map(Arc::new))
                .transpose()?,
            pool: load(kernels::maxpool_f32(target))?,
            relu: load(kernels::relu_f32(target))?,
            sigmoid: load(kernels::sigmoid_f32(target))?,
            gather: load(kernels::gather_f32(target))?,
            add: load(kernels::add_f32(target))?,
            hardsigmoid: load(kernels::hardsigmoid_f32(target))?,
            batchnorm: load(kernels::batchnorm_f32(target))?,
            globalavgpool: load(kernels::globalavgpool_f32(target))?,
            convtranspose: load(kernels::convtranspose_f32(target, None))?,
            sub: load(kernels::sub_f32(target))?,
            div: load(kernels::div_f32(target))?,
            sqrt: load(kernels::sqrt_f32(target))?,
            square: load(kernels::square_f32(target))?,
            reducemean: load(kernels::reducemean_f32(target))?,
            argmax: load(kernels::argmax_f32(target))?,
            reducemax: load(kernels::reducemax_f32(target))?,
            softmax: load(kernels::softmax_f32(target))?,
            matmul: load(kernels::matmul_f32(target))?,
            matmul_tiled: load(kernels::matmul_tiled_f32(target))?,
            averagepool: load(kernels::averagepool_f32(target))?,
            erf: load(kernels::erf_f32(target))?,
            tanh: load(kernels::tanh_f32(target))?,
            sin: load(kernels::sin_f32(target))?,
            cos: load(kernels::cos_f32(target))?,
            exp: load(kernels::exp_f32(target))?,
            reciprocal: load(kernels::reciprocal_f32(target))?,
            softplus: load(kernels::softplus_f32(target))?,
            clip: load(kernels::clip_f32(target))?,
            prelu: load(kernels::prelu_f32(target))?,
            equal: load(kernels::equal_f32(target))?,
            where_: load(kernels::where_f32(target))?,
            pad: load(kernels::pad_f32(target))?,
            fill: load(kernels::fill_f32(target))?,
            constlist: load(kernels::constlist_f32(target))?,
            add_periodic: load(kernels::add_periodic_f32(target))?,
            mul_periodic: load(kernels::mul_periodic_f32(target))?,
            sub_periodic: load(kernels::sub_periodic_f32(target))?,
            div_periodic: load(kernels::div_periodic_f32(target))?,
            embedding: load(kernels::embedding_f32(target))?,
            reducesum: load(kernels::reducesum_f32(target))?,
            layernorm: load(kernels::layernorm_f32(target))?,
            layernorm_rows: load(kernels::layernorm_rows_f32(target))?,
            softmax_rows: load(kernels::softmax_rows_f32(target))?,
            transpose_swap: load(kernels::transpose_swap_f32(target))?,
            cast_ff: load(kernels::cast_f32(target, 66, 66))?,
            cast_fu: load(kernels::cast_f32(target, 66, 100))?,
            cast_uf: load(kernels::cast_f32(target, 100, 66))?,
            cast_uu: load(kernels::cast_f32(target, 100, 100))?,
            byte_table: load(kernels::byte_table_f32(target))?,
        })
    }

    fn of(&self, which: Which) -> &Function {
        match which {
            Which::Mul => &self.mul,
            Which::ConcatCopy => &self.concat_copy,
            Which::Conv => &self.conv,
            Which::ConvPointwise => &self.conv_pointwise,
            Which::ConvPointwiseNarrow => &self.conv_pointwise_narrow,
            Which::ConvPointwiseHalf => &self.conv_pointwise_half,
            Which::ConvRow => &self.conv_row,
            Which::ConvDepthwise3 => &self.conv_depthwise3,
            Which::ConvDense => &self.conv_dense,
            Which::ConvDirect3 => &self.conv_direct3,
            // the table's rows are strides and filters of 1 and 2 ([`kernels::conv_tile3`])
            Which::ConvTile3(tile) => {
                &self.conv_tile3[usize::from(tile.stride == 2)][usize::from(tile.filters == 2)]
            }
            // a matrix-unit Conv carries its own function (`Launch::function`); never asked here
            Which::ConvMma => &self.conv_direct3,
            Which::Pool => &self.pool,
            Which::Relu => &self.relu,
            Which::Sigmoid => &self.sigmoid,
            Which::Gather => &self.gather,
            Which::Add => &self.add,
            Which::HardSigmoid => &self.hardsigmoid,
            Which::BatchNorm => &self.batchnorm,
            Which::GlobalAvgPool => &self.globalavgpool,
            Which::ConvTranspose => &self.convtranspose,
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
            Which::SoftmaxRows => &self.softmax_rows,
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

/// Whether two byte ranges of the load's buffers overlap.
fn overlaps(a: (Place, u64), b: (Place, u64)) -> bool {
    match (a.0, b.0) {
        (Place::Seat(x), Place::Seat(y)) | (Place::Weights(x), Place::Weights(y)) => {
            x < y.saturating_add(b.1.max(1)) && y < x.saturating_add(a.1.max(1))
        }
        _ => false,
    }
}

/// ... and at most this many input channels (a long sum a thread favours the wide tile's reuse).
const POINTWISE_NARROW_MAX_CHANNELS: u64 = 512;

/// A MatMul with at least this long a sum runs the tiled kernel.
const MATMUL_TILED_MIN_K: u64 = 32;
/// ... and at least this many multiply-adds (the small graphs' matmuls stay on the thread-an-output kernel, which a tile of one batch does not beat).
const MATMUL_TILED_MIN_MACS: u64 = 2_000_000;

/// The most operations and the most distinct inputs of one fused chain.
const CHAIN_MAX_STEPS: usize = 12;
const CHAIN_MAX_INPUTS: usize = 8;

/// An input of a chain: the bytes read, the three words of the operand, and the value those bytes are (`None`: no value of the plan).
type ChainInput = ((Place, u64), [u32; 3], Option<u32>);

/// The chain input `read` with `words` names: its index in `inputs`, appended when new (as the value `value`).
fn chain_source(
    inputs: &mut Vec<ChainInput>,
    read: (Place, u64),
    words: [u32; 3],
    value: Option<u32>,
) -> kernels::ChainSrc {
    if let Some(at) = inputs
        .iter()
        .position(|(r, w, _)| *r == read && *w == words)
    {
        kernels::ChainSrc::In(at)
    } else {
        inputs.push((read, words, value));
        kernels::ChainSrc::In(inputs.len() - 1)
    }
}

/// **Fuses runs of adjacent elementwise dispatches into one kernel.** A dispatch that reads the previous one's result, over as many elements, joins its
/// chain when nothing else reads that intermediate (the later dispatches are scanned up to the next write of its bytes), the intermediate is not a graph
/// output, and the chain's final result does not overlap a byte any member reads (so no thread overwrites what another still needs). The fused kernel
/// runs each member's own rounded operation in order, so the result is the chain's, bit for bit.
fn fuse_chains(
    card: &Arc<Card>,
    target: Target,
    launches: Vec<Launch>,
    arena_end: u64,
) -> Result<Vec<Launch>, NvidiaGraphError> {
    let mut launches: Vec<Option<Launch>> = launches.into_iter().map(Some).collect();
    let mut built: BTreeMap<String, Arc<Function>> = BTreeMap::new();
    let mut out: Vec<Launch> = Vec::with_capacity(launches.len());
    let mut i = 0;
    while i < launches.len() {
        let Some(chain) = grow_chain(&launches, i, arena_end) else {
            if let Some(launch) = launches[i].take() {
                out.push(launch);
            }
            i += 1;
            continue;
        };
        // one kernel a distinct chain
        let signature = format!("{}:{:?}", chain.inputs.len(), chain.steps);
        let function = if let Some(function) = built.get(&signature) {
            Arc::clone(function)
        } else {
            let name = format!("graph_chain_{}", built.len());
            let kernel = kernels::chain_f32(target, &name, chain.inputs.len(), &chain.steps)
                .map_err(|error| NvidiaGraphError::Device(format!("{error:?}")))?;
            let module = card
                .load_ptx(kernel.image.text())
                .map_err(|error| NvidiaGraphError::device(&error))?;
            let function = Arc::new(
                module
                    .function(&kernel.descriptor.name)
                    .map_err(|error| NvidiaGraphError::device(&error))?,
            );
            built.insert(signature, Arc::clone(&function));
            function
        };
        let mut words: Vec<u32> = chain.inputs.iter().flat_map(|(_, w, _)| *w).collect();
        words.push(word(chain.total)?);
        for slot in launches.iter_mut().take(chain.last + 1).skip(i) {
            *slot = None;
        }
        out.push(Launch {
            kernel: Which::Chain,
            words,
            reads: chain.inputs.iter().map(|(r, _, _)| *r).collect(),
            write: chain.write,
            tables: Vec::new(),
            total: chain.total,
            shared: 0,
            ew: None,
            block: 0,
            function: Some(function),
            steps: chain.steps.clone(),
            named: Named {
                reads: chain.inputs.iter().map(|(_, _, value)| *value).collect(),
                write: chain.target,
                copy: PlacedCopy::None,
            },
        });
        i = chain.last + 1;
    }
    Ok(out)
}

/// What a Conv absorbs of the chain dispatch after it: the tail kernel's description and the chain's inputs other than the Conv's result, in the order the
/// tail kernel takes them.
struct ConvTailPlan {
    tail: conv_mma::ConvTail,
    inputs: Vec<(Place, u64)>,
    /// The value at each of `inputs`.
    values: Vec<Option<u32>>,
}

/// The tail class of one chain input of a Conv with `filters` filters and `hw` pixels an image producing `total` elements, or none when the tail
/// kernel cannot index it.
fn tail_class(words: [u32; 3], total: u64, filters: u64, hw: u64) -> Option<conv_mma::TailInput> {
    let [inner, period, outer] = words;
    if outer != u32::MAX {
        return None;
    }
    let (inner, period) = (u64::from(inner), u64::from(period));
    if inner == 1 && period == total {
        Some(conv_mma::TailInput::Element)
    } else if inner == 1 && period == 1 {
        Some(conv_mma::TailInput::Scalar)
    } else if inner == hw && period == filters {
        Some(conv_mma::TailInput::Channel)
    } else {
        None
    }
}

/// The filters, the pixels an image and the outputs of `conv` when it is a kernel that runs a tail: the matrix-unit Conv, the `f32` Conv kernels
/// but the row one, and the ConvTranspose.
fn tail_geometry(conv: &Launch) -> Option<(u64, u64, u64)> {
    let word = |at: usize| conv.words.get(at).copied().map(u64::from);
    match conv.kernel {
        Which::ConvMma
        | Which::ConvDepthwise3
        | Which::Conv
        | Which::ConvDense
        | Which::ConvDirect3
        | Which::ConvTile3(_)
        | Which::ConvPointwise
        | Which::ConvPointwiseNarrow
        | Which::ConvPointwiseHalf
            if conv.words.len() == 18 =>
        {
            Some((word(3)?, word(8)? * word(9)?, word(15)?))
        }
        Which::ConvTranspose if conv.words.len() == 10 => {
            Some((word(3)?, word(6)? * word(7)?, word(9)?))
        }
        _ => None,
    }
}

/// The steps of a dispatch a Conv's epilogue may run and the words of each of its inputs: a fused chain's own, or the one step of a lone activation
/// (a Relu, a Sigmoid or a hard sigmoid over its whole operand), which no chain kernel is built for.
fn tail_steps(chain: &Launch) -> Option<(Vec<kernels::ChainStep>, Vec<[u32; 3]>)> {
    if matches!(chain.kernel, Which::Chain) {
        if chain.words.len() != 3 * chain.reads.len() + 1 || chain.steps.is_empty() {
            return None;
        }
        return Some((chain.steps.clone(), chain.words.as_chunks::<3>().0.to_vec()));
    }
    let ew = chain.ew.as_ref()?;
    let unary = matches!(
        ew.op,
        kernels::ChainOp::Relu | kernels::ChainOp::Sigmoid | kernels::ChainOp::HardSigmoid { .. }
    );
    if !unary || chain.reads.len() != 1 || !ew.operands.is_empty() {
        return None;
    }
    let source = kernels::ChainSrc::In(0);
    Some((
        vec![kernels::ChainStep {
            op: ew.op,
            lhs: source,
            rhs: source,
        }],
        vec![[1, u32::try_from(chain.total).ok()?, u32::MAX]],
    ))
}

/// Whether the dispatch `chain` (a fused chain or a lone activation, [`tail_steps`]), which follows the Conv `conv`, can run in the Conv's epilogue (`later` are the dispatches after the
/// chain): it reads the Conv's result whole and in order and nothing else does before its bytes are written again (the result is never written); its other
/// inputs are of a shape the tail kernel indexes (the output's own, one a filter, or one value); it has no `erf` (its long body would be repeated for each of the 32 elements a thread holds).
fn plan_conv_tail(
    conv: &Launch,
    chain: &Launch,
    later: &[Launch],
    arena_end: u64,
) -> Option<ConvTailPlan> {
    if conv.reads.len() != 3 {
        return None;
    }
    let (filters, hw, total) = tail_geometry(conv)?;
    let (steps, chain_words) = tail_steps(chain)?;
    let conv_out = conv.write;
    if chain.total != total
        || !matches!(conv_out.0, Place::Seat(o) if o.saturating_add(conv_out.1) <= arena_end)
        || steps.iter().any(|step| step.op == kernels::ChainOp::Erf)
    {
        return None;
    }
    let mut classes = Vec::with_capacity(chain.reads.len());
    let mut inputs = Vec::new();
    let mut values = Vec::new();
    for (at, (read, words)) in chain.reads.iter().zip(chain_words).enumerate() {
        let class = tail_class(words, total, filters, hw);
        if *read == conv_out {
            if class != Some(conv_mma::TailInput::Element) {
                return None;
            }
            classes.push(conv_mma::TailInput::Conv);
        } else if overlaps(*read, conv_out) {
            return None;
        } else {
            classes.push(class?);
            inputs.push(*read);
            values.push(chain.named.reads.get(at).copied().flatten());
        }
    }
    if classes
        .iter()
        .filter(|class| **class == conv_mma::TailInput::Conv)
        .count()
        != 1
    {
        return None;
    }
    for next in later {
        if next.reads.iter().any(|r| overlaps(*r, conv_out)) {
            return None;
        }
        if overlaps(next.write, conv_out) {
            break;
        }
    }
    Some(ConvTailPlan {
        tail: conv_mma::ConvTail {
            name: String::new(),
            inputs: classes,
            steps,
        },
        inputs,
        values,
    })
}

/// The Conv tails a list of dispatches can take, by the Conv's index: the chain dispatch after each joins it ([`plan_conv_tail`]).
fn conv_tails(launches: &[Launch], arena_end: u64) -> BTreeMap<usize, ConvTailPlan> {
    let mut plans: BTreeMap<usize, ConvTailPlan> = BTreeMap::new();
    let mut i = 0;
    while i + 1 < launches.len() {
        if let Some(plan) = plan_conv_tail(
            &launches[i],
            &launches[i + 1],
            &launches[i + 2..],
            arena_end,
        ) {
            plans.insert(i, plan);
            i += 2;
        } else {
            i += 1;
        }
    }
    plans
}

/// **The list `launches` is once the Conv tails of `plans` are fused, by value**: a fused Conv reads what it read and the tail's other inputs
/// and writes the chain's result, and the chain dispatch after it is gone; every other dispatch is itself. One entry a dispatch of the list
/// [`fuse_conv_tails`] gives.
fn stated_list(launches: &[Launch], plans: &BTreeMap<usize, ConvTailPlan>) -> Vec<PlacedStep> {
    let mut stated = Vec::with_capacity(launches.len());
    let mut at = 0;
    while let Some(launch) = launches.get(at) {
        let mut step = launch.named.step();
        match (plans.get(&at), launches.get(at + 1)) {
            (Some(plan), Some(chain)) => {
                step.reads.extend(plan.values.iter().flatten());
                step.write = chain.named.write;
                at += 2;
            }
            _ => at += 1,
        }
        stated.push(step);
    }
    stated
}

/// **The plan of the list a binding runs, the shared planner's** (the ADR-0045 amendment of 2026-11-30, placed copies): the dispatches that go
/// (ascending) and the arena plan of those that stay. `place_copies` answers both where a copy of the list is one run of bytes; a list with
/// nothing to place is planned as it is stated (`plan_stated_steps`) where `restated` says the plan the launches hold is not this list's (a
/// Conv that took a tail writes the chain's result while its own input is live). `None` where the planner gives no plan or its arena passes
/// `room`, the arena of the seat the load allocated: the launches then keep the places they have.
fn plan_list(
    program: &GraphProgram,
    plan: &Plan,
    stated: &[PlacedStep],
    restated: bool,
    room: u64,
) -> Option<(Vec<usize>, ArenaPlan)> {
    let fits = |arena: &ArenaPlan| arena.arena_bytes_per_seat <= room;
    if let Ok(Some(CopyPlacement { elided, arena, .. })) =
        place_copies(program, &plan.fused.arena, &plan.views, stated)
        && fits(&arena)
    {
        return Some((elided, arena));
    }
    if !restated {
        return None;
    }
    plan_stated_steps(program, &plan.fused.arena, &plan.views, stated)
        .ok()
        .flatten()
        .filter(fits)
        .map(|arena| (Vec::new(), arena))
}

/// **The launches of a planned list**: those the plan elided are dropped (the indices of [`plan_list`]'s answer) and every other reads and
/// writes each value where `arena` places it. A place no value names (a port of bytes' staging, an output port's own staging) stays.
fn placed_launches(
    plan: &Plan,
    launches: Vec<Launch>,
    elided: &[usize],
    arena: &ArenaPlan,
) -> Result<Vec<Launch>, NvidiaGraphError> {
    let mut out = Vec::with_capacity(launches.len().saturating_sub(elided.len()));
    for (index, mut launch) in launches.into_iter().enumerate() {
        if elided.binary_search(&index).is_ok() {
            continue;
        }
        // one value a read: a launch named any other way would be placed by another read's value
        if launch.reads.len() != launch.named.reads.len() {
            return Err(NvidiaGraphError::Invalid("a dispatch's values"));
        }
        for (read, value) in launch.reads.iter_mut().zip(&launch.named.reads) {
            if let Some(value) = value {
                read.0 = place_in(plan, arena, *value)?;
            }
        }
        if let Some(value) = launch.named.write {
            launch.write.0 = place_in(plan, arena, value)?;
        }
        out.push(launch);
    }
    Ok(out)
}

/// **Runs the chain dispatches that follow a Conv in the Conv's epilogue** (the tails of `plans`, [`conv_tails`]), so the Conv's result is never
/// written nor read back: the Conv takes the tail's kernel, the tail's other inputs after its own and the chain's result as its write, and the
/// chain's dispatch goes. The list is [`stated_list`]'s, one launch an entry; its places are the caller's to plan ([`plan_list`]), since the
/// fused dispatch's result may lie on bytes the Conv itself reads.
fn fuse_conv_tails(
    card: &Arc<Card>,
    target: Target,
    launches: Vec<Launch>,
    mut plans: BTreeMap<usize, ConvTailPlan>,
) -> Result<Vec<Launch>, NvidiaGraphError> {
    if plans.is_empty() {
        return Ok(launches);
    }
    let mut built: BTreeMap<String, Arc<Function>> = BTreeMap::new();
    let mut out = Vec::with_capacity(launches.len());
    let mut iterator = launches.into_iter().enumerate();
    while let Some((at, mut launch)) = iterator.next() {
        if let Some(plan) = plans.get_mut(&at) {
            let (_, chain) = iterator.next().ok_or(NvidiaGraphError::Invalid("plan"))?;
            let signature = format!(
                "{:?}:{:?}:{:?}",
                launch.kernel, plan.tail.inputs, plan.tail.steps
            );
            let function = if let Some(function) = built.get(&signature) {
                Arc::clone(function)
            } else {
                let kernel = match launch.kernel {
                    Which::ConvDepthwise3 => {
                        plan.tail.name = format!("graph_conv_depthwise3_f32_tail_{}", built.len());
                        kernels::conv_depthwise3_f32(target, Some(&plan.tail))
                    }
                    Which::ConvTranspose => {
                        plan.tail.name = format!("graph_convtranspose_f32_tail_{}", built.len());
                        kernels::convtranspose_f32(target, Some(&plan.tail))
                    }
                    Which::Conv => {
                        plan.tail.name = format!("graph_conv_f32_tail_{}", built.len());
                        kernels::conv_f32(target, Some(&plan.tail))
                    }
                    Which::ConvDense => {
                        plan.tail.name = format!("graph_conv_dense_f32_tail_{}", built.len());
                        kernels::conv_dense_f32(target, Some(&plan.tail))
                    }
                    Which::ConvDirect3 => {
                        plan.tail.name = format!("graph_conv_direct3_f32_tail_{}", built.len());
                        kernels::conv_direct3_f32(target, Some(&plan.tail))
                    }
                    Which::ConvTile3(tile) => {
                        plan.tail.name = format!("graph_conv_tile3_f32_tail_{}", built.len());
                        kernels::conv_tile3_f32(target, tile, Some(&plan.tail))
                    }
                    Which::ConvPointwise => {
                        plan.tail.name = format!("graph_conv_pointwise_f32_tail_{}", built.len());
                        kernels::conv_pointwise_f32(target, Some(&plan.tail))
                    }
                    Which::ConvPointwiseNarrow => {
                        plan.tail.name =
                            format!("graph_conv_pointwise_narrow_f32_tail_{}", built.len());
                        kernels::conv_pointwise_narrow_f32(target, Some(&plan.tail))
                    }
                    Which::ConvPointwiseHalf => {
                        plan.tail.name =
                            format!("graph_conv_pointwise_half_f32_tail_{}", built.len());
                        kernels::conv_pointwise_half_f32(target, Some(&plan.tail))
                    }
                    _ => {
                        plan.tail.name = format!("graph_conv_mma_f16x3_tail_{}", built.len());
                        conv_mma::conv_mma(target, Some(&plan.tail))
                    }
                }
                .map_err(|error| NvidiaGraphError::Device(format!("{error:?}")))?;
                let module = card
                    .load_ptx(kernel.image.text())
                    .map_err(|error| NvidiaGraphError::device(&error))?;
                let function = Arc::new(
                    module
                        .function(&kernel.descriptor.name)
                        .map_err(|error| NvidiaGraphError::device(&error))?,
                );
                built.insert(signature, Arc::clone(&function));
                function
            };
            launch.function = Some(function);
            launch.reads.extend(plan.inputs.iter().copied());
            launch.named.reads.extend(plan.values.iter().copied());
            launch.write = chain.write;
            launch.named.write = chain.named.write;
        }
        out.push(launch);
    }
    Ok(out)
}

/// A chain found by [`grow_chain`].
struct Chain {
    inputs: Vec<ChainInput>,
    steps: Vec<kernels::ChainStep>,
    write: (Place, u64),
    /// The value the last dispatch it absorbs writes.
    target: Option<u32>,
    total: u64,
    /// The index of the last dispatch it absorbs.
    last: usize,
}

/// The chain that starts at dispatch `start`, when at least two dispatches join it (or one table-driven binary dispatch).
///
/// The chain grows as far as dispatches keep joining it ([`grow_chain_to`]) and is then cut back to the longest prefix that leaves no intermediate
/// result read by a dispatch outside it ([`chain_is_closed`]): an intermediate lives in a register and is never written.
fn grow_chain(launches: &[Option<Launch>], start: usize, arena_end: u64) -> Option<Chain> {
    let widest = grow_chain_to(launches, start, usize::MAX)?;
    let mut end = widest.last;
    let mut chain = Some(widest);
    loop {
        let candidate = match chain.take() {
            Some(chain) => chain,
            None => grow_chain_to(launches, start, end)?,
        };
        if chain_is_closed(launches, start, candidate.last, arena_end) {
            // a lone table-driven Add, Mul, Sub or Div is a one-step chain too: two index-table reads an element become a few integer operations
            let first_kernel = launches.get(start)?.as_ref()?.kernel;
            return (candidate.steps.len() >= 2
                || matches!(
                    first_kernel,
                    Which::Add | Which::Mul | Which::Sub | Which::Div
                ))
            .then_some(candidate);
        }
        if end == start {
            return None;
        }
        end -= 1;
    }
}

/// Whether the dispatches `start..=last` can be one chain as far as their intermediate results go: each lies inside the arena (not a graph output) and no
/// dispatch after `last` reads its bytes before they are written again.
fn chain_is_closed(launches: &[Option<Launch>], start: usize, last: usize, arena_end: u64) -> bool {
    for member in launches[start..last].iter().flatten() {
        let intermediate = member.write;
        if !matches!(intermediate.0, Place::Seat(o) if o < arena_end) {
            return false;
        }
        for later in launches[last + 1..].iter().flatten() {
            if later.reads.iter().any(|r| overlaps(*r, intermediate)) {
                return false;
            }
            if overlaps(later.write, intermediate) {
                break;
            }
        }
    }
    true
}

/// The chain that starts at dispatch `start` and takes no dispatch after `max_last`. A dispatch joins it when one of its operands is the running result
/// read whole and in order; its other operands may be the result of any earlier step whose bytes are not yet written again (read from a register, a
/// [`kernels::ChainSrc::Step`]) or a chain input. Joined dispatches write nothing but the last one's result.
fn grow_chain_to(launches: &[Option<Launch>], start: usize, max_last: usize) -> Option<Chain> {
    let first = launches.get(start)?.as_ref()?;
    let head = first.ew.as_ref()?;
    let total = first.total;
    // an operand read whole and in order
    let identity = [1, u32::try_from(total).ok()?, u32::MAX];
    let whole = |words: Option<&[u32; 3]>| {
        words.is_none_or(|w| w[0] == 1 && u64::from(w[1]) == total && w[2] == u32::MAX)
    };
    let mut inputs: Vec<ChainInput> = Vec::new();
    let mut sources = Vec::new();
    let value_at = |launch: &Launch, n: usize| launch.named.reads.get(n).copied().flatten();
    for (n, read) in first.reads.iter().enumerate() {
        let words = head.operands.get(n).copied().unwrap_or(identity);
        sources.push(chain_source(&mut inputs, *read, words, value_at(first, n)));
    }
    let lhs = *sources.first()?;
    let mut steps = vec![kernels::ChainStep {
        op: head.op,
        lhs,
        rhs: *sources.get(1).unwrap_or(&lhs),
    }];
    let mut current = first.write;
    let mut target = first.named.write;
    // the bytes each earlier step's result would hold, with its step: a read of exactly these bytes is that register while no later step writes over them
    let mut held: Vec<((Place, u64), usize)> = vec![(first.write, 0)];
    let mut written: Vec<(Place, u64)> = vec![first.write];
    let mut last = start;
    let mut j = start + 1;
    while j < launches.len() && j <= max_last && steps.len() < CHAIN_MAX_STEPS {
        let Some(next) = launches[j].as_ref() else {
            break;
        };
        let Some(ew) = next.ew.as_ref() else {
            break;
        };
        let joins =
            |read: &(Place, u64), words: Option<&[u32; 3]>| *read == current && whole(words);
        if next.total != total
            || !next
                .reads
                .iter()
                .enumerate()
                .any(|(n, r)| joins(r, ew.operands.get(n)))
        {
            break;
        }
        let mut extra = inputs.clone();
        let mut operands = Vec::new();
        let mut stale = false;
        for (n, read) in next.reads.iter().enumerate() {
            let words = ew.operands.get(n);
            if joins(read, words) {
                operands.push(kernels::ChainSrc::Acc);
            } else if let Some((_, at)) =
                held.iter().find(|(place, _)| place == read && whole(words))
            {
                operands.push(kernels::ChainSrc::Step(*at));
            } else {
                // a memory read of bytes an earlier step was to write would see stale bytes: the intermediates are never written
                if written.iter().any(|w| overlaps(*w, *read)) {
                    stale = true;
                }
                let words = words.copied().unwrap_or(identity);
                operands.push(chain_source(&mut extra, *read, words, value_at(next, n)));
            }
        }
        if stale || extra.len() > CHAIN_MAX_INPUTS {
            break;
        }
        // the result must not overlap what a member reads from memory (the running result is a register), except an operand read whole and in
        // order at exactly the result's bytes: each thread reads its element before it writes it, and no other thread reads that element
        let in_place = |(read, words, _): &ChainInput| {
            *read == next.write
                && words[0] == 1
                && u64::from(words[1]) == total
                && words[2] == u32::MAX
        };
        if extra
            .iter()
            .any(|input| overlaps(input.0, next.write) && !in_place(input))
        {
            break;
        }
        inputs = extra;
        let lhs = *operands.first()?;
        steps.push(kernels::ChainStep {
            op: ew.op,
            lhs,
            rhs: *operands.get(1).unwrap_or(&lhs),
        });
        held.retain(|(place, _)| !overlaps(*place, next.write));
        held.push((next.write, steps.len() - 1));
        written.push(next.write);
        current = next.write;
        target = next.named.write;
        last = j;
        j += 1;
    }
    Some(Chain {
        inputs,
        steps,
        write: current,
        target,
        total,
        last,
    })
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
            .map(|r| view_of(*r))
            .collect::<Result<_, _>>()?;
        let write = view_of(launch.write)?;
        let mut args: Vec<Arg<'_>> = Vec::new();
        if matches!(launch.kernel, Which::ConvMma) && launch.function.is_none() {
            return Err(NvidiaGraphError::Invalid("the matrix-unit Conv kernel"));
        }
        let function = launch
            .function
            .as_deref()
            .unwrap_or_else(|| kernels.of(launch.kernel));
        match launch.kernel {
            Which::Conv
            | Which::ConvPointwise
            | Which::ConvPointwiseNarrow
            | Which::ConvPointwiseHalf
            | Which::ConvRow
            | Which::ConvDepthwise3
            | Which::ConvDense
            | Which::ConvDirect3
            | Which::ConvTile3(_)
            | Which::ConvMma => {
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
            }
            // the tiled kernel names the right operand first (the input tile), then the left (the weight tile)
            Which::MatMulTiled => {
                args.extend([
                    Arg::View(&reads[1]),
                    Arg::View(&reads[0]),
                    Arg::View(&write),
                ]);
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
            Which::ConvTranspose => {
                args.extend([
                    Arg::View(&reads[0]),
                    Arg::View(&reads[1]),
                    Arg::View(&reads[2]),
                    Arg::View(&write),
                ]);
                // the inputs of the elementwise tail the ConvTranspose absorbed, after the result
                args.extend(reads[3..].iter().map(Arg::View));
            }
            Which::Gather | Which::Pad | Which::ByteTable => {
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
            Which::LayerNorm | Which::LayerNormRows => {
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
    /// Whether a one-group Conv multiplies `f16` operands on the matrix unit rather than in the exact `f32` kernels (the
    /// plan's activation role, set between the begin and the first chunk).
    conv_half: bool,
    /// The device bytes charged against the class cap for this load's own seats' buffers; the weights span is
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
    fenced: bool,
    model_released: bool,
    workspace_released: bool,
}

/// One weights span on the card, held by one or more loads of one graph file (ABI 39).
struct Span {
    buffer: DeviceBuffer,
    /// The device bytes charged against the class cap for it, at the card's granule; refunded with the last holder.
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
/// seats' buffers to it, under [`NVIDIA_GRAPH_CLASS_CAP`].
fn class_account(
    card: &Arc<Card>,
) -> Result<&tenta_cache::device_ledger::Account, NvidiaGraphError> {
    card.graph_account(NVIDIA_GRAPH_CLASS_CAP)
        .ok_or(NvidiaGraphError::Busy(
            "the card's graph class account could not be opened",
        ))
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
    let plan = plan_of(&program, &fold.ports, offsets, true)?;
    // memory, charged before it is taken: the span and one buffer a seat, each at the card's granule
    let span = ledger.span_length();
    let span_charge = if span == 0 {
        0
    } else {
        round_up(span, GRANULE).unwrap_or(u64::MAX)
    };
    let seat_charge = round_up(plan.seat_bytes, GRANULE).unwrap_or(u64::MAX);
    let demand = seat_charge
        .checked_mul(u64::from(load.seats))
        .and_then(|seats| seats.checked_add(span_charge))
        .filter(|demand| *demand <= NVIDIA_GRAPH_CLASS_CAP)
        .ok_or(NvidiaGraphError::Unsupported(
            "the graph class cap can never hold this load",
        ))?;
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
            conv_half: DEFAULT_CONV_HALF,
            charge: demand - span_charge,
            ledger,
            span: span_id,
            root,
            written: false,
            shared: false,
            sealed: false,
            run: None,
            running: None,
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
/// its operands in (`f16` on the matrix unit, or `f32` for the exact kernels), as a whole-input encoder's name its products' format.
/// Between the begin and the first chunk. `Ok(Err(why))` is a required entry not computed, with nothing changed.
///
/// # Errors
/// A foreign handle or context; a load that has written, or is sealed.
pub(crate) fn set_precision_plan(
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Result<Result<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>, String>, NvidiaGraphError> {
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
    match super::precision::resolve_graph(plan) {
        Ok((half, answers)) => {
            record.conv_half = half;
            Ok(Ok(answers))
        }
        Err(why) => Ok(Err(why)),
    }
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
    let (card, seats, seat_bytes, matrix_unit_conv, program, plan, weights) = {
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
            record.conv_half,
            program,
            plan,
            // the span is whole at the seal: the load's own leaves written, or a sealed load's it shares
            span.and_then(|span| state.spans.get(&span))
                .and_then(|span| span.buffer.alias(0, span.buffer.len()).ok()),
        )
    };
    let target = if card.info().compute_capability.0 >= 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let run = Run {
        kernels: Kernels::build(&card, target, matrix_unit_conv)?,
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
    if record.running.is_some() {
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
    if record.running.is_some() {
        return Err(NvidiaGraphError::Busy("a run holds the load"));
    }
    record.workspace_released = true;
    record.run = None;
    let refund = if record.fenced {
        0
    } else {
        round_up(record.plan.seat_bytes, GRANULE)
            .unwrap_or(0)
            .saturating_mul(u64::from(record.seats))
    };
    record.charge -= refund.min(record.charge);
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
    conv_half: bool,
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
    super::model_tables::admitted(GroupFunction::RunGraph)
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
        conv_half: record.conv_half,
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

/// Builds every dispatch of the program for `symbols`: the words, the places read and written and the index tables
/// on the card.
#[allow(clippy::too_many_lines)]
fn prepare(
    card: &Arc<Card>,
    program: &GraphProgram,
    plan: &Plan,
    symbols: &Symbols,
    matrix_unit_conv: bool,
) -> Result<Vec<Launch>, NvidiaGraphError> {
    // the card's multiprocessors: a pointwise grid under half of them, or under a wave and a quarter with a short sum, gets a narrower tile
    let sms = u64::from(card.info().multiprocessors.max(1));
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
    let bytes = |value: u32| {
        program
            .bytes_with(value, symbols)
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
    let at = |value: u32| -> Result<(Place, u64), NvidiaGraphError> {
        Ok((place(plan, value)?, bytes(value)?))
    };
    let mut launches = Vec::with_capacity(plan.fused.steps.len());
    let copy_of = |step: usize, dispatch: usize| {
        plan.copies
            .get(&(step, dispatch))
            .copied()
            .unwrap_or(PlacedCopy::None)
    };
    for (index, step) in plan.fused.steps.iter().enumerate() {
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
                    steps: Vec::new(),
                    named: Named::of(&[*value], None),
                });
            }
            FusedStep::Node {
                node, reads, write, ..
            } => {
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
                    for (part, (value, read)) in reads.iter().zip(&read_at).enumerate() {
                        let operand = dims(*value)?;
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
                            steps: Vec::new(),
                            named: Named {
                                copy: copy_of(index, part),
                                ..Named::of(&[*value], Some(*write))
                            },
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
                let mut launch = Launch {
                    kernel: Which::Relu,
                    words: Vec::new(),
                    reads: read_at,
                    write: write_at,
                    tables: Vec::new(),
                    total,
                    shared: 0,
                    ew: None,
                    block: 0,
                    function: None,
                    steps: Vec::new(),
                    named: Named {
                        copy: copy_of(index, 0),
                        ..Named::of(reads, Some(*write))
                    },
                };
                match &node.op {
                    GraphOp::Conv {
                        group,
                        kernel,
                        pads,
                        strides,
                        dilations,
                    } => {
                        let x = dims(*reads.first().ok_or(NvidiaGraphError::Invalid("operand"))?)?;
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
                        let variant = kernels::conv_variant_dilated(
                            *group, *kernel, *pads, *strides, *dilations, c, m,
                        );
                        launch.kernel = match variant {
                            kernels::ConvVariant::General => Which::Conv,
                            kernels::ConvVariant::Pointwise => Which::ConvPointwise,
                            kernels::ConvVariant::Depthwise3 => Which::ConvDepthwise3,
                            kernels::ConvVariant::Dense => Which::ConvDense,
                            kernels::ConvVariant::Direct3 => Which::ConvDirect3,
                        };
                        launch.total = if variant == kernels::ConvVariant::Depthwise3 {
                            kernels::conv_depthwise3_threads(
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
                        // a one-group 3x3 Conv at stride 1 or 2 runs tiled: the direct kernel's sums, a tile by the shape of one image
                        if variant == kernels::ConvVariant::Direct3
                            && let Some(tile) =
                                kernels::conv_tile3(*group, *kernel, *strides, c, ho * wo)
                        {
                            launch.kernel = Which::ConvTile3(tile);
                            launch.total = kernels::conv_tile3_threads(
                                tile,
                                x.first()
                                    .copied()
                                    .ok_or(NvidiaGraphError::Invalid("operand"))?,
                                m,
                                ho,
                                wo,
                            );
                        }
                        // a one-group Conv over a one-row input with a one-row kernel that is too long a sum for the dense kernel runs tiled
                        if variant == kernels::ConvVariant::General
                            && *group == 1
                            && kernel[0] == 1
                            && kernel[1] >= 2
                            && h == 1
                            && ho == 1
                            && *pads == [0; 4]
                            && *strides == [1, 1]
                            && c * kernel[1] > kernels::DENSE_MAX_TAPS
                        {
                            launch.kernel = Which::ConvRow;
                            launch.total = kernels::pointwise_threads(total, m);
                        }
                        // a wide tile count that leaves multiprocessors idle gets the narrow tile
                        if variant == kernels::ConvVariant::Pointwise {
                            let wide_blocks = launch.total / 256;
                            let narrow = wide_blocks < sms / 2
                                || (wide_blocks < sms * 5 / 4
                                    && c <= POINTWISE_NARROW_MAX_CHANNELS);
                            let half = !narrow && wide_blocks < sms;
                            if narrow {
                                launch.kernel = Which::ConvPointwiseNarrow;
                                launch.total = kernels::pointwise_narrow_threads(total, m);
                            } else if half {
                                launch.kernel = Which::ConvPointwiseHalf;
                                launch.total = kernels::pointwise_half_threads(total, m);
                                launch.block = kernels::pointwise_half_block();
                            }
                        }
                        // a one-group Conv with a sum long enough to fill a 16-step runs on the matrix unit when the plan asks for operand
                        // pairs; the choice follows the shape of one image, never the batch, so an image's bits do not depend on it
                        if matrix_unit_conv
                            && conv_mma::conv_mma_applies(
                                *group,
                                c,
                                *kernel,
                                m,
                                ho * wo,
                                conv_mma::conv_mma_min_tiles(card.info().compute_capability),
                            )
                            && kernels::launch_config(conv_mma::conv_mma_threads(total, m)).is_ok()
                        {
                            launch.kernel = Which::ConvMma;
                            launch.total = conv_mma::conv_mma_threads(total, m);
                            launch.block = conv_mma::CONV_MMA_BLOCK;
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
                            launch.named.reads.push(Some(reads[1]));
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
                        launch.ew = Some(Ew {
                            op: kernels::ChainOp::Relu,
                            operands: Vec::new(),
                        });
                    }
                    GraphOp::Sigmoid => {
                        launch.kernel = Which::Sigmoid;
                        launch.words = vec![word(total)?];
                        launch.ew = Some(Ew {
                            op: kernels::ChainOp::Sigmoid,
                            operands: Vec::new(),
                        });
                    }
                    GraphOp::HardSigmoid { alpha, beta } => {
                        launch.kernel = Which::HardSigmoid;
                        launch.words = vec![*alpha, *beta, word(total)?];
                        launch.ew = Some(Ew {
                            op: kernels::ChainOp::HardSigmoid {
                                alpha: *alpha,
                                beta: *beta,
                            },
                            operands: Vec::new(),
                        });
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
                        launch.kernel = Which::ConvTranspose;
                        launch.total = kernels::convtranspose_threads(total, kernel[0] * kernel[1]);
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
                            launch.named.reads.push(Some(reads[1]));
                        }
                    }
                    GraphOp::Resize { scales } => {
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
                        if n <= kernels::LAYERNORM_ROWS_MAX_N {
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
                        // a sum long enough to repay the tile runs tiled
                        if k >= MATMUL_TILED_MIN_K
                            && total.saturating_mul(k) >= MATMUL_TILED_MIN_MACS
                        {
                            let batches = total / (m * n).max(1);
                            launch.kernel = Which::MatMulTiled;
                            launch.block = kernels::pointwise_half_block();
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
                        if matches!(node.op, GraphOp::Erf) {
                            launch.ew = Some(Ew {
                                op: kernels::ChainOp::Erf,
                                operands: Vec::new(),
                            });
                        }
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
                            launch.ew = Some(Ew {
                                op: chain_op_of(&node.op),
                                operands: vec![[pa[0], pa[1], u32::MAX], [pb[0], pb[1], u32::MAX]],
                            });
                            launches.push(launch);
                            continue;
                        }
                        // the other operands a chain still reads without tables: a mask against a batch of channels
                        if let (Some(wa), Some(wb)) = (
                            kernels::chain_operand_words(&a, &out_dims),
                            kernels::chain_operand_words(&b, &out_dims),
                        ) && matches!(
                            node.op,
                            GraphOp::Add | GraphOp::Mul | GraphOp::Sub | GraphOp::Div
                        ) {
                            launch.ew = Some(Ew {
                                op: chain_op_of(&node.op),
                                operands: vec![wa, wb],
                            });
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
    let seat = claim
        .run
        .as_ref()
        .and_then(|run| run.seats.get(slot))
        .ok_or(NvidiaGraphError::Invalid("slot past the seats"))?;
    for (port, (_, bytes)) in request.inputs.iter().enumerate() {
        let folded = claim
            .plan
            .bytes
            .iter()
            .find(|byte| byte.fold.port as usize == port);
        let at = match folded {
            Some(byte) => byte.staged_at,
            None => {
                claim.plan.input_at
                    + claim
                        .plan
                        .layout
                        .inputs
                        .get(port)
                        .copied()
                        .ok_or(NvidiaGraphError::Invalid("input"))?
            }
        };
        let at = usize::try_from(at).map_err(|_| NvidiaGraphError::Invalid("input"))?;
        if !bytes.is_empty() {
            seat.view(at, bytes.len())
                .and_then(|view| view.write(bytes))
                .map_err(|e| NvidiaGraphError::device(&e))?;
        }
    }
    Ok(())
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
        launches.push(Launch {
            kernel: Which::ByteTable,
            words: vec![word(plane)?, word(byte.fold.channels)?, word(total)?],
            reads: vec![(Place::Seat(byte.staged_at), total)],
            write: (place(plan, byte.fold.port)?, total * 4),
            tables: vec![table],
            total,
            shared: 0,
            ew: None,
            block: 0,
            function: None,
            steps: Vec::new(),
            named: Named {
                reads: vec![None],
                write: Some(byte.fold.port),
                copy: PlacedCopy::None,
            },
        });
    }
    Ok(launches)
}

/// **The list a binding runs, planned**: the Conv tails ([`conv_tails`]) are taken where the shared planner plans the list with them inside
/// the seat's arena ([`plan_list`]); where it does not, no Conv takes a tail and the list is planned without them, for its placed copies
/// alone. A list the planner gives no plan keeps the places of the load's plan, every copy a dispatch.
fn planned_launches(
    card: &Arc<Card>,
    target: Target,
    program: &GraphProgram,
    plan: &Plan,
    launches: Vec<Launch>,
) -> Result<Vec<Launch>, NvidiaGraphError> {
    let room = plan.input_at;
    let before = launches.len();
    let mut tails = conv_tails(&launches, room);
    let mut chosen = (!tails.is_empty())
        .then(|| plan_list(program, plan, &stated_list(&launches, &tails), true, room))
        .flatten();
    if chosen.is_none() {
        tails.clear();
        chosen = plan_list(program, plan, &stated_list(&launches, &tails), false, room);
    }
    let fused = tails.len();
    let launches = fuse_conv_tails(card, target, launches, tails)?;
    let (launches, placed, arena) = match chosen {
        Some((elided, arena)) => (
            placed_launches(plan, launches, &elided, &arena)?,
            elided.len(),
            arena.arena_bytes_per_seat,
        ),
        None => (launches, 0, plan.fused.arena.arena_bytes_per_seat),
    };
    if crate::diagnostics::graph_profile_on() {
        eprintln!(
            "graph plan: {before} dispatches after the chains, {fused} Conv tails, {placed} copies placed, {} run; arena {arena} of {room} bytes a seat",
            launches.len()
        );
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
    let conv_half = claim.conv_half;
    let run = claim
        .run
        .as_mut()
        .ok_or(NvidiaGraphError::Invalid("run state"))?;
    if run.prepared.as_ref().is_none_or(|p| &p.symbols != symbols) {
        run.prepared = None;
        let card = Arc::clone(
            run.seats
                .first()
                .ok_or(NvidiaGraphError::Invalid("run state"))?
                .card(),
        );
        let mut launches = byte_lookups(&program, &plan, symbols, &run.byte_tables)?;
        launches.extend(prepare(&card, &program, &plan, symbols, conv_half)?);
        for launch in &mut launches {
            if matches!(launch.kernel, Which::ConvMma) {
                launch.function =
                    Some(Arc::clone(run.kernels.conv_mma.as_ref().ok_or(
                        NvidiaGraphError::Invalid("the matrix-unit Conv kernel"),
                    )?));
            }
        }
        let target = if card.info().compute_capability.0 >= 12 {
            Target::Sm121a
        } else {
            Target::Sm86
        };
        let launches = fuse_chains(&card, target, launches, plan.input_at)?;
        let launches = planned_launches(&card, target, &program, &plan, launches)?;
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
    let seat = claim
        .run
        .as_ref()
        .and_then(|run| run.seats.get(slot))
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
                .and_then(|view| view.read(target))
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

#[cfg(test)]
mod seat_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// A dispatch the chain fuser may take: an elementwise `kernel` over `total` elements reading `reads` (with the words of each operand) and writing `write`.
    fn ew_launch(
        kernel: Which,
        op: kernels::ChainOp,
        total: u64,
        reads: &[((Place, u64), [u32; 3])],
        write: (Place, u64),
    ) -> Launch {
        Launch {
            kernel,
            words: Vec::new(),
            reads: reads.iter().map(|(read, _)| *read).collect(),
            write,
            tables: Vec::new(),
            total,
            shared: 0,
            ew: Some(Ew {
                op,
                operands: reads.iter().map(|(_, words)| *words).collect(),
            }),
            block: 0,
            function: None,
            steps: Vec::new(),
            named: Named::of(&[], None),
        }
    }

    /// A matrix-unit Conv of `filters` filters over `ho * wo` pixels (one image) reading `x`, weights and bias and writing `write`.
    fn conv_launch(filters: u32, ho: u32, wo: u32, x: (Place, u64), write: (Place, u64)) -> Launch {
        let total = u64::from(filters) * u64::from(ho) * u64::from(wo);
        Launch {
            kernel: Which::ConvMma,
            words: vec![
                8,
                ho,
                wo,
                filters,
                8,
                filters,
                1,
                1,
                ho,
                wo,
                0,
                0,
                1,
                1,
                1,
                u32::try_from(total).unwrap(),
                1,
                1,
            ],
            reads: vec![x, (Place::Weights(0), 4096), (Place::Weights(4096), 256)],
            write,
            tables: Vec::new(),
            total,
            shared: 0,
            ew: None,
            block: 0,
            function: None,
            steps: Vec::new(),
            named: Named::of(&[], None),
        }
    }

    /// A fused chain dispatch (`Which::Chain`) over `total` elements: `inputs` are the chain's inputs with their three words, `steps` its steps.
    fn chain_launch(
        total: u64,
        inputs: &[((Place, u64), [u32; 3])],
        steps: Vec<kernels::ChainStep>,
        write: (Place, u64),
    ) -> Launch {
        Launch {
            kernel: Which::Chain,
            words: inputs
                .iter()
                .flat_map(|(_, words)| *words)
                .chain([u32::try_from(total).unwrap()])
                .collect(),
            reads: inputs.iter().map(|(read, _)| *read).collect(),
            write,
            tables: Vec::new(),
            total,
            shared: 0,
            ew: None,
            block: 0,
            function: None,
            steps,
            named: Named::of(&[], None),
        }
    }

    /// **A result that two dispatches of a run read is a register of the chain**: the hard swish (`x * hardsigmoid(x)`) reads the sum twice and is one chain
    /// with the sum before it; the chain is cut back to the dispatches that leave no intermediate to a reader outside it, and a result whose bytes were
    /// written over is never read from a register.
    ///
    /// **Mutation.** Skip `chain_is_closed`, or read a held result after another step wrote over its bytes: an assertion below fails.
    #[test]
    fn a_result_two_dispatches_read_is_held_in_a_register_of_the_chain() {
        let total = 100_u64;
        let bytes = total * 4;
        let identity = [1, u32::try_from(total).unwrap(), u32::MAX];
        let place = |n: u64| (Place::Seat(n * bytes), bytes);
        let bias = (Place::Weights(0), bytes);
        let add = |reads: &[(Place, u64)], write| {
            ew_launch(
                Which::AddPeriodic,
                kernels::ChainOp::Add,
                total,
                &[(reads[0], identity), (reads[1], identity)],
                write,
            )
        };
        let sigmoid = |read, write| {
            ew_launch(
                Which::HardSigmoid,
                kernels::ChainOp::HardSigmoid { alpha: 1, beta: 2 },
                total,
                &[(read, identity)],
                write,
            )
        };
        let mul = |a, b, write| {
            ew_launch(
                Which::MulPeriodic,
                kernels::ChainOp::Mul,
                total,
                &[(a, identity), (b, identity)],
                write,
            )
        };
        let arena_end = 16 * bytes;
        // sum, hard sigmoid of the sum, product of the two
        let swish = || {
            vec![
                Some(add(&[place(0), bias], place(1))),
                Some(sigmoid(place(1), place(2))),
                Some(mul(place(2), place(1), place(3))),
                Some(add(&[place(3), bias], place(4))),
            ]
        };
        let chain = grow_chain(&swish(), 0, arena_end).expect("one chain");
        assert_eq!(chain.last, 3);
        assert_eq!(chain.write, place(4));
        assert_eq!(chain.inputs.len(), 2);
        assert_eq!(chain.steps[1].lhs, kernels::ChainSrc::Acc);
        assert_eq!(chain.steps[2].lhs, kernels::ChainSrc::Acc);
        assert_eq!(chain.steps[2].rhs, kernels::ChainSrc::Step(0));
        // a dispatch after the run reads the sum, which the chain would never write: no prefix of the run leaves it to the members alone
        let mut shared = swish();
        shared.push(Some(add(&[place(1), bias], place(5))));
        assert!(grow_chain(&shared, 0, arena_end).is_none());
        // a dispatch after the run reads the product: the run ends at the product, which is written
        let mut shared = swish();
        shared.push(Some(add(&[place(3), bias], place(5))));
        let chain = grow_chain(&shared, 0, arena_end).expect("a chain");
        assert_eq!(chain.last, 2);
        assert_eq!(chain.write, place(3));
        // an intermediate that is a graph output (outside the arena) is never skipped
        assert!(grow_chain(&swish(), 0, 2 * bytes).is_none());
        // the third step writes over the sum's bytes: the fourth reads those bytes from memory, where the sum was never written, so it does not join
        let overwritten = vec![
            Some(add(&[place(0), bias], place(1))),
            Some(sigmoid(place(1), place(2))),
            Some(mul(place(2), bias, (Place::Seat(bytes + bytes / 2), bytes))),
            Some(mul(
                (Place::Seat(bytes + bytes / 2), bytes),
                place(1),
                place(6),
            )),
        ];
        let chain = grow_chain_to(&overwritten, 0, usize::MAX).expect("a chain");
        assert_eq!(chain.last, 2);
    }

    /// **The bias, scale and offset after a matrix-unit Conv run in the Conv's epilogue**, as does a lone Relu or Sigmoid, after any Conv kernel but the
    /// row one; a chain that reads the Conv's result any other way, that a later dispatch still reads, whose operand the tail kernel cannot index, or
    /// that has an `erf`, does not.
    ///
    /// **Mutation.** Take any of those chains for a tail, a lone sum for an activation, the row Conv for a kernel with a tail, or classify the per-filter
    /// operand as a tensor of the output's shape: an assertion below fails.
    #[test]
    fn a_chain_after_a_conv_joins_its_epilogue_only_when_the_tail_kernel_can_run_it() {
        let (filters, ho, wo) = (64_u32, 10_u32, 10_u32);
        let total = u64::from(filters * ho * wo);
        let bytes = total * 4;
        let identity = [1, u32::try_from(total).unwrap(), u32::MAX];
        let channel = [ho * wo, filters, u32::MAX];
        let scalar = [1, 1, u32::MAX];
        let (zero, one, two) = (
            (Place::Seat(0), bytes),
            (Place::Seat(bytes), bytes),
            (Place::Seat(2 * bytes), bytes),
        );
        let bias = (Place::Weights(8192), u64::from(filters) * 4);
        let scale = (Place::Weights(8448), 4);
        let step = |op, lhs, rhs| kernels::ChainStep { op, lhs, rhs };
        let steps = vec![
            step(
                kernels::ChainOp::Add,
                kernels::ChainSrc::In(0),
                kernels::ChainSrc::In(1),
            ),
            step(
                kernels::ChainOp::Mul,
                kernels::ChainSrc::In(2),
                kernels::ChainSrc::Acc,
            ),
        ];
        let arena_end = 4 * bytes;
        let conv = conv_launch(filters, ho, wo, one, zero);
        let chain = |steps: Vec<kernels::ChainStep>, bias_words: [u32; 3]| {
            chain_launch(
                total,
                &[(zero, identity), (bias, bias_words), (scale, scalar)],
                steps,
                two,
            )
        };
        let plan = plan_conv_tail(&conv, &chain(steps.clone(), channel), &[], arena_end)
            .expect("the tail fuses");
        assert_eq!(
            plan.tail.inputs,
            [
                conv_mma::TailInput::Conv,
                conv_mma::TailInput::Channel,
                conv_mma::TailInput::Scalar
            ]
        );
        assert_eq!(plan.inputs, [bias, scale]);
        // the depthwise tile kernel runs a tail too; the Convs that have no tail kernel do not
        let mut depthwise = conv_launch(filters, ho, wo, one, zero);
        depthwise.kernel = Which::ConvDepthwise3;
        assert!(
            plan_conv_tail(&depthwise, &chain(steps.clone(), channel), &[], arena_end).is_some()
        );
        // a ConvTranspose keeps its sizes in other words: 5x5 inputs of 8 channels into 64 filters of 10x10 pixels
        let mut transposed = conv_launch(filters, ho, wo, one, zero);
        transposed.kernel = Which::ConvTranspose;
        transposed.words = vec![
            8,
            ho / 2,
            wo / 2,
            filters,
            2,
            2,
            ho,
            wo,
            1,
            u32::try_from(total).unwrap(),
        ];
        assert!(
            plan_conv_tail(&transposed, &chain(steps.clone(), channel), &[], arena_end).is_some()
        );
        transposed.words[9] += 1;
        assert!(
            plan_conv_tail(&transposed, &chain(steps.clone(), channel), &[], arena_end).is_none()
        );
        // every `f32` Conv kernel but the row one runs a tail
        for kernel in [
            Which::Conv,
            Which::ConvDense,
            Which::ConvDirect3,
            Which::ConvTile3(kernels::Tile3 {
                stride: 1,
                filters: 2,
            }),
            Which::ConvPointwise,
            Which::ConvPointwiseNarrow,
            Which::ConvPointwiseHalf,
        ] {
            let mut exact = conv_launch(filters, ho, wo, one, zero);
            exact.kernel = kernel;
            assert!(
                plan_conv_tail(&exact, &chain(steps.clone(), channel), &[], arena_end).is_some(),
                "{kernel:?}"
            );
        }
        let mut row = conv_launch(filters, ho, wo, one, zero);
        row.kernel = Which::ConvRow;
        assert!(plan_conv_tail(&row, &chain(steps.clone(), channel), &[], arena_end).is_none());
        // a lone activation over the Conv's result is a tail of one step; a lone sum is not (it is no chain and no activation)
        let lone = |kernel, op| Launch {
            kernel,
            words: vec![u32::try_from(total).unwrap()],
            reads: vec![zero],
            write: two,
            tables: Vec::new(),
            total,
            shared: 0,
            ew: Some(Ew {
                op,
                operands: Vec::new(),
            }),
            block: 0,
            function: None,
            steps: Vec::new(),
            named: Named::of(&[], None),
        };
        for (kernel, op) in [
            (Which::Relu, kernels::ChainOp::Relu),
            (Which::Sigmoid, kernels::ChainOp::Sigmoid),
        ] {
            let plan = plan_conv_tail(&conv, &lone(kernel, op), &[], arena_end)
                .expect("a lone activation is a tail");
            assert_eq!(plan.tail.inputs, [conv_mma::TailInput::Conv]);
            assert_eq!(
                plan.tail.steps,
                [step(op, kernels::ChainSrc::In(0), kernels::ChainSrc::In(0))]
            );
            assert!(plan.inputs.is_empty());
        }
        assert!(
            plan_conv_tail(
                &conv,
                &lone(Which::Add, kernels::ChainOp::Add),
                &[],
                arena_end
            )
            .is_none()
        );
        let mut elsewhere = lone(Which::Relu, kernels::ChainOp::Relu);
        elsewhere.reads = vec![one];
        assert!(plan_conv_tail(&conv, &elsewhere, &[], arena_end).is_none());
        // an operand the tail kernel cannot index (a period that is no filter count)
        assert!(
            plan_conv_tail(
                &conv,
                &chain(steps.clone(), [3, 7, u32::MAX]),
                &[],
                arena_end
            )
            .is_none()
        );
        // a later dispatch that reads the Conv's result: it would never be written
        let reader = conv_launch(filters, ho, wo, zero, one);
        assert!(
            plan_conv_tail(&conv, &chain(steps.clone(), channel), &[reader], arena_end).is_none()
        );
        // ... unless its bytes are written again first
        let writer = conv_launch(filters, ho, wo, two, zero);
        let reader = conv_launch(filters, ho, wo, zero, one);
        assert!(
            plan_conv_tail(
                &conv,
                &chain(steps.clone(), channel),
                &[writer, reader],
                arena_end
            )
            .is_some()
        );
        // the Conv's result read as a per-filter operand, a finite outer, an output-shaped operand read by period, a partial overlap of the Conv's result
        let conv_as_channel = chain_launch(
            total,
            &[(zero, channel), (bias, channel), (scale, scalar)],
            steps.clone(),
            two,
        );
        assert!(plan_conv_tail(&conv, &conv_as_channel, &[], arena_end).is_none());
        assert!(
            plan_conv_tail(&conv, &chain(steps.clone(), [100, 64, 5]), &[], arena_end).is_none()
        );
        assert!(
            plan_conv_tail(
                &conv,
                &chain(steps.clone(), [2, u32::try_from(total).unwrap(), u32::MAX]),
                &[],
                arena_end
            )
            .is_none()
        );
        let overlapping = chain_launch(
            total,
            &[
                (zero, identity),
                ((Place::Seat(bytes / 2), 256), identity),
                (scale, scalar),
            ],
            steps.clone(),
            two,
        );
        assert!(plan_conv_tail(&conv, &overlapping, &[], arena_end).is_none());
        // a chain that does not read the Conv's result at all
        let unrelated = chain_launch(
            total,
            &[(one, identity), (bias, channel), (scale, scalar)],
            steps.clone(),
            two,
        );
        assert!(plan_conv_tail(&conv, &unrelated, &[], arena_end).is_none());
        // an erf is not run in the epilogue (its long body would be repeated for each element)
        let mut erf = steps;
        erf.push(step(
            kernels::ChainOp::Erf,
            kernels::ChainSrc::Acc,
            kernels::ChainSrc::Acc,
        ));
        assert!(plan_conv_tail(&conv, &chain(erf, channel), &[], arena_end).is_none());
    }

    /// **A chain may write over its own first input when every thread reads that element, whole and in order, before it writes it** (the arena of a
    /// graph ping-pongs between two buffers, so the bias, scale and offset after a convolution read buffer 0 and write buffer 1 and back): the three
    /// periodic dispatches become one chain. An operand at the result's bytes that is read any other way (a periodic one, which another thread's
    /// element may be the source of) still refuses the chain.
    ///
    /// **Mutation.** Refuse every overlap (the old rule) and the first assertion fails; allow every overlap and the second fails.
    #[test]
    fn a_chain_may_overwrite_an_input_it_reads_whole_and_in_order() {
        let total = 64 * 100;
        let bytes = total * 4;
        let identity = [1, u32::try_from(total).unwrap(), u32::MAX];
        let channel = [100, 64, u32::MAX];
        let (zero, one) = ((Place::Seat(0), bytes), (Place::Seat(bytes), bytes));
        let bias = (Place::Weights(0), 256);
        let scale = (Place::Weights(256), 4);
        let sum = |a, b| {
            ew_launch(
                Which::AddPeriodic,
                kernels::ChainOp::Add,
                total,
                &[a, b],
                one,
            )
        };
        let product = |a, b| {
            ew_launch(
                Which::MulPeriodic,
                kernels::ChainOp::Mul,
                total,
                &[a, b],
                zero,
            )
        };
        let arena_end = 4 * bytes;
        // add (bias per channel) then mul (a scalar): buffer 0 in, buffer 1 in the middle, buffer 0 out
        let launches = vec![
            Some(sum((zero, identity), (bias, channel))),
            Some(product((scale, [1, 1, u32::MAX]), (one, identity))),
        ];
        let chain = grow_chain(&launches, 0, arena_end).expect("the dispatches are one chain");
        assert_eq!((chain.last, chain.steps.len()), (1, 2));
        assert_eq!(chain.write, zero);
        // the result's bytes are also read through a periodic operand: a thread would overwrite what another still reads
        let launches = vec![
            Some(sum((zero, identity), (bias, channel))),
            Some(product((zero, channel), (one, identity))),
        ];
        assert!(grow_chain(&launches, 0, arena_end).is_none());
    }

    /// **A hard-swish (the hard sigmoid of `y`, then `y` times it) and the scalar scale after it are one chain with one input**: a unary head, the
    /// input read again by the product, its result written over the buffer the input came from.
    ///
    /// **Mutation.** Take the hard sigmoid for a dispatch without an elementwise form and the chain is not found.
    #[test]
    fn a_hard_swish_and_the_scale_after_it_are_one_chain() {
        let total = 64 * 100;
        let bytes = total * 4;
        let identity = [1, u32::try_from(total).unwrap(), u32::MAX];
        let (zero, one, two) = (
            (Place::Seat(0), bytes),
            (Place::Seat(bytes), bytes),
            (Place::Seat(2 * bytes), bytes),
        );
        let scale = (Place::Weights(0), 4);
        let step = kernels::ChainOp::HardSigmoid {
            alpha: 0x3E2A_AAAB,
            beta: 0x3F00_0000,
        };
        let launches = vec![
            Some(ew_launch(
                Which::HardSigmoid,
                step,
                total,
                &[(zero, identity)],
                one,
            )),
            Some(ew_launch(
                Which::MulPeriodic,
                kernels::ChainOp::Mul,
                total,
                &[(zero, identity), (one, identity)],
                two,
            )),
            Some(ew_launch(
                Which::MulPeriodic,
                kernels::ChainOp::Mul,
                total,
                &[(scale, [1, 1, u32::MAX]), (two, identity)],
                zero,
            )),
        ];
        let chain = grow_chain(&launches, 0, 4 * bytes).expect("one chain");
        assert_eq!(
            (chain.last, chain.steps.len(), chain.inputs.len()),
            (2, 3, 2)
        );
        assert_eq!(chain.steps[0].op, step);
        assert_eq!(chain.write, zero);
    }

    /// A program of `f32` values for the plan tests: `dims` a value (the one input first), `nodes` as `(operation, operands)` in order, each
    /// writing the next value, the last value the output port.
    fn written_program(dims: &[[u64; 4]], nodes: Vec<(GraphOp, Vec<u32>)>) -> GraphProgram {
        use tenta_schedule::graph::{Dim, GraphNode};
        let last = u32::try_from(dims.len() - 1).unwrap();
        GraphProgram {
            input_count: 1,
            weight_count: 0,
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
                    result: u32::try_from(index + 1).unwrap(),
                })
                .collect(),
            outputs: vec![last],
            input_symbols: vec![vec![0; 4]],
            symbol_bounds: BTreeMap::new(),
            work_per_request: 0,
        }
    }

    /// The launches of a written program as `prepare` names and places them (no kernel words and no table: the plan reads neither).
    fn written_launches(program: &GraphProgram, plan: &Plan) -> Vec<Launch> {
        let at = |value: u32| {
            (
                place(plan, value).expect("a place"),
                program
                    .bytes_with(value, &program.symbol_bounds)
                    .expect("bytes"),
            )
        };
        stated_steps(program, &plan.fused)
            .into_iter()
            .map(|(name, step)| {
                let write = step.write.unwrap_or(*program.outputs.first().unwrap());
                Launch {
                    kernel: Which::Relu,
                    words: Vec::new(),
                    reads: step.reads.iter().map(|value| at(*value)).collect(),
                    write: at(write),
                    tables: Vec::new(),
                    total: 0,
                    shared: 0,
                    ew: None,
                    block: 0,
                    function: None,
                    steps: Vec::new(),
                    named: Named {
                        copy: plan.copies.get(&name).copied().unwrap_or(PlacedCopy::None),
                        ..Named::of(&step.reads, step.write)
                    },
                }
            })
            .collect()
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

    /// **A split block runs no copy** (the ADR-0045 amendment of 2026-11-30, placed copies, on this backend's list): a value, its two halves, a
    /// computation on the second and the Concat of the three are eight dispatches as `prepare` writes them (a Concat is one an operand), and three
    /// under the shared planner's plan: both Slices and the three parts go, the halves are the value's own bytes, the value is written where the
    /// result holds it and the computed part where the result holds that. A load that places no copy keeps the eight and the load's places, and a
    /// seat too small for the placed plan keeps them too. A Slice with a step stays a dispatch.
    ///
    /// **Mutation.** Drop a launch the plan kept or keep one it elided (`placed_launches` by another index), place a launch's read by its
    /// write's value, state a part as reading every operand, or take a plan past the room: an assertion fails.
    #[test]
    fn a_split_block_runs_no_copy_under_the_planners_plan() {
        let whole = [1, 64, 8, 8];
        let half = [1, 32, 8, 8];
        let program = written_program(
            &[whole, whole, half, half, half, [1, 96, 8, 8], [1, 96, 8, 8]],
            vec![
                (GraphOp::Relu, vec![0]),
                (channels(0, 32), vec![1]),
                (channels(32, 64), vec![1]),
                (GraphOp::Sigmoid, vec![3]),
                (GraphOp::Concat { axis: 1 }, vec![2, 3, 4]),
                (GraphOp::Relu, vec![5]),
            ],
        );
        let plan = plan_of(&program, &[], Vec::new(), true).expect("a plan");
        assert_eq!(
            plan.copies.keys().copied().collect::<Vec<_>>(),
            [(1, 0), (2, 0), (4, 0), (4, 1), (4, 2)]
        );
        assert_eq!(
            plan.copies.get(&(2, 0)),
            Some(&PlacedCopy::Window {
                source: 1,
                at: 8192
            })
        );
        assert_eq!(
            plan.copies.get(&(4, 2)),
            Some(&PlacedCopy::Part {
                operand: 4,
                at: 16384
            })
        );
        let launches = written_launches(&program, &plan);
        assert_eq!(launches.len(), 8);
        // a part reads its own operand's bytes alone
        assert_eq!(launches[5].named.reads, [Some(3)]);
        let stated = stated_list(&launches, &BTreeMap::new());
        let (elided, arena) =
            plan_list(&program, &plan, &stated, false, plan.input_at).expect("the planner's plan");
        assert_eq!(elided, [1, 2, 4, 5, 6]);
        assert!(arena.arena_bytes_per_seat <= plan.input_at);
        let ran = placed_launches(&plan, launches, &elided, &arena).expect("the launches");
        let [first, sigmoid, last] = ran.as_slice() else {
            panic!("{} launches", ran.len());
        };
        let (Place::Seat(result), 24576) = last.reads[0] else {
            panic!("the result: {:?}", last.reads[0]);
        };
        assert_eq!(first.write, (Place::Seat(result), 16384));
        assert_eq!(sigmoid.reads, [(Place::Seat(result + 8192), 8192)]);
        assert_eq!(sigmoid.write, (Place::Seat(result + 16384), 8192));
        assert_eq!(
            (first.named.write, sigmoid.named.write, last.named.reads[0]),
            (Some(1), Some(4), Some(5))
        );
        // the input and the output port are no arena values: their places do not move
        assert_eq!(first.reads, [(place(&plan, 0).unwrap(), 16384)]);
        assert_eq!(last.write, (place(&plan, 6).unwrap(), 24576));
        // a seat with no room for the placed plan keeps the list
        let launches = written_launches(&program, &plan);
        let stated = stated_list(&launches, &BTreeMap::new());
        assert!(
            plan_list(
                &program,
                &plan,
                &stated,
                false,
                arena.arena_bytes_per_seat - 1
            )
            .is_none()
        );
        // a load that places none
        let unplaced = plan_of(&program, &[], Vec::new(), false).expect("a plan");
        assert!(unplaced.copies.is_empty());
        let launches = written_launches(&program, &unplaced);
        let stated = stated_list(&launches, &BTreeMap::new());
        assert!(plan_list(&program, &unplaced, &stated, false, unplaced.input_at).is_none());
        assert_eq!(
            unplaced.input_at, plan.input_at,
            "the seat is the load's plan either way"
        );
        // every second channel is no run of bytes
        let strided = written_program(
            &[whole, whole, half, half],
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
            plan_of(&strided, &[], Vec::new(), true)
                .expect("a plan")
                .copies
                .is_empty()
        );
    }

    /// **A Conv that takes its tail is planned as the one dispatch it is** (the placed-copies amendment's stated plan): the load's plan gives the
    /// activation's result the bytes of the Conv's input, free once the Conv alone has run; the fused Conv reads that input while it writes the
    /// result, so the list is stated with the pair's reads on one dispatch and the shared planner places the result beside the input. The other
    /// dispatches read each value where its writer wrote it, and a seat with no room for that plan gets none (no tail is then taken).
    ///
    /// **Mutation.** State the fused dispatch with the chain's reads alone or with the Conv's own write, or take the load's places for the fused
    /// list: the result lies on the input or a reader reads other bytes than its writer wrote.
    #[test]
    fn a_conv_with_its_tail_is_planned_as_one_dispatch() {
        let value = [1, 16, 8, 8];
        // a Relu stands for the Conv: the plan reads values and sizes alone
        let program = written_program(
            &[value; 6],
            vec![
                (GraphOp::Relu, vec![0]),
                (GraphOp::Relu, vec![1]),
                (GraphOp::Sigmoid, vec![2]),
                (GraphOp::Relu, vec![3]),
                (GraphOp::Relu, vec![4]),
            ],
        );
        let plan = plan_of(&program, &[], Vec::new(), true).expect("a plan");
        let launches = written_launches(&program, &plan);
        assert_eq!(
            launches[2].write, launches[1].reads[0],
            "the load's plan puts the activation's result on the Conv's input"
        );
        let tails: BTreeMap<usize, ConvTailPlan> = [(
            1,
            ConvTailPlan {
                tail: conv_mma::ConvTail {
                    name: String::new(),
                    inputs: vec![conv_mma::TailInput::Conv],
                    steps: Vec::new(),
                },
                inputs: Vec::new(),
                values: Vec::new(),
            },
        )]
        .into();
        let stated = stated_list(&launches, &tails);
        assert_eq!(stated.len(), 4);
        assert_eq!(
            (stated[1].reads.as_slice(), stated[1].write),
            (&[1][..], Some(3))
        );
        let (elided, arena) =
            plan_list(&program, &plan, &stated, true, plan.input_at).expect("the stated plan");
        assert!(elided.is_empty());
        // the launches as the fusion leaves them: the Conv writes the chain's result
        let mut fused = launches;
        let chain = fused.remove(2);
        fused[1].write = chain.write;
        fused[1].named.write = chain.named.write;
        let ran = placed_launches(&plan, fused, &elided, &arena).expect("the launches");
        assert!(!overlaps(ran[1].reads[0], ran[1].write));
        assert_eq!(ran[1].reads[0], ran[0].write);
        assert_eq!(ran[2].reads[0], ran[1].write);
        assert_eq!(ran[3].reads[0], ran[2].write);
        // without the restatement nothing is planned (the list has no copy), and a seat one value short has no plan
        let launches = written_launches(&program, &plan);
        assert!(plan_list(&program, &plan, &stated, false, plan.input_at).is_none());
        assert!(plan_list(&program, &plan, &stated, true, 4096).is_none());
        assert!(
            plan_list(
                &program,
                &plan,
                &stated_list(&launches, &BTreeMap::new()),
                false,
                plan.input_at
            )
            .is_none()
        );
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
        assert!(plan_of(&program(vec![1, 2]), &[], Vec::new(), true).is_ok());
        assert!(matches!(
            plan_of(&program(vec![2, 1]), &[], Vec::new(), true),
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
        let plan = plan_of(&fold.program, &fold.ports, Vec::new(), true).expect("a plan");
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
                    plan_of(&fold.program, &fold.ports, Vec::new(), true),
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
        let plain = plan_of(&folded.program, &[], Vec::new(), true).expect("a plan");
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
            let plan = Arc::new(plan_of(&program, &[], Vec::new(), true).expect("a plan"));
            let mut claim = NvidiaGraphClaim {
                load: 0,
                slot: 0,
                program: Arc::clone(&program),
                plan: Arc::clone(&plan),
                weights: None,
                max_requests: 1,
                conv_half: false,
                run: Some(Run {
                    kernels: Kernels::build(&card, Target::Sm86, false).expect("kernels"),
                    seats: vec![card.alloc(plan.seat_bytes as usize).expect("a seat")],
                    streams: vec![
                        card.create_stream(crate::driver::StreamKind::blocking())
                            .expect("a stream"),
                    ],
                    byte_tables: Vec::new(),
                    prepared: None,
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
                true,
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
                conv_half: false,
                run: Some(Run {
                    kernels: Kernels::build(&card, Target::Sm86, false).expect("kernels"),
                    seats,
                    streams,
                    byte_tables: Vec::new(),
                    prepared: None,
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
