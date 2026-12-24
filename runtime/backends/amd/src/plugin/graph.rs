// =============================================================================
// File: graph.rs
// Description: The AMD backend's tensor-graph loads (TF-P02-080 S6-AMD-2, ADR-0045): group 13 for
//              an onnx-graph v1 to v6 head and group 21's begin_graph_load and run_graph on gfx1201 —
//              the shared GPU admission and fused rewrite, kernel selection per fused dispatch,
//              the per-load code, geometry, queue and seat arenas, the host-figured pinned
//              staging, and one AQL batch per request with the shared barrier derivation.
// Example: let answer = graph::begin(&mut backend, device, &context, &hash, bytes, &load, &i, &o)?;
// =============================================================================

//! **What runs is the shared fused program** (S6 packet §3, decision S6-6). A head is admitted with
//! the table [`GPU_F32_REALIZATIONS`] at its profile version — the same
//! constant the host admits a two-tier load with, so the two cannot disagree (PM decision (5)) —
//! rewritten by [`fuse`], and every dispatch's arena offset is
//! read from that program's own plan, [`FusedProgram::arena`], never from the unfused [`plan`]
//! (erratum E6-1). The only thing this file decides is which of the eleven graph programs (S6-AMD-1's eight and
//! version 3's three) runs each
//! fused dispatch, and with what arguments.
//!
//! **One AQL batch per request.** A request's dispatches are published together and committed
//! once: first one strided copy a request input, from the pinned staging into the seat's device
//! buffer (the packet's second staging option, §4 — the stem Conv reading the staging over the bus
//! measured 0.40 ms alone, 0.07 ms from the card's memory), then the fused program's dispatches. A
//! dispatch carries the barrier bit exactly where [`dispatch_order`] puts one (RAW, WAR and WAW
//! over byte ranges, §3.1), the first node after the copies carries one, and the last packet
//! always does, because its completion signal is the request's. The first acquires at system scope (the host wrote the input and the kernel
//! arguments), the last releases at system scope (the host reads the outputs); the rest use agent
//! scope.
//!
//! **What a load holds, and who is charged for it.**
//!
//! - *Device memory, in this backend's graph class* (packet §8 rule 1): the weights span, the
//!   per-load geometry buffer ([`program_geometry_bytes`], page-rounded) and one buffer a seat —
//!   its fused arena, its device copy of the request inputs and those copies' argument page — and,
//!   **once a card and security context**, one graph executor: its AQL queue (EOP and context-save
//!   areas) and the code buffer of the graph programs ([`GRAPH_CODE_BYTES`], decision S6-4), shared
//!   by every graph load of that card, envelope and incarnation (the ADR-0039 amendment of
//!   2026-11-02, [`crate::plugin::graph_queue`]). Each is charged at the card's 2 MiB granule, as KFD
//!   charges it, to the card's graph account (no cap of its own since the ADR-0047 amendment of
//!   2026-12-01: the host's account holds the graphs to the card's room under `--vram`), all before
//!   the first allocation; the executor by the load that finds its key without
//!   one, refunded with its last holder (a fenced one's once its queue is proven destroyed). **The host sees every one of them** (PM decision (3)): the answered
//!   `arena_bytes_per_seat` is the backend's whole per-seat cost (the ADR-0045 note of 2026-10-13)
//!   — the granule-charged fused arena plus this seat's share of what this load's begin charged
//!   beside the arenas (its geometry, and the executor when it paid for it) — so the host's
//!   `seats × arena + span` is at least what the begin charged the card, and equal at one seat.
//! - *Pinned host memory, on the host's account* (rule 3): one `HostData` staging buffer of exactly
//!   [`program_host_staging_bytes`] — every seat's input and output halves, then one kernel-argument
//!   block a seat (PM decision (1); a seat's own since the ADR-0045 note of 2026-11-30, so a call's
//!   requests run at once on the load's seats) — which the host computes and charges by the same
//!   function. The geometry blocks are built on the host and streamed into the device buffer; their
//!   host bytes are at most [`program_geometry_bytes`], which the host charges with the staging (PM
//!   decision (4)).
//!
//! **One weights span for several loads of one graph file** (ABI 39 group 37, the ADR-0013
//! amendment of 2026-11-01). A span lives in [`CardGraphs`]'s span table with a holder count and its
//! granule charge; a load names the span it reads. `share_graph_weights` lets a load that has
//! written nothing take a reference on the span of a sealed graph model of the same device whose
//! manifest span root hash is the load's, and gives back the span it allocated at its begin. The
//! class charges a span once, at the load that allocated it; a sharing load is charged its run
//! state only, and a chunk written to it is verified and not written, so a running kernel never sees
//! the span it reads rewritten. The span is freed with its last holder, in any order; a fenced
//! holder that goes keeps the span's charge for good. A begin whose root a sealed, live graph of the
//! device already holds takes no span (and charges none) until its first chunk, so a load the host
//! will have share is never refused for a span it does not keep.
//!
//! **A run holds its seat and its executor, not the lock.** `run_graph` takes the load's run state
//! (staging, arenas) and its graph executor (queue, signal, code) out under the backend lock and
//! gives them back afterwards, so a release while a run is in flight answers `BUSY`, as does a
//! second seat's run while the load's one argument block is in use. **A run of another load of the
//! same key waits** for the executor (the backend's condition, the lock given up meanwhile), first
//! come first served; it is refused (`BUSY`, retryable) only once it has waited its own deadline
//! (`QUEUE_WAIT_DEADLINE`, 60 s) behind a line of healthy runs, never at once because the queue is
//! held. A request whose completion is not proven fences the load and its executor: their run state and
//! charges are kept, never reported as an answer (ADR-0032; control C29 is S6-Z's), every waiting
//! and later run of a load on that executor is refused `DEVICE_LOST`, the next load of the key
//! starts a fresh executor, and the kept charges come back once the fenced executor's last holder
//! is gone and its queue is proven destroyed. Another security context's executor is untouched.
//!
//! **`UNSUPPORTED` only at load** (ADR-0045): admission's refusals and a graph past a program's
//! limits. A run answers `INVALID`, `BUSY`, `DEVICE_LOST` or `PANIC`.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use crate::aql::{FenceScope, KernelDispatchPacket};
use crate::emitter::Emitter;
use crate::emitter::graph_program::{
    BatchNormArguments, ChainArguments, ChainKind, ConvArguments, ConvTransposeArguments,
    EmbeddingArguments, GRAPH_ADD_DIV, GRAPH_ADD_EQUAL, GRAPH_ADD_MUL, GRAPH_ADD_PRELU,
    GRAPH_ADD_SUB, GRAPH_CHAIN_ELEMENT_LIMIT, GRAPH_CHAIN_OPERANDS, GRAPH_CHAIN_RANK,
    GRAPH_CHAIN_RECORD_BYTES, GRAPH_CODE_BYTES, GRAPH_COPY_SCATTER, GRAPH_COPY_SIGMOID,
    GRAPH_MODULE_BYTES, GRAPH_THREADS, GatherArguments, GatherGeometry, GlobalPoolArguments,
    GraphArgumentError, GraphConvShape, GraphKernel, GraphPoolShape, LayerNormArguments,
    MatMulArguments, PickResult, PoolArguments, ResizeLinearArguments, RowPickArguments,
    SoftmaxArguments, TranscendArguments, TranscendOperation, TransposeTileArguments,
    UnaryArguments, UnaryOperation, conv_tail_sums_a_tensor, resize_linear_block,
    row_major_strides, slice_axis, swaps_last_two,
};
use crate::kernels::chunk::{DEVICE_ALLOCATION_GRANULE_BYTES, DRIVER_HEADROOM_BYTES};
use crate::kernels::fences::{Fences, Order};
use crate::memory::{ChargedAs, MemoryBuffer, MemoryKind};
use crate::plugin::error::AmdPluginRefusal;
use crate::plugin::executor::AmdBackend;
use crate::plugin::graph_queue::{Attempt, CardQueues, QueueKey, Take, until_done};
use crate::queue::{CompletionSignal, NativeQueue};
use crate::submit::NativeContext;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::graph::{
    GRAPH_MAX_REQUESTS, GRAPH_MAX_SEATS, graph_signature_hash, graph_snapshot_hash,
};
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ContentHashRepr, DeviceHandle, GraphLoadAnswerRepr, GraphLoadRepr, GraphOutputRepr,
    GraphPortRepr, GraphTensorRepr, ModelArtifactLoadCapabilityRepr, ModelHandle,
    ModelLoadContextRepr, ModelLoadHandle, ProfileRefRepr, SeatContextRepr, SecurityEnvelope,
    WorkspaceHandle,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{
    ExecutionManifest, LeafLedger, LeafRefusal, OnnxGraphParseLimits, ProfileDescriptor,
    decode_onnx_graph_head, onnx_graph_body_hash, onnx_graph_dtype_width, onnx_graph_identity,
};
use tenta_schedule::byte_input::{BYTE_VALUES, BytePort, byte_table, fold_byte_ports};
use tenta_schedule::graph::{
    AMD_QUEUE_BACKEND_ID, ByteRange, CopyPlacement, Dim, Epilogue, FusedProgram, FusedStep,
    GraphOp, GraphProgram, GraphRefusal, GroupMember, GroupRole, GroupSource, GroupStep, NodeStep,
    PadFold, PadFolding, PlacedCopy, PlacedStep, Space, StagingLayout, StepGrouping, ValueLocation,
    admit, backend_realizations, dispatch_access, dispatch_order, fold_pads, fuse, fuse_views,
    group_steps, place_copies, program_geometry_bytes, program_host_staging_bytes,
    resize_linear_axis, slice_run, step_dispatches, step_geometry_bytes,
};

#[cfg(test)]
use tenta_schedule::graph::FusionSite;
#[cfg(doc)]
use tenta_schedule::graph::plan;

/// **The cap of a card's graph account: none** (the ADR-0047 amendment of 2026-12-01 retired
/// decision S6-3's 1 GiB). The account counts every live graph load's device bytes, granule-charged,
/// on the card's one ledger; the host's graph account holds them to the card's room under `--vram`
/// before a begin, and KFD refuses what the card cannot back.
const AMD_GRAPH_ACCOUNT_UNCAPPED: u64 = u64::MAX;

/// The longest a request's batch may take before its completion is declared unproven.
const RUN_DEADLINE: Duration = Duration::from_secs(60);

/// **The most dispatches one batch carries**: half the queue's ring (131,072 packets), so a batch
/// never wraps onto packets the processor has not retired. A larger graph is refused at load, and a
/// call whose requests together pass it runs them one batch a request ([`call_fits_one_batch`]).
pub(crate) const MAX_GRAPH_DISPATCHES: usize = 65_536;

/// Whether `requests` requests of `packets` packets each (a request's dispatches and its input
/// copies) are one batch within [`MAX_GRAPH_DISPATCHES`].
pub(crate) const fn call_fits_one_batch(requests: usize, packets: usize) -> bool {
    match requests.checked_mul(packets) {
        Some(all) => all <= MAX_GRAPH_DISPATCHES,
        None => false,
    }
}

/// Bytes of one dispatch's kernel-argument block: the host's figure (`GRAPH_KERNARG_BYTES`), and
/// at least every graph program's own block.
const KERNARG_BLOCK: u64 = tenta_schedule::graph::GRAPH_KERNARG_BYTES;

#[cfg(test)]
static UNFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **The variant a new load runs**: the fused program, except in a test build that asked for the
/// unfused one (control C32).
fn fused_variant() -> bool {
    #[cfg(test)]
    {
        !UNFUSED.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// Makes the loads that begin from now on run unfused (`true`) or fused, in this test process.
#[cfg(test)]
pub(crate) fn run_unfused_for_a_test(unfused: bool) {
    UNFUSED.store(unfused, std::sync::atomic::Ordering::SeqCst);
}

/// Why a graph call is refused, and the status it crosses as.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CardGraphError {
    /// A malformed call or artifact.
    Invalid(&'static str),
    /// Something this backend does not run — only ever at load.
    Unsupported(&'static str),
    /// Ordinary and retryable: a busy seat, a full graph class, a release while a run holds the
    /// load, an allocation the card could not make.
    Busy(&'static str),
    /// A handle of another context or incarnation.
    Denied,
    /// A handle released twice.
    AlreadyReleased,
    /// The head's admission or plan refusal.
    Admission(GraphRefusal),
    /// A weights write the leaf ledger refused.
    Leaf(LeafRefusal),
    /// A refusal of the backend's own state (draining, a stale handle, an unknown device, a card
    /// whose context could not be opened), kept whole: it crosses as its own status and records
    /// its own reason (ABI 42 group 39).
    Backend(AmdPluginRefusal),
    /// The card did not complete a request, or a run state is fenced.
    Device(String),
    /// The card's graph executor (its number) is out with another run: [`claim_waiting`] waits for
    /// it. Crosses as `BUSY` only from a bare [`claim`], which no production word calls.
    QueueHeld(u64),
}

impl CardGraphError {
    /// The one mapping to a status: its class's (`plugin::reason`'s facts for the shared layer).
    #[must_use]
    pub(crate) fn status(&self) -> Status {
        tenta_device::plugin::refusal::BackendRefusal::class(self).status()
    }

    fn backend(refusal: &AmdPluginRefusal) -> Self {
        Self::Backend(refusal.clone())
    }
}

impl From<GraphArgumentError> for CardGraphError {
    fn from(error: GraphArgumentError) -> Self {
        match error {
            GraphArgumentError::Allocation(_) => {
                Self::Busy("host memory for a geometry could not be reserved")
            }
            _ => Self::Unsupported("a dispatch past the gfx1201 graph programs' limits"),
        }
    }
}

type Symbols = BTreeMap<u32, (u64, u64)>;

// ---- the profile and its capability row -------------------------------------------------------

fn hash_repr(hash: &ContentHash) -> Result<ContentHashRepr, CardGraphError> {
    ContentHashRepr::of(hash).map_err(|_| CardGraphError::Invalid("content hash"))
}

/// The `onnx-graph` profile versions this backend loads: version 1 (the S2 schema table),
/// version 2 (Concat, Mul and Slice added), version 3 (BatchNormalization, ConvTranspose,
/// GlobalAveragePool and HardSigmoid added), version 4 (AveragePool, Div, MatMul, Pow, ReduceMean,
/// Softmax-11, Sqrt, Squeeze, Sub and Unsqueeze added), version 5 (Softmax-13 and Split, which
/// the shared compile expands into Transpose, Slice and the last-axis Softmax) and version 6 (Cast,
/// Clip, Cos, Equal, Erf, Exp, PRelu, Reciprocal, Sin, Softplus, Tanh, Where and the wider Conv-11:
/// one-dimensional, grouped and dilated; ADR-0045 amendments of 2026-11-01), version 7 (Supertonic-3's
/// structural operators: ConstantOfShape, the constant list, Expand, Gather as an embedding lookup,
/// Gemm, LayerNormalization, Pad, ReduceSum and Tile) and version 8 (the linear Resize over
/// `half_pixel`; ADR-0045 amendment of 2026-12-01).
const PROFILE_VERSIONS: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

/// The profile of `version` this backend loads graphs under: `onnx-graph` with the S2 grammar and
/// that version's schema table.
fn profile_of(version: u32) -> Result<(ProfileDescriptor, ProfileRefRepr), CardGraphError> {
    let digest = tenta_device::plugin::conformance::onnx_graph_schema_table_digest(version)
        .ok_or(CardGraphError::Unsupported("profile version"))?;
    let descriptor = ProfileDescriptor {
        name: "onnx-graph".into(),
        version,
        body_hash: onnx_graph_body_hash().map_err(|_| CardGraphError::Invalid("body hash"))?,
        schema_ref: ContentHash::new(
            SchemaId::new("onnx-schema-table", version)
                .map_err(|_| CardGraphError::Invalid("schema"))?,
            digest,
        ),
    };
    let repr = ProfileRefRepr::new(
        &descriptor.name,
        descriptor.version,
        hash_repr(&descriptor.body_hash)?,
        hash_repr(&descriptor.schema_ref)?,
    )
    .map_err(|_| CardGraphError::Invalid("profile"))?;
    Ok((descriptor, repr))
}

/// The profile version `requested` names, if it names one this backend loads.
fn graph_profile_version(requested: &ProfileRefRepr) -> Option<u32> {
    PROFILE_VERSIONS
        .into_iter()
        .find(|version| profile_of(*version).is_ok_and(|(_, own)| own == *requested))
}

/// The profile row of `version`, for the controls.
#[cfg(test)]
pub(crate) fn profile_for_a_test(version: u32) -> Option<ProfileRefRepr> {
    profile_of(version).ok().map(|(_, own)| own)
}

/// Whether `requested` names an `onnx-graph` profile this backend loads graphs under.
#[must_use]
pub(crate) fn is_graph_profile(requested: &ProfileRefRepr) -> bool {
    graph_profile_version(requested).is_some()
}

/// **The `onnx-graph` capability row of the requested profile** (packet §7; versions 1 to 8): fixed
/// code 0 (`f32`) only, no registry code, schedule class 1.
///
/// # Errors
/// A profile this backend does not load.
pub(crate) fn capability(
    requested: &ProfileRefRepr,
) -> Result<ModelArtifactLoadCapabilityRepr, CardGraphError> {
    let version = graph_profile_version(requested).ok_or(CardGraphError::Unsupported("profile"))?;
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

// ---- the plan: kernel selection over the fused program ----------------------------------------

/// What one dispatch computes, with the parameters its program's builder takes.
#[derive(Clone, Debug, PartialEq)]
enum CardOp {
    /// Conv, with the F1 Relu epilogue when `relu`.
    Conv {
        shape: GraphConvShape,
        relu: bool,
        /// The input is `[N, C, W]`, read as `[N, C, 1, W]`: a Pad of the last axis folded into the
        /// Conv's own padding ([`pad_steps`]).
        rows: bool,
        /// The padding reads the nearest element inside (a folded Pad of mode `edge`; the depthwise
        /// program only).
        edge: bool,
        /// The SiLU epilogue ([`silu_of`]), `Some(sigmoid_first)`: the Sigmoid and Mul the chain
        /// program ran after the Conv, in the Mul's operand order.
        silu: Option<bool>,
        /// The tail ([`tail_of`]): the chain operations the Conv's own dispatch runs on its
        /// outputs, `(kind, stream_right)` each; a binary operation's own operand is one of the
        /// step's last reads, in order ([`conv_reads`]).
        tail: Vec<(ChainKind, bool)>,
    },
    Pool {
        shape: GraphPoolShape,
    },
    Unary(UnaryOperation),
    /// Add; F2 gathers the operand at `position` through a Resize's `scales`.
    Add {
        gather: Option<(usize, Vec<f32>)>,
    },
    /// Mul-7 (version 2): the Add program's broadcast with its multiply flag.
    Mul,
    /// Slice-13 (version 2), as the node states it: `(axis, start, end, step)`, the axis possibly
    /// negative.
    Slice {
        selection: Vec<(i64, i64, i64, i64)>,
    },
    /// One operand of a Concat-13 (version 2) scattered into its part of the result: the step
    /// reads every operand (the earlier ones' extents place this one) and copies operand
    /// `operand`. A Concat of `n` operands is `n` such dispatches.
    ConcatPart {
        axis: i64,
        operand: usize,
    },
    Resize {
        scales: Vec<f32>,
    },
    /// The linear Resize of profile version 8 (ADR-0045 amendment of 2026-12-01): the planes of
    /// `[N, C, H, W]` through the host's taps (`tenta_schedule::graph::resize_linear_axis`).
    ResizeLinear {
        scales: Vec<f32>,
    },
    /// Transpose, with F3's Sigmoid epilogue when `sigmoid`.
    Transpose {
        perm: Vec<usize>,
        sigmoid: bool,
    },
    /// Reshape, Identity and port copies: a contiguous copy.
    Copy,
    /// BatchNormalization-9 (version 3), `epsilon` as f32 bits; reads `x`, `scale`, `bias`,
    /// `mean`, `var`.
    BatchNorm {
        epsilon: u32,
    },
    /// GlobalAveragePool-1 (version 3).
    GlobalAveragePool,
    /// ConvTranspose-11 (version 3), kernel equal to stride.
    ConvTranspose {
        kernel: [u64; 2],
    },
    /// Sub-7 (version 4): the Add program's broadcast with its subtract flag.
    Sub,
    /// Div-7 (version 4): the Add program's broadcast with its divide flag.
    Div,
    /// ReduceMean-11 over the last axis (version 4): the GlobalAveragePool program over rows.
    ReduceMean,
    /// AveragePool-11 (version 4, no padding): the MaxPool program with its divisor word.
    AveragePool {
        kernel: [u64; 2],
        strides: [u64; 2],
    },
    /// Softmax-11 over the last axis (version 4).
    Softmax,
    /// MatMul-9 (version 4), ranks 2 to 4.
    MatMul,
    /// Erf, Tanh, Sin, Cos, Exp and Softplus (version 6): the transcendental program.
    Transcend(TranscendOperation),
    /// PRelu-16 (version 6): the Add program's broadcast with its PRelu flag.
    PRelu,
    /// Equal-19 on f32 (version 6): the Add program's broadcast with its Equal flag, into the bool
    /// byte.
    Equal,
    /// Where-16 (version 6): three broadcast operands.
    Where,
    /// Expand-13 (version 7): the strided copy with stride zero on the repeated axes.
    Expand,
    /// Tile-13 (version 7): the strided copy, each repeated axis two (the repeats read stride zero).
    Tile,
    /// Pad-19 (version 7): the strided copy through clamped tables, `constant` filling outside the
    /// window with `value` (f32 bits).
    Pad {
        before: Vec<u64>,
        edge: bool,
        value: u32,
    },
    /// The float ConstantOfShape-9 (version 7): the unary program's fill.
    Fill {
        value: u32,
    },
    /// The constant list (version 7): the strided copy from its own geometry block.
    ConstantList {
        values: Vec<u32>,
    },
    /// Gather-11 on axis 0 with `int64` indices (version 7).
    Embedding,
    /// ReduceSum-13 over the last axis (version 7): the GlobalAveragePool program's row sums.
    ReduceSum,
    /// ArgMax-11 (the token as `int64`) or ReduceMax-11 (the value as `f32`) over the last axis
    /// (the version 7 amendment of 2026-11-04): the row-pick program.
    Pick(PickResult),
    /// LayerNormalization-17 over the last axis (version 7), `epsilon` as f32 bits.
    LayerNorm {
        epsilon: u32,
    },
    /// **An elementwise chain** (TF-P02-082 performance slice): consecutive Add, Mul, Sub and Div
    /// dispatches, each reading the previous one's result, as one dispatch of the chain program;
    /// operation `j` is `(kind, the stream is its second operand)`, the step reads the head's two
    /// operands and then one operand a later operation ([`chain_of`]).
    Chain {
        ops: Vec<(ChainKind, bool)>,
    },
    /// **The first half of a lowered Conv** ([`patch_steps`]): the patch matrix of the Conv
    /// `shape` (group one) written into the seat's patch region; reads the Conv's `x` and `w` (the
    /// weights only for their shape).
    Patches {
        shape: GraphConvShape,
    },
    /// **The second half of a lowered Conv**: the tiled pointwise product over the patch region with
    /// the Conv's weights read as `[M, C · kh · kw]` and its bias, the F1 Relu when `relu`; reads
    /// the Conv's `x` (for its shape), `w` and bias.
    PatchedConv {
        shape: GraphConvShape,
        relu: bool,
        silu: Option<bool>,
    },
    /// **A Concat of Slices of one source in one copy** ([`view_steps`]): the result row-major over
    /// `axes` (`(extent, stride)`), each element the source's (the step's one read) at `base + Σ
    /// coordinate · stride`.
    StridedView {
        axes: Vec<(u64, u64)>,
        base: u64,
    },
    /// **One operand of a Concat written straight into the Concat that reads its result**
    /// ([`nested_concat_steps`]): operand `operand` of the inner Concat (on `axis`, whose operands the
    /// step reads), placed in the outer result (the step's target) whose last axis, `outer_axis`, holds
    /// the inner result flattened from that axis on, starting at `offset` along it.
    ConcatInto {
        axis: usize,
        operand: usize,
        outer_axis: usize,
        offset: u64,
    },
}

/// Where a dispatch writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CardTarget {
    /// A value at its planned location.
    Value(u32),
    /// An output port's staging, filled with `value` by a port copy.
    Port { port: usize, value: u32 },
    /// The seat's patch region, the patch matrix of the lowered Conv whose result is `value`.
    Patches { value: u32 },
}

impl CardTarget {
    /// The value it holds (a patch matrix's: the lowered Conv's result).
    const fn value(self) -> u32 {
        match self {
            Self::Value(value) | Self::Port { value, .. } | Self::Patches { value } => value,
        }
    }
}

/// One dispatch of the program a load runs.
#[derive(Clone, Debug)]
struct CardStep {
    /// The node it computes (the chain's first for a chain), `None` for a port copy.
    node: Option<usize>,
    kernel: GraphKernel,
    op: CardOp,
    reads: Vec<u32>,
    target: CardTarget,
    /// Whether the packet carries the AQL barrier bit.
    barrier: bool,
    /// Its geometry block's offset in the load's geometry buffer, and the bytes reserved for it.
    geometry: (u64, u64),
}

/// **Everything a load computes once, at `begin_graph_load`**: the dispatches, the fused program
/// with its own arena plan, the staging layout and the byte figures of every buffer.
#[derive(Debug)]
pub(crate) struct CardPlan {
    steps: Vec<CardStep>,
    fused: FusedProgram,
    layout: StagingLayout,
    /// Per weight value, its byte offset in the span.
    weight_offsets: Vec<u64>,
    /// One seat's staging pair: its input half, page-rounded, then its output half.
    input_half: u64,
    seat_staging: u64,
    /// Where the seats' kernel-argument blocks start in the staging buffer, and one seat's bytes.
    kernarg_offset: u64,
    kernarg_seat_bytes: u64,
    /// The pinned staging the host charges: [`program_host_staging_bytes`].
    staging_bytes: u64,
    /// The geometry blocks' bytes: [`program_geometry_bytes`].
    geometry_bytes: u64,
    /// One seat's fused arena, as planned.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "a figure the controls read; the buffers use the offsets below"
        )
    )]
    arena: u64,
    /// **One seat's device buffer**: the fused arena, then (page-aligned, at `input_copy_at`) the
    /// request's inputs copied out of the pinned staging by one strided copy a port before the
    /// batch's first node, then (at `copy_tail_at`) each copy's kernel-argument block and its
    /// one-axis geometry, [`COPY_TAIL_BYTES`] a port.
    input_copy_at: u64,
    copy_tail_at: u64,
    /// **The patch region** (page-aligned, at `patches_at`, after the copies' tails): the largest
    /// patch matrix a lowered Conv writes at the max bounds, `patches_bytes` (zero when no Conv is
    /// lowered). The lowered Convs run one after another, so one region serves them all.
    patches_at: u64,
    patches_bytes: u64,
    seat_device_bytes: u64,
    /// Per input port, the dtype a request carries it in and its offset in a seat's input staging: the admitted
    /// program's, where a port of bytes is a byte (the program this plan runs reads it as `f32`, [`fold_byte_ports`]).
    wire_inputs: Vec<(u32, u64)>,
    /// **The folded ports of bytes** (ADR-0045 amendment of 2026-11-30, the byte input): each one's table and its
    /// lookups' kernel-argument blocks lie in a seat's device buffer at `byte_tails_at`, after the copies' tails.
    byte_ports: Vec<CardBytePort>,
}

impl CardPlan {
    /// The most packets that bring one seat's inputs onto the card: a copy a port, a port of bytes its lookups.
    fn input_packets(&self) -> usize {
        self.byte_ports.iter().fold(
            self.wire_inputs.len().saturating_sub(self.byte_ports.len()),
            |packets, byte| packets.saturating_add(byte.lookups as usize),
        )
    }
}

/// One folded port of bytes in a seat's device buffer: its table of `channels * 256` f32 at `table_at`, then a
/// kernel-argument block a lookup at `blocks_at`, `lookups` of them at the max bounds (one a batch element and channel).
#[derive(Clone, Debug)]
struct CardBytePort {
    fold: BytePort,
    table_at: u64,
    blocks_at: u64,
    lookups: u64,
}

/// The lookups one port of bytes may take: a batch element and a channel each.
const BYTE_LOOKUP_CAP: u64 = 16;

/// Bytes each input port's copy takes at the end of a seat's device buffer: its kernel-argument
/// block, then its geometry block (one 32-byte axis record, in a 256-byte slot).
const COPY_TAIL_BYTES: u64 = KERNARG_BLOCK + 256;

/// The plan's figures, read by the controls (C8, C10, C12, C35).
#[cfg(test)]
impl CardPlan {
    /// The fusion sites the load's dispatches absorbed (control C12's lineage).
    #[must_use]
    pub(crate) fn sites(&self) -> &[FusionSite] {
        &self.fused.sites
    }

    /// The arena a seat holds, in bytes (a test's figure).
    #[cfg(test)]
    pub(crate) const fn arena_bytes(&self) -> u64 {
        self.fused.arena.arena_bytes_per_seat
    }

    /// The dispatches a request publishes.
    #[must_use]
    pub(crate) fn dispatches(&self) -> usize {
        self.steps.len()
    }

    /// The dispatches that carry the barrier bit, by index.
    #[must_use]
    pub(crate) fn barriers(&self) -> Vec<usize> {
        self.steps
            .iter()
            .enumerate()
            .filter(|(_, step)| step.barrier)
            .map(|(index, _)| index)
            .collect()
    }

    /// Each dispatch's program, in order.
    #[must_use]
    pub(crate) fn kernels(&self) -> Vec<GraphKernel> {
        self.steps.iter().map(|step| step.kernel).collect()
    }

    /// The arena one seat holds, as planned over the dispatches the load runs.
    #[must_use]
    pub(crate) const fn arena(&self) -> u64 {
        self.arena
    }

    /// One seat's device buffer: the arena, the input copies and their argument blocks.
    #[must_use]
    pub(crate) const fn seat_device_bytes(&self) -> u64 {
        self.seat_device_bytes
    }

    /// The pinned staging the load allocates (the host's figure, control C35).
    #[must_use]
    pub(crate) const fn staging_bytes(&self) -> u64 {
        self.staging_bytes
    }

    /// The geometry blocks' bytes.
    #[must_use]
    pub(crate) const fn geometry_bytes(&self) -> u64 {
        self.geometry_bytes
    }

    /// Per input port, the dtype a request carries and its offset in a seat's input staging.
    #[must_use]
    pub(crate) fn wire_inputs(&self) -> &[(u32, u64)] {
        &self.wire_inputs
    }

    /// Per folded port of bytes: the port, its lookups at the max bounds, and its table's and its blocks' places
    /// in a seat's device buffer.
    #[must_use]
    pub(crate) fn byte_lookups(&self) -> Vec<(u32, u64, u64, u64)> {
        self.byte_ports
            .iter()
            .map(|byte| (byte.fold.port, byte.lookups, byte.table_at, byte.blocks_at))
            .collect()
    }

    /// Each dispatch's operation, by name (`Conv`, `StridedView`, `ConcatInto`, ...), in order.
    #[must_use]
    pub(crate) fn operations(&self) -> Vec<String> {
        self.steps
            .iter()
            .map(|step| {
                format!("{:?}", step.op)
                    .split(|c: char| !c.is_alphanumeric())
                    .next()
                    .unwrap_or_default()
                    .to_owned()
            })
            .collect()
    }

    /// One seat's patch region: the largest patch matrix of a lowered Conv.
    #[must_use]
    pub(crate) const fn patches_bytes(&self) -> u64 {
        self.patches_bytes
    }

    /// **Every pair of dispatches the list runs unordered** (`(j, k)`, `j < k`): `k` reads what `j`
    /// writes, writes what `j` reads, or writes what `j` writes (two parts of one Concat excepted),
    /// and no dispatch in `j + 1 ..= k` carries the barrier. Pairwise over the whole list, apart from
    /// the greedy walk that places the barriers; a dispatch whose access cannot be stated meets
    /// everything.
    #[must_use]
    pub(crate) fn unordered_hazards(&self, program: &GraphProgram) -> Vec<(usize, usize)> {
        let access: Vec<_> = self
            .steps
            .iter()
            .map(|step| {
                card_step_access(program, &self.fused, &self.layout, step, self.patches_bytes)
            })
            .collect();
        let meets =
            |a: &[ByteRange], b: &[ByteRange]| a.iter().any(|x| b.iter().any(|y| x.overlaps(y)));
        let concat = |step: &CardStep| match (&step.op, step.target) {
            (CardOp::ConcatPart { .. } | CardOp::ConcatInto { .. }, CardTarget::Value(v)) => {
                Some(v)
            }
            _ => None,
        };
        let mut found = Vec::new();
        for k in 0..self.steps.len() {
            for j in 0..k {
                if self.steps[j + 1..=k].iter().any(|step| step.barrier) {
                    continue;
                }
                let hazard = match (&access[j], &access[k]) {
                    (Some((jr, jw)), Some((kr, kw))) => {
                        let parts = concat(&self.steps[j]).is_some()
                            && concat(&self.steps[j]) == concat(&self.steps[k]);
                        meets(jw, kr) || meets(jr, kw) || (!parts && meets(jw, kw))
                    }
                    _ => true,
                };
                if hazard {
                    found.push((j, k));
                }
            }
        }
        found
    }

    /// The pairs `(conv, k)` where `conv` is a Conv dispatch carrying a SiLU epilogue (direct, lane,
    /// depthwise or tiled; a lowered product reads the patch region) and a later dispatch `k` writes
    /// bytes of a value that Conv reads: the write-after-read the fold opens.
    #[must_use]
    pub(crate) fn silu_convs_overwritten(&self, program: &GraphProgram) -> Vec<(usize, usize)> {
        let mut found = Vec::new();
        for (conv, step) in self.steps.iter().enumerate() {
            if !matches!(step.op, CardOp::Conv { silu: Some(_), .. }) {
                continue;
            }
            let Some((reads, _)) =
                card_step_access(program, &self.fused, &self.layout, step, self.patches_bytes)
            else {
                continue;
            };
            for (k, later) in self.steps.iter().enumerate().skip(conv + 1) {
                if let Some((_, writes)) = card_step_access(
                    program,
                    &self.fused,
                    &self.layout,
                    later,
                    self.patches_bytes,
                ) && reads.iter().any(|r| writes.iter().any(|w| r.overlaps(w)))
                {
                    found.push((conv, k));
                }
            }
        }
        found
    }
}

const fn round_up(bytes: u64, unit: u64) -> Option<u64> {
    match bytes.checked_add(unit - 1) {
        Some(value) => Some(value / unit * unit),
        None => None,
    }
}

/// The card's charge for one allocation of `bytes`: its 2 MiB granule (zero for none).
fn granule(bytes: u64) -> Option<u64> {
    round_up(bytes, DEVICE_ALLOCATION_GRANULE_BYTES)
}

fn page(bytes: u64) -> Option<u64> {
    round_up(bytes, crate::memory::PAGE_BYTES)
}

fn scales_of(bits: &[u32]) -> Vec<f32> {
    bits.iter().copied().map(f32::from_bits).collect()
}

/// **Which program runs a Conv**: the pointwise program, a wave product, on a 1x1 group-one Conv
/// ([`wave_products`]; the wide wave or the narrow one by the Conv's own outputs,
/// [`wave_product_of`]); the tiled pointwise product on a group-one row convolution (one input
/// row, a kernel of one row, stride one) of at least [`TILED_POINTWISE_CHANNELS`] virtual channels
/// `C · kw` (the TF-P02-082 performance slice: the vocoder's dense `[2048, 512, 1, 3]`); the 3x3
/// depthwise one on its, the
/// depthwise one of any kernel and dilation on a group of one channel (version 6), the direct one
/// otherwise (packet §4).
fn conv_kernel(shape: &GraphConvShape, x: &[u64], w: &[u64]) -> GraphKernel {
    let virtual_channels = x
        .get(1)
        .zip(w.get(3))
        .map_or(0, |(c, kw)| c.saturating_mul(*kw));
    if wave_products() && shape.admits(GraphKernel::ConvPointwise, x, w) {
        // a pointwise Conv's output plane is its input's
        let outputs = [w.first(), x.get(2), x.get(3)]
            .into_iter()
            .try_fold(1_u64, |all, extent| all.checked_mul(*extent?));
        wave_product_of(outputs.unwrap_or(u64::MAX))
    } else if shape.admits(GraphKernel::ConvPointwiseTile, x, w)
        && virtual_channels >= TILED_POINTWISE_CHANNELS
    {
        GraphKernel::ConvPointwiseTile
    } else if shape.admits(GraphKernel::ConvDepthwise3, x, w) {
        GraphKernel::ConvDepthwise3
    } else if shape.admits(GraphKernel::ConvDepthwise, x, w) {
        GraphKernel::ConvDepthwise
    } else {
        GraphKernel::ConvDirect
    }
}

/// **The virtual channels `C · kw` from which a row convolution runs as the tiled product** (and the
/// rows from which a 3x3 Conv is lowered to its patch matrix): measured on the R9700 against the
/// direct program (TF-P02-082 evidence), the tiled product is 1.6x to 6x faster from 64 channels and
/// ties or loses below 32, where a chunk of sixteen channels leaves the workgroup's local memory mostly
/// idle. A 1x1 Conv of any channel count is the pointwise program's, the wave product.
const TILED_POINTWISE_CHANNELS: u64 = 64;

/// **Whether a MatMul runs as the tiled product** (TF-P02-082 performance slice,
/// `ConvArguments::matmul_tile`): its shape is one of the product's two whatever the symbols bind
/// (every batch axis of `B` a static one, or the two batches the same dimensions axis for axis), and it
/// is large enough at the max bounds for a tile of 32 by 32 to pay (`K` at least 16, `N` and the
/// workgroups at least [`TILED_MATMUL_COLUMNS`] and [`TILED_MATMUL_WORKGROUPS`]).
fn tiled_matmul(program: &GraphProgram, reads: &[u32]) -> bool {
    let [a, b] = reads else { return false };
    let (Some(ad), Some(bd)) = (program.dims.get(*a as usize), program.dims.get(*b as usize))
    else {
        return false;
    };
    let (ra, rb) = (ad.len(), bd.len());
    if ra < 2 || rb < 2 {
        return false;
    }
    let shared = bd[..rb - 2].iter().all(|d| *d == Dim::Static(1));
    let same = ra == rb && ad[..ra - 2] == bd[..rb - 2];
    let (Some(a_max), Some(b_max)) = (program.max_dims(*a), program.max_dims(*b)) else {
        return false;
    };
    // the product's workgroups: batches, tiles of 32 rows, tiles of 32 columns
    let (rows, batches): (u64, u64) = if shared {
        (a_max[..ra - 2].iter().product::<u64>() * a_max[ra - 2], 1)
    } else {
        (a_max[ra - 2], a_max[..ra - 2].iter().product())
    };
    let columns = b_max[rb - 1];
    let workgroups = batches * rows.div_ceil(32) * columns.div_ceil(32);
    (shared || same)
        && a_max[ra - 1] >= 16
        && columns >= TILED_MATMUL_COLUMNS
        && workgroups >= TILED_MATMUL_WORKGROUPS
}

/// **The columns and workgroups from which a MatMul runs as the tiled product**, measured on the R9700
/// (TF-P02-082 evidence, every Supertonic-3 MatMul alone and in its graph): the product wins from 64
/// columns and 32 workgroups (the estimator's `[2, 160, 512] · [512, 512]` 62 us against 128, the
/// attention's `[8, 2, 160, 64] · [8, 2, 64, 128]` 41 against 62) and ties or loses below, where a few
/// workgroups walk every chunk of `K` one after another (the duration predictor's `[1, 2, 129, 257] ·
/// [257, 32]`: nine workgroups).
const TILED_MATMUL_COLUMNS: u64 = 64;
const TILED_MATMUL_WORKGROUPS: u64 = 64;

/// **The element types a load's values may hold**: f32 everywhere; the bool byte only as the result of
/// an Equal or a Cast and as a Where condition or a Cast operand (the data movers move four-byte
/// elements).
const BOOL_BYTE: u32 = 100;

/// The ADR code of `int64` (profile version 7): the embedding lookup's indices, an input port of a
/// text graph.
const INT64: u32 = 98;

/// **The dispatch list a load runs** (TF-P02-082, profile version 7): the fused list (F1-F3), or — where it is no larger in
/// dispatches, geometry and staging, which is the host's charge — the list with the views elided ([`fuse_views`]: a Reshape,
/// Squeeze, Unsqueeze or Identity placed where its operand lives, no dispatch). A program with fusion sites (YuNet) keeps
/// the fused list wherever eliding its views would cost more; a Supertonic graph, whose fused list has few sites and hundreds
/// of views, runs without the views. The unfused list (control C32) is never replaced.
fn dispatch_list(
    program: &GraphProgram,
    fused_variant: bool,
) -> Result<FusedProgram, CardGraphError> {
    let fused = fuse(program, fused_variant).map_err(CardGraphError::Admission)?;
    if !fused_variant {
        return Ok(fused);
    }
    let views = fuse_views(program).map_err(CardGraphError::Admission)?;
    let figures = |list: &FusedProgram| -> Option<(usize, u64)> {
        list.steps
            .iter()
            .try_fold((0_usize, 0_u64), |(count, bytes), step| {
                Some((
                    count.checked_add(step_dispatches(program, step)?)?,
                    bytes.checked_add(step_geometry_bytes(program, step)?)?,
                ))
            })
    };
    match (figures(&fused), figures(&views)) {
        (Some((fused_count, fused_bytes)), Some((count, bytes)))
            if count < fused_count && bytes <= fused_bytes =>
        {
            Ok(views)
        }
        _ => Ok(fused),
    }
}

#[cfg(test)]
static SEPARATE_HARDSIGMOIDS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// **Every HardSigmoid its own Unary dispatch while the guard lives** (the A/B of the chained HardSigmoid's
/// bit-identity controls), in this test process; dropping the guard, on a panic too, chains them again.
/// Taken under [`crate::plugin::executor::plugin_lock`].
#[cfg(test)]
pub(crate) struct SeparateHardSigmoids(());

#[cfg(test)]
impl SeparateHardSigmoids {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        SEPARATE_HARDSIGMOIDS.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for SeparateHardSigmoids {
    fn drop(&mut self) {
        SEPARATE_HARDSIGMOIDS.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Whether a HardSigmoid rides in a chain dispatch (a test may keep it its own Unary dispatch).
fn hardsigmoid_chains() -> bool {
    #[cfg(test)]
    let answer = !SEPARATE_HARDSIGMOIDS.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let answer = true;
    answer
}

/// The chain kind of a dispatch the chain program can take over: an Add (without F2's gather), Mul,
/// Sub or Div of two operands, on the Add program; and (the second chain slice) a transcendental of
/// one operand, or a Relu, Sigmoid, Sqrt, square, Reciprocal or HardSigmoid (TF-P02-080, the squeeze-excitation
/// gates; its `alpha` and `beta` in the chain's block) of one on the Unary program.
fn chain_kind(step: &CardStep) -> Option<ChainKind> {
    match (step.kernel, &step.op) {
        (GraphKernel::Transcend, CardOp::Transcend(operation)) if step.reads.len() == 1 => {
            return Some(ChainKind::Transcend(*operation));
        }
        (GraphKernel::Unary, CardOp::Unary(UnaryOperation::HardSigmoid { .. }))
            if !hardsigmoid_chains() =>
        {
            return None;
        }
        (GraphKernel::Unary, CardOp::Unary(operation)) if step.reads.len() == 1 => {
            return ChainKind::unary(*operation);
        }
        _ => {}
    }
    if step.kernel != GraphKernel::Add || step.reads.len() != 2 {
        return None;
    }
    match step.op {
        CardOp::Add { gather: None } => Some(ChainKind::Add),
        CardOp::Mul => Some(ChainKind::Mul),
        CardOp::Sub => Some(ChainKind::Sub),
        CardOp::Div => Some(ChainKind::Div),
        _ => None,
    }
}

#[cfg(test)]
static UNFOLDED_PADS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Every Pad its own dispatch while the guard lives** (the A/B of [`pad_steps`]'s bit-identity
/// control), in this test process. Dropping the guard, on a panic too, folds them again. Taken under
/// [`crate::plugin::executor::plugin_lock`], which the plan pins also hold.
#[cfg(test)]
pub(crate) struct UnfoldedPads(());

#[cfg(test)]
impl UnfoldedPads {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        UNFOLDED_PADS.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for UnfoldedPads {
    fn drop(&mut self) {
        UNFOLDED_PADS.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Whether a Pad is read as its Conv's padding (a test may keep every Pad its own dispatch).
fn folded_pads() -> bool {
    #[cfg(test)]
    let answer = !UNFOLDED_PADS.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let answer = true;
    answer
}

/// **A Pad read as the padding of the Conv behind it** (the ADR-0045 amendment of 2026-11-30, a Pad
/// is its Conv's padding; TF-P02-082 for the Pads of one row, TF-P02-104 for the planes): the
/// planner's [`fold_pads`] decides which Pads go, by the one rule every backend's list is read by (a
/// Pad of the plane alone, by `+0.0` or by its border, whose result one later Conv alone reads), and
/// plans the arena over the list without them, so a Conv that reads its Pad's input never writes
/// those bytes. This function states the list and says what AMD's programs take:
///
/// - **a Pad of a plane by `+0.0`** (`[N, C, H, W]`; the strided Convs of a network exported with
///   padding on one side, HSEmotion's five): every Conv program. Each reads a padding position as
///   `+0.0` and takes its product like any other tap, on any side by any amount, so the Conv runs
///   with the Pad's amounts added to its own;
/// - **a Pad of one row by `+0.0`** (`[N, C, W]`, the Conv a kernel of one row at stride one): the
///   depthwise and the tiled programs, which read the three dimensions as one row;
/// - **a Pad of one row by its border** (every one Supertonic-3 runs before a depthwise Conv): the
///   depthwise program, whose edge flag reads a padding position as the nearest element inside.
///
/// Either way every output's terms and their order are the ones the padded input gave: the same
/// bits ([`UnfoldedPads`] holds a card test to it). The Conv then carries a barrier (its input's
/// producer precedes it).
fn pad_steps(
    program: &GraphProgram,
    fused: &mut FusedProgram,
    steps: Vec<CardStep>,
) -> Vec<CardStep> {
    if !folded_pads() {
        return steps;
    }
    let facts = CopyFacts::of(program, &steps);
    let stated: Vec<NodeStep> = steps
        .iter()
        .map(|step| NodeStep {
            step: placed_of(program, step),
            node: step.node,
            part: None,
        })
        .collect();
    let folded_conv = |fold: &PadFold| -> Option<CardStep> {
        let (pad, conv) = (steps.get(fold.pad)?, steps.get(fold.conv)?);
        let CardOp::Pad { .. } = &pad.op else {
            return None;
        };
        let CardOp::Conv {
            shape,
            relu,
            rows: false,
            edge: false,
            silu: None,
            tail,
        } = &conv.op
        else {
            return None;
        };
        let x_max = program.max_dims(fold.source)?;
        let (x4, rows) = match x_max.as_slice() {
            [n, c, h, w] => ([*n, *c, *h, *w], false),
            [n, c, w] => ([*n, *c, 1, *w], true),
            _ => return None,
        };
        let mut folded = *shape;
        folded.pads = fold.pads;
        let w = program.max_dims(*conv.reads.get(1)?)?;
        let kernel = conv_kernel(&folded, &x4, &w);
        let one_row = shape.kernel[0] == 1
            && shape.pads[0] == 0
            && shape.pads[2] == 0
            && shape.strides == [1, 1];
        let fits = match (rows, fold.edge) {
            // a plane: zeros alone, on every program
            (false, edge) => !edge,
            // one row at stride one: the tiled or the depthwise program
            (true, false) => {
                one_row
                    && matches!(
                        kernel,
                        GraphKernel::ConvDepthwise | GraphKernel::ConvPointwiseTile
                    )
            }
            // its border: the depthwise program's clamped reads
            (true, true) => one_row && kernel == GraphKernel::ConvDepthwise,
        };
        if !fits {
            return None;
        }
        let args = ConvArguments::new(kernel, 0, 0, 0, None, *relu, &x4, &w, folded).ok()?;
        if fold.edge {
            args.with_edge(kernel).ok()?;
        }
        let mut reads = conv.reads.clone();
        *reads.first_mut()? = fold.source;
        Some(CardStep {
            node: conv.node,
            kernel,
            op: CardOp::Conv {
                shape: folded,
                relu: *relu,
                rows,
                edge: fold.edge,
                silu: None,
                tail: tail.clone(),
            },
            reads,
            target: conv.target,
            barrier: true,
            geometry: conv.geometry,
        })
    };
    let Ok(PadFolding { folds, arena }) =
        fold_pads(program, &fused.arena, &facts.root, &stated, |fold| {
            folded_conv(fold).is_some()
        })
    else {
        return steps;
    };
    if folds.is_empty() {
        return steps;
    }
    let mut out: Vec<CardStep> = Vec::with_capacity(steps.len());
    for (index, step) in steps.iter().enumerate() {
        if folds.iter().any(|fold| fold.pad == index) {
            continue;
        }
        match folds.iter().find(|fold| fold.conv == index) {
            Some(fold) => match folded_conv(fold) {
                Some(conv) => out.push(conv),
                None => return steps,
            },
            None => out.push(step.clone()),
        }
    }
    fused.arena = arena;
    out
}

#[cfg(test)]
static DIRECT_CONVS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Every Conv on the direct program while the guard lives** (the A/B of the lowering's bit-identity
/// controls), in this test process. Dropping the guard, on a panic too, lowers them again. Taken under
/// [`crate::plugin::executor::plugin_lock`], which the plan pins also hold, so no plan in another test
/// thread sees the switch.
#[cfg(test)]
pub(crate) struct DirectConvs(());

#[cfg(test)]
impl DirectConvs {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        DIRECT_CONVS.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for DirectConvs {
    fn drop(&mut self) {
        DIRECT_CONVS.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Whether a Conv the direct program would run is lowered onto its patch matrix (a test may keep
/// the direct program).
fn conv_patches() -> bool {
    #[cfg(test)]
    let answer = !DIRECT_CONVS.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let answer = true;
    answer
}

/// **The largest patch matrix a lowered Conv may write**, 64 MiB: the patch region is device memory a
/// seat holds for its life, charged to the load. A Conv whose matrix is past it keeps the direct
/// program. (The 3x3 Convs of the served detectors, which this bound was measured on, run their tiled
/// direct walks since TF-P02-104 and have no patch matrix.)
const PATCH_REGION_MAX_BYTES: u64 = 64 << 20;

/// The pointwise shape the tiled product reads a patch matrix with.
const POINTWISE: GraphConvShape = GraphConvShape {
    group: 1,
    kernel: [1, 1],
    pads: [0; 4],
    strides: [1, 1],
    dilations: [1, 1],
};

/// **A Conv the direct program runs, lowered to its patch matrix and the product over it** (the YOLOX
/// lowering of TF-P02-080; since TF-P02-104 for the Convs no tiled direct walk takes, [`direct_tile_of`]:
/// a kernel that is not 3x3, a dilation, a stride past two): a group-one Conv of at least
/// [`TILED_POINTWISE_CHANNELS`] patch rows
/// `C · kh · kw` becomes two dispatches, [`CardOp::Patches`] writing `P[n, (c · kh + i) · kw + j, oh, ow]`
/// (the input at the tap's dilated, strided position, `+0` in the padding) into the seat's patch
/// region, then [`CardOp::PatchedConv`], the tiled product over `P` with the weights `[M, C, kh, kw]`
/// read as `[M, C · kh · kw]` (the same bytes).
///
/// **The same bits.** The direct program starts each output's accumulator at `+0` and takes
/// `acc = f32(acc + f32(w · x))` (a product, then a sum, never fused) over the input channels, kernel
/// rows and kernel columns ascending, a padding tap a product with `+0`, then the bias, then the
/// Relu select. The tiled product starts at `+0` and takes the same rounded product and sum over its
/// patch rows `k` ascending, every `k` in one accumulator (no split of `K`), then the bias, then the
/// same select; row `k = (c · kh + i) · kw + j` is the direct program's tap `(c, i, j)` with its value
/// (`+0` in the padding) and its weight. So every term is the direct program's, in its order, for
/// every group-one shape: no shape keeps the direct program for a reason of order. Only a NaN's
/// payload may differ (the bias is added as `bias + acc` there and `acc + bias` here), which the
/// registry's NaN-aware rule takes as equal.
///
/// Taken where the two dispatches build at the max bounds, the patch matrix is at most
/// [`PATCH_REGION_MAX_BYTES`], and while the load's kernel-argument page
/// has `room` for one more dispatch each (the host charges the staging of the shared dispatch count,
/// [`program_host_staging_bytes`]); both carry the barrier bit (the patch region is read by the
/// product and rewritten by the next lowered Conv). Answers the steps and the patch region's bytes.
fn patch_steps(
    program: &GraphProgram,
    steps: Vec<CardStep>,
    mut room: usize,
) -> (Vec<CardStep>, u64) {
    let lowered = |step: &CardStep| -> Option<(CardStep, CardStep, u64)> {
        let CardOp::Conv {
            shape,
            relu,
            rows: false,
            edge: false,
            silu,
            tail,
        } = &step.op
        else {
            return None;
        };
        let CardTarget::Value(result) = step.target else {
            return None;
        };
        // a Conv that runs a tail keeps its own program: the product over a patch matrix is the
        // lowered Conv's operation, which carries none
        if step.kernel != GraphKernel::ConvDirect || shape.group != 1 || !tail.is_empty() {
            return None;
        }
        let x = program.max_dims(*step.reads.first()?)?;
        let w = program.max_dims(*step.reads.get(1)?)?;
        let patches = ConvArguments::new(
            GraphKernel::ConvPatches,
            0,
            0,
            0,
            None,
            false,
            &x,
            &w,
            *shape,
        )
        .ok()?;
        let dims = patches.out_dims();
        if dims[1] < TILED_POINTWISE_CHANNELS {
            return None;
        }
        let bias = step.reads.get(2).map(|_| 0);
        let kernel = patched_product(w.first()?.saturating_mul(dims[2]).saturating_mul(dims[3]));
        let product = ConvArguments::new(
            kernel,
            0,
            0,
            0,
            bias,
            *relu,
            &dims,
            &[*w.first()?, dims[1], 1, 1],
            POINTWISE,
        )
        .ok()?;
        let [n, m, ho, wo] = product.out_dims();
        if [n, m, ho, wo] != [dims[0], w[0], dims[2], dims[3]] {
            return None;
        }
        let bytes = count(&dims)
            .checked_mul(4)
            .filter(|bytes| *bytes <= PATCH_REGION_MAX_BYTES)?;
        let first = CardStep {
            node: step.node,
            kernel: GraphKernel::ConvPatches,
            op: CardOp::Patches { shape: *shape },
            reads: step.reads[..2].to_vec(),
            target: CardTarget::Patches { value: result },
            barrier: true,
            geometry: step.geometry,
        };
        let second = CardStep {
            node: step.node,
            kernel,
            op: CardOp::PatchedConv {
                shape: *shape,
                relu: *relu,
                silu: *silu,
            },
            reads: step.reads.clone(),
            target: step.target,
            barrier: true,
            geometry: step.geometry,
        };
        Some((first, second, bytes))
    };
    let mut region = 0_u64;
    let mut out = Vec::with_capacity(steps.len());
    for step in steps {
        if room > 0
            && conv_patches()
            && let Some((first, second, bytes)) = lowered(&step)
        {
            out.push(first);
            out.push(second);
            region = region.max(bytes);
            room -= 1;
        } else {
            out.push(step);
        }
    }
    (out, region)
}

#[cfg(test)]
static TILED_PRODUCTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Every pointwise Conv and every product over a patch matrix kept off the wave product while the
/// guard lives** (the tiled product from [`TILED_POINTWISE_CHANNELS`] channels and over a patch matrix,
/// the direct program below; the A/B of the wave product's bit-identity controls), in this test process; dropping the guard, on a panic too, gives them
/// back. Taken under [`crate::plugin::executor::plugin_lock`].
#[cfg(test)]
pub(crate) struct TiledProducts(());

#[cfg(test)]
impl TiledProducts {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        TILED_PRODUCTS.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for TiledProducts {
    fn drop(&mut self) {
        TILED_PRODUCTS.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Whether a pointwise Conv and a product over a patch matrix run as the wave product (a test may
/// keep the programs before it).
fn wave_products() -> bool {
    #[cfg(test)]
    let answer = !TILED_PRODUCTS.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let answer = true;
    answer
}

/// The program of a product over a patch matrix that answers `outputs` elements an image.
fn patched_product(outputs: u64) -> GraphKernel {
    if wave_products() {
        wave_product_of(outputs)
    } else {
        GraphKernel::ConvPointwiseTile
    }
}

/// Outputs of one image (`M · Ho · Wo`) from which a Conv's wave product keeps eight output channels a
/// wave; below it the narrow wave of four runs. A wave's length is the Conv's input channels whatever
/// its width, and a wave of four walks a chunk in half the instructions: where the wide waves are few
/// (under four hundred of 512 outputs: a squeeze-and-excitation block's Convs on a plane of one pixel,
/// a network's last stages, a head's few channels) twice the waves, each sooner through its channels,
/// answer sooner, while past it the wide wave's fewer reads of the input win. Measured on the R9700
/// (the evidence note of 2026-12-01); both waves answer the same bits
/// (`emitter::graph_device_tests::the_pointwise_wave_answers_the_direct_and_the_tiled_bits`).
pub(crate) const POINTWISE_WAVE_WIDE_OUTPUTS: u64 = 204_800;

#[cfg(test)]
static WIDE_WAVES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Every wave product kept on the wide wave while the guard lives** (the A/B of the narrow wave's
/// bit-identity controls), in this test process; dropping the guard, on a panic too, gives the narrow
/// wave back. Taken under [`crate::plugin::executor::plugin_lock`].
#[cfg(test)]
pub(crate) struct WideWaves(());

#[cfg(test)]
impl WideWaves {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        WIDE_WAVES.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for WideWaves {
    fn drop(&mut self) {
        WIDE_WAVES.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// The wave product of a Conv that answers `outputs` elements an image: by the Conv's own shape
/// alone, against [`POINTWISE_WAVE_WIDE_OUTPUTS`] (never by a batch or a seat count).
pub(crate) fn wave_product_of(outputs: u64) -> GraphKernel {
    #[cfg(test)]
    let narrow = !WIDE_WAVES.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let narrow = true;
    if narrow && outputs < POINTWISE_WAVE_WIDE_OUTPUTS {
        GraphKernel::ConvPointwiseNarrow
    } else {
        GraphKernel::ConvPointwise
    }
}

#[cfg(test)]
static DIRECT_WALKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Every Conv the tiled direct walk would take left on the direct program while the guard lives**
/// (the A/B of its bit-identity controls), in this test process; dropping the guard, on a panic too,
/// gives them back. Taken under [`crate::plugin::executor::plugin_lock`].
#[cfg(test)]
pub(crate) struct DirectWalks(());

#[cfg(test)]
impl DirectWalks {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        DIRECT_WALKS.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for DirectWalks {
    fn drop(&mut self) {
        DIRECT_WALKS.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Whether a Conv left on the direct program takes the tiled direct walk (a test may keep the
/// direct program).
fn direct_tiles() -> bool {
    #[cfg(test)]
    let answer = !DIRECT_WALKS.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let answer = true;
    answer
}

/// Output pixels of a Conv's plane from which its tiled direct walk keeps eight output channels a
/// wave, by stride (one, two); below it the narrow walk of four runs. A wave's length is its output
/// channels by the Conv's input channels, and a plane of few waves does not fill the card: twice the
/// waves, each half as long, answer sooner there, while on a large plane the wide wave's fewer reads of
/// the window win. Measured on the R9700 (the evidence note of 2026-11-30); both walks answer the same
/// bits (`emitter::graph_device_tests::the_direct_tile_answers_the_direct_conv_bits`).
pub(crate) const DIRECT_TILE_WIDE_PIXELS: [u64; 2] = [40_000, 2_704];

/// The tiled direct walk a group-one 3x3 Conv of dilation one takes: by its stride, and by its
/// output plane against [`DIRECT_TILE_WIDE_PIXELS`]. `None` for any other Conv.
pub(crate) fn direct_tile_of(shape: &GraphConvShape, x: &[u64], w: &[u64]) -> Option<GraphKernel> {
    let (wide, narrow, from) = match shape.strides {
        [1, 1] => (
            GraphKernel::ConvDirectTile,
            GraphKernel::ConvDirectTileNarrow,
            DIRECT_TILE_WIDE_PIXELS[0],
        ),
        [2, 2] => (
            GraphKernel::ConvDirectTileStrided,
            GraphKernel::ConvDirectTileStridedNarrow,
            DIRECT_TILE_WIDE_PIXELS[1],
        ),
        _ => return None,
    };
    if !shape.admits(wide, x, w) {
        return None;
    }
    let [_, _, ho, wo] = ConvArguments::new(wide, 0, 0, 0, None, false, x, w, *shape)
        .ok()?
        .out_dims();
    Some(if ho * wo >= from { wide } else { narrow })
}

/// **A group-one 3x3 Conv on its tiled direct walk** (TF-P02-080 for the PP-OCR detector's two
/// `96 → 24` Convs at `240²`; TF-P02-104 for every such Conv of stride one or two, ahead of the patch
/// lowering, whose patch matrix and barrier it spares): the step runs the walk [`direct_tile_of`]
/// names in place of [`GraphKernel::ConvDirect`]. Same step, same reads, same target, same barrier:
/// only the program.
///
/// **The same bits.** A tiled walk takes every output's terms as the direct program does: from
/// `+0`, over the input channels, kernel rows and kernel columns ascending, `acc + f32(w · x)` with
/// the weight the scalar first operand of the product and a padding tap a product with `+0`, then
/// `bias + acc`, then the same Relu select or SiLU epilogue; it only keeps eight or four channels by
/// four pixels a lane where the direct program keeps sixteen channels by one pixel.
fn direct_tile_steps(program: &GraphProgram, mut steps: Vec<CardStep>) -> Vec<CardStep> {
    if !direct_tiles() {
        return steps;
    }
    for step in &mut steps {
        let CardOp::Conv {
            shape,
            rows: false,
            edge: false,
            ..
        } = &step.op
        else {
            continue;
        };
        if step.kernel != GraphKernel::ConvDirect {
            continue;
        }
        let (Some(x), Some(w)) = (
            step.reads.first().and_then(|x| program.max_dims(*x)),
            step.reads.get(1).and_then(|w| program.max_dims(*w)),
        ) else {
            continue;
        };
        if let Some(walk) = direct_tile_of(shape, &x, &w) {
            step.kernel = walk;
        }
    }
    steps
}

#[cfg(test)]
static CHAINED_HARDSWISH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Every HardSigmoid and its Mul left as their own dispatches while the guard lives** (the A/B of the
/// HardSwish fold's bit-identity controls), in this test process; dropping the guard, on a panic too,
/// folds them again. Taken under [`crate::plugin::executor::plugin_lock`].
#[cfg(test)]
pub(crate) struct ChainedHardSwish(());

#[cfg(test)]
impl ChainedHardSwish {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        CHAINED_HARDSWISH.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for ChainedHardSwish {
    fn drop(&mut self) {
        CHAINED_HARDSWISH.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Whether a HardSigmoid and its Mul fold into one chain (a test may keep them apart).
fn hardswish_chains() -> bool {
    #[cfg(test)]
    let answer = !CHAINED_HARDSWISH.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let answer = true;
    answer
}

/// A chain's operands and operations, in order.
type ChainParts = (Vec<u32>, Vec<(ChainKind, bool)>);

/// **A group of elementwise dispatches as the chain program takes it**: the first member's two
/// operands (a unary operation's operand twice, the slot the program reads anyway), then one operand
/// an operation. Each later member reads the member before it (the stream) once, a binary one beside
/// a value in memory, at the position the flag keeps. A HardSigmoid of the stream followed by the Mul
/// of the stream before it and that HardSigmoid, in either order, is [`ChainKind::HardSwish`] (the
/// Unary program's HardSigmoid sequence on the stream, then the Mul's instruction in its order), the
/// one place the program holds an earlier value (never right behind a lone unary operation, which
/// no card test has run). `None` for anything else.
fn chain_of(steps: &[CardStep], members: &[GroupMember]) -> Option<ChainParts> {
    let step_of = |member: &GroupMember| steps.get(member.step);
    let first = step_of(members.first()?)?;
    let head = chain_kind(first)?;
    let mut reads = first.reads.clone();
    if head.is_unary() {
        reads.push(*reads.first()?);
    }
    if holds_an_unfolded_hardswish(steps, members) {
        return None;
    }
    let mut ops = vec![(head, false)];
    for (kind, right, operand) in stream_ops(steps, members, !head.is_unary())? {
        reads.push(match operand {
            Some(other) => other,
            None => *reads.first()?,
        });
        ops.push((kind, right));
    }
    Some((reads, ops))
}

/// **The operations a group's members run on the stream after its first member**, each
/// `(kind, stream_right, its own operand)`: a member reads the member before it (the stream) once,
/// a binary one beside a value in memory at the position the flag keeps, a unary one alone. A
/// HardSigmoid of the stream followed by the Mul of the stream before it and that HardSigmoid, in
/// either order, is one [`ChainKind::HardSwish`] (right behind the first member only where
/// `fold_at_first`). `None` for anything else.
fn stream_ops(
    steps: &[CardStep],
    members: &[GroupMember],
    fold_at_first: bool,
) -> Option<Vec<(ChainKind, bool, Option<u32>)>> {
    let step_of = |member: &GroupMember| steps.get(member.step);
    let mut ops = Vec::new();
    let mut at = 1;
    while let Some(member) = members.get(at) {
        let step = step_of(member)?;
        let stream = GroupSource::Member(at - 1);
        if let CardOp::Unary(UnaryOperation::HardSigmoid { alpha, beta }) = step.op
            && hardswish_chains()
            && (at > 1 || fold_at_first)
            && member.operands == [stream]
            && let Some(mul) = members.get(at + 1)
            && matches!(step_of(mul)?.op, CardOp::Mul)
        {
            let own = GroupSource::Member(at);
            let hardsigmoid_first = match mul.operands.as_slice() {
                [a, b] if *a == stream && *b == own => false,
                [a, b] if *a == own && *b == stream => true,
                _ => return None,
            };
            ops.push((
                ChainKind::HardSwish {
                    alpha,
                    beta,
                    hardsigmoid_first,
                },
                false,
                None,
            ));
            at += 2;
            continue;
        }
        let kind = chain_kind(step)?;
        if kind.is_unary() {
            if member.operands != [stream] {
                return None;
            }
            ops.push((kind, false, None));
        } else {
            match member.operands.as_slice() {
                [a, GroupSource::Value(other)] if *a == stream => {
                    ops.push((kind, false, Some(*other)));
                }
                [GroupSource::Value(other), b] if *b == stream => {
                    ops.push((kind, true, Some(*other)));
                }
                _ => return None,
            }
        }
        at += 1;
    }
    Some(ops)
}

/// With the HardSwish fold held off (a test's control), whether a group holds a HardSigmoid whose
/// input the next member reads again: it stays its own dispatch then.
fn holds_an_unfolded_hardswish(steps: &[CardStep], members: &[GroupMember]) -> bool {
    !hardswish_chains()
        && members.windows(2).any(|pair| {
            steps.get(pair[0].step).is_some_and(|step| {
                matches!(step.op, CardOp::Unary(UnaryOperation::HardSigmoid { .. }))
            }) && pair[0]
                .operands
                .first()
                .is_some_and(|input| pair[1].operands.contains(input))
        })
}

/// A Conv's reads past its input and weights: its bias, and the own operands of its tail's binary
/// operations (the step's last reads). `None` where the reads before the tail's are neither two
/// nor three.
fn conv_reads(step: &CardStep) -> Option<(Option<u32>, &[u32])> {
    let own = match &step.op {
        CardOp::Conv { tail, .. } => tail.iter().filter(|(kind, _)| !kind.is_unary()).count(),
        _ => 0,
    };
    let (conv, tail) = step
        .reads
        .split_at_checked(step.reads.len().checked_sub(own)?)?;
    match conv {
        [_, _] => Some((None, tail)),
        [_, _, bias] => Some((Some(*bias), tail)),
        _ => None,
    }
}

/// A tail's own operands and operations, in order, and the bytes of its list of addresses.
type TailParts = (Vec<u32>, Vec<(ChainKind, bool)>, u64);

/// **A Conv and the elementwise dispatches after it as the Conv's tail** (TF-P02-104; the PP-OCR
/// detector's Convs, each followed by a bias, a scale, a HardSwish and a scale again as a chain
/// dispatch): the first member a Conv whose program runs a tail ([`takes_tail`]), every later one
/// an operation on the stream ([`stream_ops`]) the tail has, its own operand one value a channel
/// or one for all, so the Conv's block takes it ([`ConvArguments::with_tail`] decides), **and a
/// weight** (`is_weight`): the operands' addresses lie in the load's geometry buffer, which every
/// seat reads, so an operand a seat computes (a value of its arena, an input) stays a chain's,
/// whose block holds its addresses a seat. The one exception is the tensor a pointwise Conv's sum
/// adds ([`conv_tail_sums_a_tensor`]: an Add's operand of the result's own dimensions, a residual
/// connection), whose address lies in the Conv's block, a seat's own. `None` for anything else.
fn tail_of(
    program: &GraphProgram,
    steps: &[CardStep],
    members: &[GroupMember],
    is_weight: &dyn Fn(u32) -> bool,
) -> Option<TailParts> {
    let conv = steps.get(members.first()?.step)?;
    if members.len() < 2
        || !takes_tail(program, conv)
        || holds_an_unfolded_hardswish(steps, members)
    {
        return None;
    }
    let CardOp::Conv { shape, relu, .. } = &conv.op else {
        return None;
    };
    let x = program.max_dims(*conv.reads.first()?)?;
    let w = program.max_dims(*conv.reads.get(1)?)?;
    let args = ConvArguments::new(conv.kernel, 0, 0, 0, None, *relu, &x, &w, *shape).ok()?;
    let ops = stream_ops(steps, members, true)?;
    let out_dims = args.out_dims();
    let in_the_block = |kind: ChainKind, operand: u32| {
        program
            .max_dims(operand)
            .is_some_and(|dims| conv_tail_sums_a_tensor(conv.kernel, kind, &dims, &out_dims))
    };
    if !ops.iter().all(|(kind, _, operand)| {
        operand.is_none_or(|operand| is_weight(operand) || in_the_block(*kind, operand))
    }) {
        return None;
    }
    let dims = ops
        .iter()
        .map(|(_, _, operand)| match operand {
            Some(value) => program.max_dims(*value).map(Some),
            None => Some(None),
        })
        .collect::<Option<Vec<_>>>()?;
    let operands: Vec<Option<(u64, &[u64])>> = dims
        .iter()
        .map(|dims| dims.as_ref().map(|dims| (0, dims.as_slice())))
        .collect();
    let kinds: Vec<(ChainKind, bool)> =
        ops.iter().map(|(kind, right, _)| (*kind, *right)).collect();
    let list = args
        .with_tail(conv.kernel, 0, &kinds, &operands)
        .ok()?
        .tail_list()
        .len() as u64;
    Some((
        ops.iter().filter_map(|(_, _, operand)| *operand).collect(),
        kinds,
        list,
    ))
}

#[cfg(test)]
static CHAINED_TAILS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Every Conv's tail left in its chain dispatch while the guard lives** (the A/B of the tail's
/// bit-identity controls), in this test process; dropping the guard, on a panic too, fuses them
/// again. Taken under [`crate::plugin::executor::plugin_lock`], as [`DirectConvs`] is.
#[cfg(test)]
pub(crate) struct ChainedTails(());

#[cfg(test)]
impl ChainedTails {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        CHAINED_TAILS.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for ChainedTails {
    fn drop(&mut self) {
        CHAINED_TAILS.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Whether a Conv dispatch runs a tail: a Conv with no SiLU and no tail yet, on a program that has
/// it. The direct program takes one only where a tiled direct walk will run the Conv
/// ([`direct_tile_of`]): any other Conv on it is lowered to its patch matrix and the product,
/// which is worth more than the chain's dispatch.
fn takes_tail(program: &GraphProgram, step: &CardStep) -> bool {
    #[cfg(test)]
    if CHAINED_TAILS.load(std::sync::atomic::Ordering::SeqCst) {
        return false;
    }
    let CardOp::Conv {
        shape,
        rows: false,
        silu: None,
        tail,
        ..
    } = &step.op
    else {
        return false;
    };
    if !tail.is_empty() || !matches!(step.target, CardTarget::Value(_)) {
        return false;
    }
    match step.kernel {
        GraphKernel::ConvPointwise
        | GraphKernel::ConvPointwiseNarrow
        | GraphKernel::ConvDepthwise3
        | GraphKernel::ConvDepthwise => true,
        GraphKernel::ConvDirect => {
            let dims = |position: usize| {
                step.reads
                    .get(position)
                    .and_then(|value| program.max_dims(*value))
            };
            matches!(
                (dims(0), dims(1)),
                (Some(x), Some(w)) if direct_tile_of(shape, &x, &w).is_some()
            )
        }
        _ => false,
    }
}

/// **A Conv with its SiLU as the Conv programs take it**: the Conv (no Relu, on a program with the
/// epilogue), the Sigmoid of its result and the Mul of the result with that Sigmoid, in either
/// order. Answers the epilogue's order (`sigmoid_first`).
fn silu_of(steps: &[CardStep], members: &[GroupMember]) -> Option<bool> {
    let [conv, sigmoid, mul] = members else {
        return None;
    };
    let (conv_step, sigmoid_step, mul_step) = (
        steps.get(conv.step)?,
        steps.get(sigmoid.step)?,
        steps.get(mul.step)?,
    );
    if !takes_silu(conv_step)
        || !matches!(sigmoid_step.op, CardOp::Unary(UnaryOperation::Sigmoid))
        || chain_kind(sigmoid_step).is_none()
        || !matches!(mul_step.op, CardOp::Mul)
        || chain_kind(mul_step).is_none()
        || sigmoid.operands != [GroupSource::Member(0)]
    {
        return None;
    }
    match mul.operands.as_slice() {
        [GroupSource::Member(0), GroupSource::Member(1)] => Some(false),
        [GroupSource::Member(1), GroupSource::Member(0)] => Some(true),
        _ => None,
    }
}

/// Whether a Conv dispatch runs the SiLU epilogue: no Relu of its own, a program that has it.
fn takes_silu(step: &CardStep) -> bool {
    silu_epilogues()
        && matches!(
            step.op,
            CardOp::Conv {
                relu: false,
                silu: None,
                ..
            }
        )
        && matches!(step.target, CardTarget::Value(_))
        && matches!(
            step.kernel,
            GraphKernel::ConvPointwise
                | GraphKernel::ConvDepthwise3
                | GraphKernel::ConvDirect
                | GraphKernel::ConvDepthwise
                | GraphKernel::ConvPointwiseTile
                | GraphKernel::ConvDirectTile
                | GraphKernel::ConvDirectTileNarrow
                | GraphKernel::ConvDirectTileStrided
                | GraphKernel::ConvDirectTileStridedNarrow
                | GraphKernel::ConvPointwiseNarrow
        )
}

/// A dispatch as the planner's [`place_copies`] and [`group_steps`] read it: the values whose bytes
/// it reads, the value it writes in the plan, and whether it is a copy of one run of bytes.
fn placed_of(program: &GraphProgram, step: &CardStep) -> PlacedStep {
    PlacedStep {
        reads: step
            .reads
            .iter()
            .enumerate()
            .filter(|(position, _)| reads_bytes_at(step, *position))
            .map(|(_, value)| *value)
            .collect(),
        write: match step.target {
            CardTarget::Value(value) => Some(value),
            CardTarget::Port { .. } | CardTarget::Patches { .. } => None,
        },
        copy: slice_window(program, step)
            .map(|(source, at)| PlacedCopy::Window { source, at })
            .or_else(|| {
                concat_part_run(program, step).map(|(operand, at)| PlacedCopy::Part { operand, at })
            })
            .unwrap_or(PlacedCopy::None),
        stored_width: None,
    }
}

/// **The dispatches that run as one** (the ADR-0045 amendment of 2026-11-30, grouped steps): the
/// planner's [`group_steps`] decides which elementwise dispatches run as one chain and which follow
/// a Conv as its epilogue, by the one rule every backend's list is read by (a result is no longer
/// stored where members alone read it; members need not be neighbours), and plans the arena over
/// the grouped list. This function states the list and says what AMD's programs take:
///
/// - **the chain program** ([`chain_of`]; TF-P02-082, the HardSwish of TF-P02-080): at most seven
///   operations over eight operands, every result below the chain's element limit, its records in
///   the members' geometry slots (the run's where they are adjacent, else one member's);
/// - **the Conv programs' SiLU epilogue** ([`silu_of`]; TF-P02-080, YOLOX: `x · σ(x)` after 74 of
///   its Convs).
///
/// **The same bits.** A chain runs on each element each operation's own instruction on the same
/// operands in the same order (the HardSigmoid and the Sigmoid are the Unary program's sequences,
/// `graph_common` in the generator); the epilogue runs the very same instructions on the Conv's
/// value after its bias, the operands of the product placed in the Mul's order by two exact
/// selects. A store and a load move bits, so every output, NaN payloads included, is the separate
/// dispatches'. The card tests hold each against its dispatches ([`ChainedSilu`],
/// [`ChainedHardSwish`], the separate HardSigmoids).
///
/// A group's dispatch stands at its last member's place and carries any member's barrier; a Conv
/// that took its SiLU keeps its own geometry slot, and the lowering after this pass keeps its
/// epilogue ([`patch_steps`]).
fn group_card_steps(
    program: &GraphProgram,
    fused: &mut FusedProgram,
    steps: Vec<CardStep>,
) -> Vec<CardStep> {
    let facts = CopyFacts::of(program, &steps);
    let small = |value: u32| {
        program.max_dims(value).is_some_and(|dims| {
            dims.len() <= 8 && dims.iter().product::<u64>() < GRAPH_CHAIN_ELEMENT_LIMIT
        })
    };
    let stated: Vec<GroupStep> = steps
        .iter()
        .map(|step| {
            let hardsigmoid = hardswish_chains()
                && matches!(step.op, CardOp::Unary(UnaryOperation::HardSigmoid { .. }))
                && step.kernel == GraphKernel::Unary
                && step.reads.len() == 1;
            let role = if takes_silu(step) || takes_tail(program, step) {
                GroupRole::Head
            } else if (chain_kind(step).is_some() || hardsigmoid) && small(step.target.value()) {
                GroupRole::Elementwise
            } else {
                GroupRole::Other
            };
            GroupStep {
                step: placed_of(program, step),
                result: (!matches!(step.target, CardTarget::Patches { .. }))
                    .then(|| step.target.value()),
                role,
            }
        })
        .collect();
    // the geometry slots a chain's records go into: the members' run where their slots are
    // adjacent, else the largest one of them
    let slots_of = |members: &[GroupMember]| -> Option<(u64, u64)> {
        let slots: Vec<(u64, u64)> = members
            .iter()
            .map(|member| steps.get(member.step).map(|step| step.geometry))
            .collect::<Option<_>>()?;
        if slots
            .windows(2)
            .all(|pair| pair[0].0 + pair[0].1 == pair[1].0)
        {
            let (first, last) = (slots.first()?, slots.last()?);
            return Some((first.0, last.0 + last.1 - first.0));
        }
        slots.into_iter().max_by_key(|(at, bytes)| (*bytes, *at))
    };
    let chain_builds = |members: &[GroupMember]| -> Option<(ChainParts, (u64, u64))> {
        let (reads, ops) = chain_of(&steps, members)?;
        let result = steps.get(members.last()?.step)?.target.value();
        let out_dims = program.max_dims(result)?;
        let dims = reads
            .iter()
            .map(|read| program.max_dims(*read))
            .collect::<Option<Vec<_>>>()?;
        let operands: Vec<(u64, &[u64])> = dims.iter().map(|d| (0, d.as_slice())).collect();
        let slots = slots_of(members)?;
        (slots.1 >= u64::from(GRAPH_CHAIN_RANK) * u64::from(GRAPH_CHAIN_RECORD_BYTES)
            && ChainArguments::new(0, 0, &out_dims, &operands, &ops).is_ok())
        .then_some(((reads, ops), slots))
    };
    // a tail's operands are weights (one address for every seat); their addresses go into the
    // slots of the members after the Conv
    let weights: Vec<bool> = fused
        .arena
        .locations
        .iter()
        .map(|location| matches!(location, ValueLocation::Weight(_)))
        .collect();
    let is_weight = |value: u32| weights.get(value as usize).copied().unwrap_or(false);
    let tail_builds = |members: &[GroupMember]| -> Option<(TailParts, (u64, u64))> {
        let (own, ops, list) = tail_of(program, &steps, members, &is_weight)?;
        let slot = if list == 0 {
            steps.get(members.first()?.step)?.geometry
        } else {
            slots_of(members.get(1..)?).filter(|slot| slot.1 >= list)?
        };
        Some(((own, ops, list), slot))
    };
    let Ok(StepGrouping { groups, arena }) = group_steps(
        program,
        &fused.arena,
        &facts.root,
        &stated,
        GRAPH_CHAIN_OPERANDS as usize,
        |members| {
            // the planner offers members whose results drop the stream's axes of one; this backend's chains read every operand
            // against the last member's dimensions, so it takes a group whose members' results have the same dimensions
            let dims_of = |member: &GroupMember| {
                steps
                    .get(member.step)
                    .and_then(|step| program.dims.get(step.target.value() as usize))
            };
            let first = members.first().and_then(dims_of);
            members.iter().all(|member| dims_of(member) == first)
                && (silu_of(&steps, members).is_some()
                    || tail_builds(members).is_some()
                    || chain_builds(members).is_some())
        },
    ) else {
        return steps;
    };
    if groups.is_empty() {
        return steps;
    }
    // each group's dispatch, at its last member's place
    let mut dispatch: BTreeMap<usize, Option<CardStep>> = BTreeMap::new();
    for members in &groups {
        let Some(last) = members.last().and_then(|member| steps.get(member.step)) else {
            return steps;
        };
        let Some(first) = members.first().and_then(|member| steps.get(member.step)) else {
            return steps;
        };
        let barrier = members
            .iter()
            .filter_map(|member| steps.get(member.step))
            .any(|step| step.barrier);
        let step = if let Some(sigmoid_first) = silu_of(&steps, members) {
            let mut op = first.op.clone();
            if let CardOp::Conv { silu, .. } = &mut op {
                *silu = Some(sigmoid_first);
            }
            CardStep {
                node: first.node,
                kernel: first.kernel,
                op,
                reads: first.reads.clone(),
                target: last.target,
                barrier,
                geometry: first.geometry,
            }
        } else if let Some(((own, ops, _), geometry)) = tail_builds(members) {
            let mut op = first.op.clone();
            if let CardOp::Conv { tail, .. } = &mut op {
                *tail = ops;
            }
            let mut reads = first.reads.clone();
            reads.extend(own);
            CardStep {
                node: first.node,
                kernel: first.kernel,
                op,
                reads,
                target: last.target,
                barrier,
                geometry,
            }
        } else if let Some(((reads, ops), geometry)) = chain_builds(members) {
            CardStep {
                node: first.node,
                kernel: GraphKernel::Chain,
                op: CardOp::Chain { ops },
                reads,
                target: last.target,
                barrier,
                geometry,
            }
        } else {
            return steps;
        };
        for member in members {
            dispatch.insert(member.step, None);
        }
        if let Some(member) = members.last() {
            dispatch.insert(member.step, Some(step));
        }
    }
    fused.arena = arena;
    steps
        .into_iter()
        .enumerate()
        .filter_map(|(index, step)| match dispatch.remove(&index) {
            None => Some(step),
            Some(grouped) => grouped,
        })
        .collect()
}

#[cfg(test)]
static CHAINED_SILU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Every SiLU left in its chain while the guard lives** (the A/B of the SiLU epilogue's bit-identity
/// controls), in this test process; dropping the guard, on a panic too, fuses them again. Taken under
/// [`crate::plugin::executor::plugin_lock`], as [`DirectConvs`] is.
#[cfg(test)]
pub(crate) struct ChainedSilu(());

#[cfg(test)]
impl ChainedSilu {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        CHAINED_SILU.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for ChainedSilu {
    fn drop(&mut self) {
        CHAINED_SILU.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Whether a Conv's SiLU is its epilogue (a test may keep it in its chain dispatch).
fn silu_epilogues() -> bool {
    #[cfg(test)]
    let answer = !CHAINED_SILU.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let answer = true;
    answer
}

#[cfg(test)]
static SEPARATE_COPIES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Every Slice and Concat part its own copy while the guard lives** (the A/B of the merged copies'
/// controls), in this test process; dropping the guard, on a panic too, merges them again. Taken under
/// [`crate::plugin::executor::plugin_lock`], as [`DirectConvs`] is.
#[cfg(test)]
pub(crate) struct SeparateCopies(());

#[cfg(test)]
impl SeparateCopies {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        SEPARATE_COPIES.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for SeparateCopies {
    fn drop(&mut self) {
        SEPARATE_COPIES.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Whether the Slice and Concat parts merge into one copy dispatch (a test may keep them apart).
fn merged_copies() -> bool {
    #[cfg(test)]
    let answer = !SEPARATE_COPIES.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let answer = true;
    answer
}

/// What the copy merges read of the dispatch list: each elided view's root, how many dispatches read
/// and write each root's bytes, the output ports' roots, and each arena value's byte span at the max
/// bounds.
struct CopyFacts {
    root: BTreeMap<u32, u32>,
    readers: BTreeMap<u32, usize>,
    writers: BTreeMap<u32, usize>,
    ports: std::collections::BTreeSet<u32>,
}

impl CopyFacts {
    fn of(program: &GraphProgram, steps: &[CardStep]) -> Self {
        let written: std::collections::BTreeSet<u32> =
            steps.iter().map(|step| step.target.value()).collect();
        let mut root: BTreeMap<u32, u32> = BTreeMap::new();
        for node in &program.nodes {
            let view = matches!(
                node.op,
                GraphOp::Reshape
                    | GraphOp::Squeeze { .. }
                    | GraphOp::Unsqueeze { .. }
                    | GraphOp::Identity
            );
            if view
                && !written.contains(&node.result)
                && let [source] = node.operands.as_slice()
            {
                let bytes = *root.get(source).unwrap_or(source);
                root.insert(node.result, bytes);
            }
        }
        let root_of = |value: u32| *root.get(&value).unwrap_or(&value);
        let mut readers: BTreeMap<u32, usize> = BTreeMap::new();
        let mut writers: BTreeMap<u32, usize> = BTreeMap::new();
        for step in steps {
            let read: std::collections::BTreeSet<u32> =
                step.reads.iter().map(|value| root_of(*value)).collect();
            for value in read {
                *readers.entry(value).or_default() += 1;
            }
            if !matches!(step.target, CardTarget::Patches { .. }) {
                *writers.entry(root_of(step.target.value())).or_default() += 1;
            }
        }
        let ports = program
            .outputs
            .iter()
            .map(|value| root_of(*value))
            .collect();
        Self {
            root,
            readers,
            writers,
            ports,
        }
    }

    fn root_of(&self, value: u32) -> u32 {
        *self.root.get(&value).unwrap_or(&value)
    }
}

/// The bytes a value may occupy in the arena, at the max bounds (`None` off the arena).
fn arena_span(program: &GraphProgram, fused: &FusedProgram, value: u32) -> Option<(u64, u64)> {
    match fused.arena.locations.get(value as usize)? {
        ValueLocation::Arena(offset) => {
            Some((*offset, program.bytes_with(value, &program.symbol_bounds)?))
        }
        _ => None,
    }
}

/// A value's dimensions where every one is static (whatever the symbols bind), else `None`.
fn static_dims(program: &GraphProgram, value: u32) -> Option<Vec<u64>> {
    let dims = program.dims.get(value as usize)?;
    dims.iter()
        .all(|dim| matches!(dim, Dim::Static(_)))
        .then(|| program.max_dims(value))
        .flatten()
}

/// The Concat parts at `index`: `(axis, the operands, parts)` when steps `index..index + parts` are a
/// whole Concat (every operand's part, in order, one target).
fn concat_at(steps: &[CardStep], index: usize) -> Option<(i64, Vec<u32>, usize)> {
    let CardOp::ConcatPart { axis, operand: 0 } = steps.get(index)?.op else {
        return None;
    };
    let head = &steps[index];
    let parts = head.reads.len();
    for (operand, step) in steps.get(index..index + parts)?.iter().enumerate() {
        if step.op != (CardOp::ConcatPart { axis, operand })
            || step.reads != head.reads
            || step.target != head.target
        {
            return None;
        }
    }
    Some((axis, head.reads.clone(), parts))
}

/// **A Concat of Slices of one source as one copy** (TF-P02-080, YOLOX's Focus: eight Slices and four
/// Concat parts, twelve dispatches): where a whole Concat's every operand is a Slice (or a Slice of a
/// Slice, every step positive) of one source with static dimensions, each Slice's result read by the
/// next Slice or the Concat alone, no output port, and the Slices are exactly the dispatches before the
/// Concat, the run becomes one [`CardOp::StridedView`]: each operand is a strided view of the source
/// (the Slices composed), the views differ only in their first element, and those firsts are a
/// mixed-radix sum over the operand's index on the Concat axis (`first(q) = first(0) + ⌊q / r₁⌋ · s₀ +
/// (q mod r₁) · s₁`), so the result is the source read over the result's axes with the Concat axis split
/// into `(r₀, r₁, extent)`. A copy moves bits: every element is the one the dispatches wrote. Taken
/// where the view's block fits the run's geometry slots (adjacent) and the result does not share bytes
/// with the source; it carries the run's barrier.
fn view_steps(program: &GraphProgram, fused: &FusedProgram, steps: Vec<CardStep>) -> Vec<CardStep> {
    /// The strided view one Concat operand is of its source.
    struct SliceView {
        source: u32,
        /// `(extent, stride)` an axis of the source, outermost first.
        axes: Vec<(u64, u64)>,
        first: u64,
        /// The Slice dispatches it took, by index.
        slices: Vec<usize>,
    }
    let facts = CopyFacts::of(program, &steps);
    let view_of = |operand: u32, parts: usize, before: usize| -> Option<SliceView> {
        let mut chain = Vec::new();
        let mut value = operand;
        let mut wanted = parts;
        loop {
            let producer = (0..before)
                .rev()
                .find(|k| steps[*k].target == CardTarget::Value(value))?;
            let CardOp::Slice { selection } = &steps[producer].op else {
                return None;
            };
            if facts.root_of(value) != value
                || facts.readers.get(&value) != Some(&wanted)
                || facts.writers.get(&value) != Some(&1)
                || facts.ports.contains(&value)
            {
                return None;
            }
            chain.push((producer, selection.clone()));
            value = *steps[producer].reads.first()?;
            wanted = 1;
            if !matches!(
                (0..before)
                    .rev()
                    .find(|k| steps[*k].target == CardTarget::Value(value))
                    .map(|k| &steps[k].op),
                Some(CardOp::Slice { .. })
            ) {
                break;
            }
        }
        let source = value;
        let dims = static_dims(program, source)?;
        let rank = i64::try_from(dims.len()).ok()?;
        let mut axes: Vec<(u64, u64)> =
            dims.iter().copied().zip(row_major_strides(&dims)).collect();
        let mut first = 0_u64;
        for (_, selection) in chain.iter().rev() {
            for &(axis, start, end, by) in selection {
                let axis = usize::try_from(if axis < 0 { axis + rank } else { axis }).ok()?;
                let (extent, stride) = *axes.get(axis)?;
                if by <= 0 {
                    return None;
                }
                let (at, len) = slice_axis(i64::try_from(extent).ok()?, start, end, by);
                if len == 0 {
                    return None;
                }
                first = u64::try_from(at)
                    .ok()?
                    .checked_mul(stride)?
                    .checked_add(first)?;
                axes[axis] = (len, stride.checked_mul(u64::try_from(by).ok()?)?);
            }
        }
        let extents: Vec<u64> = axes.iter().map(|(extent, _)| *extent).collect();
        if Some(extents) != static_dims(program, operand) {
            return None;
        }
        Some(SliceView {
            source,
            axes,
            first,
            slices: chain.iter().map(|(k, _)| *k).collect(),
        })
    };
    let merged = |index: usize| -> Option<(CardStep, usize)> {
        let (axis, operands, parts) = concat_at(&steps, index)?;
        let concat = &steps[index];
        let CardTarget::Value(result) = concat.target else {
            return None;
        };
        let out = static_dims(program, result)?;
        let axis = usize::try_from(if axis < 0 {
            axis + i64::try_from(out.len()).ok()?
        } else {
            axis
        })
        .ok()?;
        let views = operands
            .iter()
            .map(|operand| view_of(*operand, parts, index))
            .collect::<Option<Vec<_>>>()?;
        let (source, axes) = (&views[0].source, &views[0].axes);
        if views
            .iter()
            .any(|view| view.source != *source || view.axes != *axes)
        {
            return None;
        }
        // the Slices are exactly the dispatches before the Concat
        let mut taken: Vec<usize> = views.iter().flat_map(|view| view.slices.clone()).collect();
        taken.sort_unstable();
        let start = index.checked_sub(taken.len())?;
        if taken != (start..index).collect::<Vec<_>>() {
            return None;
        }
        // the firsts as a mixed-radix sum over the operand index: (r0, r1) with r0 · r1 = parts
        let firsts: Vec<i128> = views.iter().map(|view| i128::from(view.first)).collect();
        let (r0, r1, s0, s1) = (1..=parts).filter(|r1| parts % r1 == 0).find_map(|r1| {
            let r0 = parts / r1;
            let s1 = if r1 > 1 { firsts[1] - firsts[0] } else { 0 };
            let s0 = if r0 > 1 { firsts[r1] - firsts[0] } else { 0 };
            let fits = s0 >= 0
                && s1 >= 0
                && firsts.iter().enumerate().all(|(q, first)| {
                    *first == firsts[0] + (q / r1) as i128 * s0 + (q % r1) as i128 * s1
                });
            fits.then_some((r0 as u64, r1 as u64, s0 as u64, s1 as u64))
        })?;
        let mut view: Vec<(u64, u64)> = Vec::with_capacity(axes.len() + 2);
        for (k, entry) in axes.iter().enumerate() {
            if k == axis {
                view.push((r0, s0));
                view.push((r1, s1));
            }
            view.push(*entry);
        }
        let mut want = out.clone();
        want[axis] = axes[axis].0.checked_mul(parts as u64)?;
        if want != out {
            return None;
        }
        let base = u64::try_from(firsts[0]).ok()?;
        let run = &steps[start..index + parts];
        let slots: u64 = run.iter().map(|step| step.geometry.1).sum();
        let adjacent = run
            .windows(2)
            .all(|pair| pair[0].geometry.0 + pair[0].geometry.1 == pair[1].geometry.0);
        let geometry = GatherGeometry::strided_view(&view, base).ok()?;
        let disjoint = match (
            arena_span(program, fused, result),
            arena_span(program, fused, *source),
        ) {
            (Some((from, length)), Some((at, bytes))) => from + length <= at || at + bytes <= from,
            _ => true,
        };
        if !adjacent
            || geometry.block_bytes() > slots
            || geometry.count() != out.iter().product::<u64>()
            || !disjoint
            || facts.ports.contains(&result)
        {
            return None;
        }
        Some((
            CardStep {
                node: concat.node,
                kernel: GraphKernel::CopyStrided,
                op: CardOp::StridedView { axes: view, base },
                reads: vec![*source],
                target: concat.target,
                barrier: run.iter().any(|step| step.barrier),
                geometry: (run[0].geometry.0, slots),
            },
            start,
        ))
    };
    let mut out: Vec<CardStep> = Vec::with_capacity(steps.len());
    let mut index = 0;
    while index < steps.len() {
        if let Some((step, start)) = merged(index) {
            let parts = steps[index].reads.len();
            out.truncate(out.len() - (index - start));
            out.push(step);
            index += parts;
            continue;
        }
        out.push(steps[index].clone());
        index += 1;
    }
    out
}

/// **A Concat whose operands are Concats, the inner parts written straight into the outer result**
/// (TF-P02-080, YOLOX's head: each level's `[1, 85, h, w]` Concat, reshaped to `[1, 85, h · w]`, is an
/// operand of the `[1, 85, 3549]` Concat on its last axis): where an operand of a whole outer Concat on
/// its last axis `a` is, through an elided view at most, the result of a whole inner Concat on an axis
/// before `a`, read by that outer Concat alone and no output port, whose dimensions are the outer
/// result's before `a` and whose axes from `a` on flatten into the operand's last axis, the inner
/// parts become [`CardOp::ConcatInto`] parts writing the outer result at its place and the outer part
/// of that operand goes. Every element lands where the two copies put it: the same bits. Taken where
/// every dimension is static, each part's block fits its slot, the outer result is no port and no
/// dispatch from the first inner part to the outer Concat (but the outer parts it replaces) reads or
/// writes a byte of the outer result (it is now written earlier).
fn nested_concat_steps(
    program: &GraphProgram,
    fused: &FusedProgram,
    steps: Vec<CardStep>,
) -> Vec<CardStep> {
    let facts = CopyFacts::of(program, &steps);
    let overlaps = |value: u32, span: (u64, u64)| {
        arena_span(program, fused, value)
            .is_some_and(|(at, bytes)| at < span.0 + span.1 && span.0 < at + bytes)
    };
    // the rewritten inner parts by index, and the outer parts that go
    let mut rewrites: BTreeMap<usize, CardStep> = BTreeMap::new();
    let mut dropped: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut barriers: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut index = 0;
    while index < steps.len() {
        let Some((axis, operands, parts)) = concat_at(&steps, index) else {
            index += 1;
            continue;
        };
        let outer_index = index;
        index += parts;
        let CardTarget::Value(outer) = steps[outer_index].target else {
            continue;
        };
        let Some(out) = static_dims(program, outer) else {
            continue;
        };
        let Ok(rank) = i64::try_from(out.len()) else {
            continue;
        };
        let outer_axis = if axis < 0 { axis + rank } else { axis };
        if usize::try_from(outer_axis) != Ok(out.len() - 1) || facts.ports.contains(&outer) {
            continue;
        }
        let outer_axis = out.len() - 1;
        let Some(span) = arena_span(program, fused, outer) else {
            continue;
        };
        // each operand's place along the outer axis
        let offsets = operands
            .iter()
            .scan(0_u64, |offset, operand| {
                let here = *offset;
                let extent = static_dims(program, *operand)?.last().copied()?;
                *offset = offset.checked_add(extent)?;
                Some(here)
            })
            // (a scan stops at an operand without static dimensions)
            .collect::<Vec<u64>>();
        if offsets.len() != operands.len() {
            continue;
        }
        // an inner Concat named twice is written at one place only: the outer keeps its parts
        let roots: std::collections::BTreeSet<u32> = operands
            .iter()
            .map(|operand| facts.root_of(*operand))
            .collect();
        if roots.len() != operands.len() {
            continue;
        }
        // the last operand first: an earlier one's window holds the later ones' rewritten parts
        let mut rewritten: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        for (position, operand) in operands.iter().enumerate().rev() {
            let inner = facts.root_of(*operand);
            let Some(inner_first) = (0..outer_index).find(|k| {
                matches!(steps[*k].op, CardOp::ConcatPart { operand: 0, .. })
                    && steps[*k].target == CardTarget::Value(inner)
            }) else {
                continue;
            };
            let Some((inner_axis, _, inner_parts)) = concat_at(&steps, inner_first) else {
                continue;
            };
            let (Some(inner_dims), Some(view_dims)) =
                (static_dims(program, inner), static_dims(program, *operand))
            else {
                continue;
            };
            let Ok(inner_rank) = i64::try_from(inner_dims.len()) else {
                continue;
            };
            let Ok(inner_axis) = usize::try_from(if inner_axis < 0 {
                inner_axis + inner_rank
            } else {
                inner_axis
            }) else {
                continue;
            };
            let flattened = inner_dims
                .get(outer_axis..)
                .map(|tail| tail.iter().product::<u64>());
            if inner_axis >= outer_axis
                || inner_dims.get(..outer_axis) != out.get(..outer_axis)
                || view_dims.get(..outer_axis) != out.get(..outer_axis)
                || view_dims.len() != out.len()
                || flattened != view_dims.last().copied()
                || facts.readers.get(&inner) != Some(&parts)
                || facts.writers.get(&inner) != Some(&inner_parts)
                || facts.ports.contains(&inner)
            {
                continue;
            }
            let parts_into: Vec<CardStep> = (0..inner_parts)
                .map(|part| CardStep {
                    op: CardOp::ConcatInto {
                        axis: inner_axis,
                        operand: part,
                        outer_axis,
                        offset: offsets[position],
                    },
                    target: CardTarget::Value(outer),
                    ..steps[inner_first + part].clone()
                })
                .collect();
            // each part's scatter fits its slot, and no part reads the outer result's bytes
            let fits = parts_into.iter().all(|step| {
                let CardOp::ConcatInto { operand, .. } = step.op else {
                    return false;
                };
                let Some(x_dims) = step
                    .reads
                    .get(operand)
                    .and_then(|x| static_dims(program, *x))
                else {
                    return false;
                };
                let strides = row_major_strides(&out);
                let mut destination = strides[..outer_axis].to_vec();
                for from in outer_axis..x_dims.len() {
                    destination
                        .push(strides[outer_axis] * x_dims[from + 1..].iter().product::<u64>());
                }
                GatherGeometry::scatter(&x_dims, &destination)
                    .is_ok_and(|geometry| geometry.block_bytes() <= step.geometry.1)
                    && !step.reads.iter().any(|read| overlaps(*read, span))
            });
            // nothing else from the first inner part to the outer Concat touches the outer result's
            // bytes (it is now written there)
            let own = inner_first..inner_first + inner_parts;
            let clear = (inner_first..outer_index).all(|k| {
                let step = &steps[k];
                own.contains(&k)
                    || rewritten.contains(&k)
                    || (!step.reads.iter().any(|read| overlaps(*read, span))
                        && (matches!(step.target, CardTarget::Patches { .. })
                            || !overlaps(step.target.value(), span)))
            });
            if !fits || !clear {
                continue;
            }
            rewritten.extend(own);
            for (k, step) in parts_into.into_iter().enumerate() {
                rewrites.insert(inner_first + k, step);
            }
            dropped.insert(outer_index + position);
        }
        // the first outer part left (or the dispatch after the Concat) waits for every earlier one
        if (outer_index..outer_index + parts).any(|k| dropped.contains(&k) && steps[k].barrier)
            && let Some(next) = (outer_index..steps.len())
                .find(|k| !dropped.contains(k) && !rewrites.contains_key(k))
        {
            barriers.insert(next);
        }
    }
    let mut out = Vec::with_capacity(steps.len());
    for (k, step) in steps.into_iter().enumerate() {
        if dropped.contains(&k) {
            continue;
        }
        let mut step = rewrites.remove(&k).unwrap_or(step);
        step.barrier |= barriers.contains(&k);
        out.push(step);
    }
    out
}

#[cfg(test)]
static UNPLACED_COPIES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Every Slice and Concat part a copy dispatch while the guard lives** (the A/B of the placed
/// copies' control), in this test process; dropping the guard, on a panic too, places them again.
/// Taken under [`crate::plugin::executor::plugin_lock`], as [`SeparateCopies`] is.
#[cfg(test)]
pub(crate) struct UnplacedCopies(());

#[cfg(test)]
impl UnplacedCopies {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        UNPLACED_COPIES.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for UnplacedCopies {
    fn drop(&mut self) {
        UNPLACED_COPIES.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Whether the copies that are one run of bytes are placed (a test may keep them dispatches).
fn placed_copies() -> bool {
    #[cfg(test)]
    let answer = !UNPLACED_COPIES.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let answer = true;
    answer
}

/// The run of its source's bytes a Slice dispatch copies, `(source, byte offset)`: the planner's
/// [`slice_run`] over the dispatch's selection.
fn slice_window(program: &GraphProgram, step: &CardStep) -> Option<(u32, u64)> {
    let (CardOp::Slice { selection }, CardTarget::Value(result), [source]) =
        (&step.op, step.target, step.reads.as_slice())
    else {
        return None;
    };
    Some((*source, slice_run(program, *source, result, selection)?))
}

/// The run of the result's bytes a Concat part writes, `(operand, byte offset)`: the planner's
/// `concat_part_run` over the part's operands.
fn concat_part_run(program: &GraphProgram, step: &CardStep) -> Option<(u32, u64)> {
    let (CardOp::ConcatPart { axis, operand }, CardTarget::Value(result)) = (&step.op, step.target)
    else {
        return None;
    };
    let at = tenta_schedule::graph::concat_part_run(program, result, *axis, &step.reads, *operand)?;
    Some((*step.reads.get(*operand)?, at))
}

/// **The copies that are one run of bytes go** (the ADR-0045 amendment of 2026-11-30, placed copies;
/// the shared [`place_copies`]): a Slice that takes one run of its source is placed inside it, and a
/// Concat operand that lands as one run of the result is written there by the dispatch that computes
/// it. The arena plan becomes the shared plan over the dispatches that stay, and the load holds that
/// arena. Every dispatch that stays computes what it computed, so every value's bits are the list's
/// own. A dispatch that goes hands its barrier to the next one; the order is derived again after.
/// Where the shared rule places nothing the list and its plan are untouched.
fn place_steps(
    program: &GraphProgram,
    fused: &mut FusedProgram,
    steps: Vec<CardStep>,
) -> Vec<CardStep> {
    let facts = CopyFacts::of(program, &steps);
    let placed: Vec<PlacedStep> = steps.iter().map(|step| placed_of(program, step)).collect();
    let Ok(Some(CopyPlacement { elided, arena, .. })) =
        place_copies(program, &fused.arena, &facts.root, &placed)
    else {
        return steps;
    };
    fused.arena = arena;
    let mut out = Vec::with_capacity(steps.len() - elided.len());
    let mut carried = false;
    for (index, mut step) in steps.into_iter().enumerate() {
        if elided.binary_search(&index).is_ok() {
            carried |= step.barrier;
            continue;
        }
        step.barrier |= std::mem::take(&mut carried);
        out.push(step);
    }
    out
}

/// Where [`order_card_steps`] places the seat's patch region: an arena offset no value reaches, so
/// the region meets nothing but itself.
const PATCH_REGION_ORDER_AT: u64 = 1 << 62;

/// Whether a dispatch reads the bytes of its `position`-th read: a Concat part reads its own
/// operand's and takes the other operands' extents alone.
fn reads_bytes_at(step: &CardStep, position: usize) -> bool {
    match step.op {
        CardOp::ConcatPart { operand, .. } | CardOp::ConcatInto { operand, .. } => {
            position == operand
        }
        _ => true,
    }
}

/// What one dispatch of the list that runs reads and writes, as byte ranges of the staging layout
/// and the fused program's arena plan (the patch region at [`PATCH_REGION_ORDER_AT`]): a lowered
/// Conv's product reads the patch region in place of `x`. `None` where a value it names has no
/// location. A Concat part's reads are its own operand's bytes
/// ([`reads_bytes_at`]).
fn card_step_access(
    program: &GraphProgram,
    fused: &FusedProgram,
    layout: &StagingLayout,
    step: &CardStep,
    patches_bytes: u64,
) -> Option<(Vec<ByteRange>, Vec<ByteRange>)> {
    let range = |value: u32| -> Option<ByteRange> {
        let size = program.bytes_with(value, &program.symbol_bounds)?;
        let (space, start) = match *fused.arena.locations.get(usize::try_from(value).ok()?)? {
            ValueLocation::Input(k) => (Space::Input, *layout.inputs.get(k)?),
            ValueLocation::Weight(k) => (Space::Weights, *layout.weights.get(k)?),
            ValueLocation::Output(p) => (Space::Output, *layout.outputs.get(p)?),
            ValueLocation::Arena(offset) => (Space::Arena, offset),
            ValueLocation::Unused | ValueLocation::Absorbed => return None,
        };
        Some(ByteRange {
            space,
            start,
            end: start.checked_add(size)?,
        })
    };
    let patches = ByteRange {
        space: Space::Arena,
        start: PATCH_REGION_ORDER_AT,
        end: PATCH_REGION_ORDER_AT.checked_add(patches_bytes)?,
    };
    let reads = step
        .reads
        .iter()
        .enumerate()
        .filter(|(position, _)| reads_bytes_at(step, *position))
        .map(|(position, value)| match step.op {
            CardOp::PatchedConv { .. } if position == 0 => Some(patches),
            _ => range(*value),
        })
        .collect::<Option<Vec<_>>>()?;
    let write = match step.target {
        CardTarget::Value(value) => range(value)?,
        CardTarget::Port { port, value } => {
            let start = *layout.outputs.get(port)?;
            ByteRange {
                space: Space::Output,
                start,
                end: start.checked_add(program.bytes_with(value, &program.symbol_bounds)?)?,
            }
        }
        CardTarget::Patches { .. } => patches,
    };
    Some((reads, vec![write]))
}

/// **The barriers of the list that runs** (the review of the copy merges and the SiLU epilogue,
/// TF-P02-080): the greedy RAW, WAR and WAW order of [`dispatch_order`] over each dispatch's
/// [`card_step_access`], kept on top of every barrier the list already carries (a barrier the
/// rewrites placed stays, and closes the window as any barrier does). Two parts of one Concat
/// (`ConcatPart` or `ConcatInto` into one result) write disjoint parts of it, so their shared result
/// is no WAW between them, as [`card_plan`] never ordered the parts of a Concat. A dispatch whose
/// access cannot be stated carries the barrier, and the one after it does too.
fn order_card_steps(
    program: &GraphProgram,
    fused: &FusedProgram,
    layout: &StagingLayout,
    steps: &mut [CardStep],
    patches_bytes: u64,
) {
    let meets =
        |a: &[ByteRange], b: &[ByteRange]| a.iter().any(|x| b.iter().any(|y| x.overlaps(y)));
    let part_of = |step: &CardStep| match (&step.op, step.target) {
        (CardOp::ConcatPart { .. } | CardOp::ConcatInto { .. }, CardTarget::Value(value)) => {
            Some(value)
        }
        _ => None,
    };
    let accesses: Vec<_> = steps
        .iter()
        .map(|step| card_step_access(program, fused, layout, step, patches_bytes))
        .collect();
    let mut open: Vec<usize> = Vec::new();
    let mut unknown_before = false;
    for k in 0..steps.len() {
        let hazard = match &accesses[k] {
            None => true,
            Some((reads, writes)) => {
                unknown_before
                    || open.iter().any(|&j| {
                        let Some((earlier_reads, earlier_writes)) = &accesses[j] else {
                            return true;
                        };
                        let parts = part_of(&steps[j]).is_some()
                            && part_of(&steps[j]) == part_of(&steps[k]);
                        meets(earlier_writes, reads)
                            || meets(earlier_reads, writes)
                            || (!parts && meets(earlier_writes, writes))
                    })
            }
        };
        unknown_before = accesses[k].is_none();
        if hazard || steps[k].barrier {
            steps[k].barrier = true;
            open.clear();
        }
        open.push(k);
    }
}

/// **The plan of an admitted program** for the variant this backend runs: the shared rewrite,
/// kernel selection per dispatch, the barriers of [`dispatch_order`], the geometry slots of
/// [`step_geometry_bytes`], and every dispatch built once at the max bounds, so a graph a
/// program's limits cannot carry is refused here, at load.
///
/// # Errors
/// The plan's own refusal; `UNSUPPORTED` for a dispatch past the programs' limits or a batch past
/// [`MAX_GRAPH_DISPATCHES`].
#[cfg(test)]
pub(crate) fn card_plan(
    program: &GraphProgram,
    weight_offsets: Vec<u64>,
    seats: u32,
    fused_variant: bool,
) -> Result<CardPlan, CardGraphError> {
    plan_folded(program, program, &[], weight_offsets, seats, fused_variant)
}

/// **The plan of an admitted program whose ports of bytes are folded** (ADR-0045 amendment of 2026-11-30, the byte
/// input): the planner's fold ([`fold_byte_ports`]), then [`card_plan`]'s plan of the folded program, in which a port
/// of bytes is an `f32` port its lookups fill. Answers the folded program, which is the one every dispatch is built from.
///
/// # Errors
/// What [`card_plan`] refuses; a port of bytes that does not fold, by the planner's refusal.
pub(crate) fn card_plan_of(
    admitted: &GraphProgram,
    weight_offsets: Vec<u64>,
    seats: u32,
    fused_variant: bool,
) -> Result<(GraphProgram, CardPlan), CardGraphError> {
    let fold = fold_byte_ports(admitted).map_err(CardGraphError::Admission)?;
    // a table's values live in the seat's copy of the inputs, which no output is read from
    if fold
        .ports
        .iter()
        .any(|byte| fold.program.outputs.contains(&byte.port))
    {
        return Err(CardGraphError::Unsupported(
            "an output port that is a port of bytes' table",
        ));
    }
    let plan = plan_folded(
        &fold.program,
        admitted,
        &fold.ports,
        weight_offsets,
        seats,
        fused_variant,
    )?;
    Ok((fold.program, plan))
}

/// [`card_plan`] over `program`, the fold of `admitted` with the ports `byte_ports`: the staging a request is written to
/// and the figures the host charged are the admitted program's, everything a dispatch reads and writes the folded one's.
fn plan_folded(
    program: &GraphProgram,
    admitted: &GraphProgram,
    byte_ports: &[BytePort],
    weight_offsets: Vec<u64>,
    seats: u32,
    fused_variant: bool,
) -> Result<CardPlan, CardGraphError> {
    let mut fused = dispatch_list(program, fused_variant)?;
    if program
        .dtypes
        .iter()
        .take(program.input_count as usize)
        .any(|dtype| *dtype != 66 && *dtype != INT64)
    {
        return Err(CardGraphError::Unsupported(
            "an input port of a type the copies do not move",
        ));
    }
    let dispatches = fused
        .steps
        .iter()
        .try_fold(0_usize, |total, step| {
            total.checked_add(step_dispatches(program, step)?)
        })
        .ok_or(CardGraphError::Invalid("a step the program does not have"))?;
    if dispatches > MAX_GRAPH_DISPATCHES {
        return Err(CardGraphError::Unsupported(
            "a graph past the dispatches one batch carries",
        ));
    }
    // the host charged the admitted program's figures and knows no fold: the folded list lies within them
    if !byte_ports.is_empty() {
        let blocks = |of: &GraphProgram| {
            fuse(of, fused_variant)
                .ok()?
                .steps
                .iter()
                .try_fold(0_usize, |total, step| {
                    total.checked_add(step_dispatches(of, step)?)
                })
        };
        let within = blocks(program)
            .zip(blocks(admitted))
            .is_some_and(|(folded, charged)| folded <= charged)
            && program_geometry_bytes(program, fused_variant)
                .zip(program_geometry_bytes(admitted, fused_variant))
                .is_some_and(|(folded, charged)| folded <= charged);
        if !within {
            return Err(CardGraphError::Unsupported(
                "a folded port of bytes past the host's figures",
            ));
        }
    }
    let layout = StagingLayout::of(program).ok_or(CardGraphError::Unsupported("staging size"))?;
    // what a request is written to: the admitted program's input staging (a port of bytes a byte an element)
    let wire_layout =
        StagingLayout::of(admitted).ok_or(CardGraphError::Unsupported("staging size"))?;
    let access = dispatch_access(program, &layout, &fused)
        .ok_or(CardGraphError::Invalid("a dispatch has no location"))?;
    let barriers: std::collections::BTreeSet<usize> = dispatch_order(&access)
        .into_iter()
        .map(|barrier| barrier.dispatch)
        .collect();
    let max = |value: u32| {
        program
            .max_dims(value)
            .ok_or(CardGraphError::Invalid("a dimension cannot be evaluated"))
    };
    let mut steps = Vec::with_capacity(dispatches);
    let mut geometry_at = 0_u64;
    let last = fused.steps.len().saturating_sub(1);
    for (index, step) in fused.steps.iter().enumerate() {
        let slot = step_geometry_bytes(program, step)
            .ok_or(CardGraphError::Unsupported("geometry size"))?;
        let (kernel, op, reads, target) = match step {
            FusedStep::PortCopy { port, value }
                if !matches!(program.dtypes.get(*value as usize), Some(&66 | &INT64)) =>
            {
                return Err(CardGraphError::Unsupported(
                    "an output port of a type the copies do not move",
                ));
            }
            FusedStep::PortCopy { port, value } => (
                GraphKernel::CopyStrided,
                CardOp::Copy,
                vec![*value],
                CardTarget::Port {
                    port: *port,
                    value: *value,
                },
            ),
            FusedStep::Node {
                node,
                reads,
                write,
                epilogue,
                gather,
            } => {
                let graph_node = program
                    .nodes
                    .get(*node)
                    .ok_or(CardGraphError::Invalid("node"))?;
                let (kernel, op) = match (&graph_node.op, epilogue) {
                    (
                        GraphOp::Conv {
                            group,
                            kernel,
                            pads,
                            strides,
                            dilations,
                        },
                        Epilogue::None | Epilogue::Relu,
                    ) => {
                        let shape = GraphConvShape {
                            group: *group,
                            kernel: *kernel,
                            pads: *pads,
                            strides: *strides,
                            dilations: *dilations,
                        };
                        let x = max(*reads.first().ok_or(CardGraphError::Invalid("Conv x"))?)?;
                        let w = max(*reads.get(1).ok_or(CardGraphError::Invalid("Conv w"))?)?;
                        (
                            conv_kernel(&shape, &x, &w),
                            CardOp::Conv {
                                shape,
                                relu: *epilogue == Epilogue::Relu,
                                rows: false,
                                edge: false,
                                silu: None,
                                tail: Vec::new(),
                            },
                        )
                    }
                    (
                        GraphOp::MaxPool {
                            kernel,
                            pads,
                            strides,
                        },
                        Epilogue::None,
                    ) => (
                        GraphKernel::MaxPool,
                        CardOp::Pool {
                            shape: GraphPoolShape {
                                kernel: *kernel,
                                pads: *pads,
                                strides: *strides,
                            },
                        },
                    ),
                    (GraphOp::Relu, Epilogue::None) => {
                        (GraphKernel::Unary, CardOp::Unary(UnaryOperation::Relu))
                    }
                    (GraphOp::Sigmoid, Epilogue::None) => {
                        (GraphKernel::Unary, CardOp::Unary(UnaryOperation::Sigmoid))
                    }
                    (GraphOp::Add, Epilogue::None) => {
                        let gather = match gather {
                            Some((position, resize)) => {
                                let GraphOp::Resize {
                                    scales,
                                    linear: false,
                                } = &program
                                    .nodes
                                    .get(*resize)
                                    .ok_or(CardGraphError::Invalid("F2 Resize"))?
                                    .op
                                else {
                                    return Err(CardGraphError::Invalid("F2 gathers a Resize"));
                                };
                                Some((*position, scales_of(scales)))
                            }
                            None => None,
                        };
                        (GraphKernel::Add, CardOp::Add { gather })
                    }
                    (
                        GraphOp::Resize {
                            scales,
                            linear: false,
                        },
                        Epilogue::None,
                    ) => (
                        GraphKernel::ResizeNearest,
                        CardOp::Resize {
                            scales: scales_of(scales),
                        },
                    ),
                    (
                        GraphOp::Resize {
                            scales,
                            linear: true,
                        },
                        Epilogue::None,
                    ) => (
                        GraphKernel::ResizeLinear,
                        CardOp::ResizeLinear {
                            scales: scales_of(scales),
                        },
                    ),
                    (GraphOp::Transpose { perm }, Epilogue::None | Epilogue::Sigmoid) => (
                        if *epilogue == Epilogue::None && swaps_last_two(perm) {
                            GraphKernel::TransposeTile
                        } else {
                            GraphKernel::CopyStrided
                        },
                        CardOp::Transpose {
                            perm: perm.clone(),
                            sigmoid: *epilogue == Epilogue::Sigmoid,
                        },
                    ),
                    (
                        GraphOp::Reshape
                        | GraphOp::Identity
                        | GraphOp::Squeeze { .. }
                        | GraphOp::Unsqueeze { .. },
                        Epilogue::None,
                    ) => (GraphKernel::CopyStrided, CardOp::Copy),
                    (GraphOp::Sub, Epilogue::None) => (GraphKernel::Add, CardOp::Sub),
                    (GraphOp::Div, Epilogue::None) => (GraphKernel::Add, CardOp::Div),
                    (GraphOp::Sqrt, Epilogue::None) => {
                        (GraphKernel::Unary, CardOp::Unary(UnaryOperation::Sqrt))
                    }
                    (GraphOp::Pow, Epilogue::None) => {
                        (GraphKernel::Unary, CardOp::Unary(UnaryOperation::Square))
                    }
                    (GraphOp::ReduceMean, Epilogue::None) => {
                        (GraphKernel::GlobalAveragePool, CardOp::ReduceMean)
                    }
                    (GraphOp::AveragePool { kernel, strides }, Epilogue::None) => (
                        GraphKernel::MaxPool,
                        CardOp::AveragePool {
                            kernel: *kernel,
                            strides: *strides,
                        },
                    ),
                    (GraphOp::Softmax, Epilogue::None) => (GraphKernel::Softmax, CardOp::Softmax),
                    (GraphOp::MatMul, Epilogue::None) => (
                        if tiled_matmul(program, reads) {
                            GraphKernel::ConvPointwiseTile
                        } else {
                            GraphKernel::MatMul
                        },
                        CardOp::MatMul,
                    ),
                    (GraphOp::Mul, Epilogue::None) => (GraphKernel::Add, CardOp::Mul),
                    (
                        GraphOp::Slice {
                            starts,
                            ends,
                            axes,
                            steps,
                        },
                        Epilogue::None,
                    ) => {
                        if [ends.len(), axes.len(), steps.len()] != [starts.len(); 3] {
                            return Err(CardGraphError::Invalid("a Slice's selections"));
                        }
                        let selection = axes
                            .iter()
                            .zip(starts.iter().zip(ends.iter().zip(steps)))
                            .map(|(&axis, (&start, (&end, &step)))| (axis, start, end, step))
                            .collect();
                        (GraphKernel::CopyStrided, CardOp::Slice { selection })
                    }
                    (GraphOp::HardSigmoid { alpha, beta }, Epilogue::None) => (
                        GraphKernel::Unary,
                        CardOp::Unary(UnaryOperation::HardSigmoid {
                            alpha: *alpha,
                            beta: *beta,
                        }),
                    ),
                    (GraphOp::BatchNormalization { epsilon }, Epilogue::None) => (
                        GraphKernel::BatchNorm,
                        CardOp::BatchNorm { epsilon: *epsilon },
                    ),
                    (GraphOp::GlobalAveragePool, Epilogue::None) => {
                        (GraphKernel::GlobalAveragePool, CardOp::GlobalAveragePool)
                    }
                    (GraphOp::ConvTranspose { kernel }, Epilogue::None) => (
                        GraphKernel::ConvTranspose,
                        CardOp::ConvTranspose { kernel: *kernel },
                    ),
                    (GraphOp::Concat { axis }, Epilogue::None) => (
                        GraphKernel::CopyStrided,
                        CardOp::ConcatPart {
                            axis: *axis,
                            operand: 0,
                        },
                    ),
                    (
                        GraphOp::Erf
                        | GraphOp::Tanh
                        | GraphOp::Sin
                        | GraphOp::Cos
                        | GraphOp::Exp
                        | GraphOp::Softplus,
                        Epilogue::None,
                    ) => (
                        GraphKernel::Transcend,
                        CardOp::Transcend(match graph_node.op {
                            GraphOp::Erf => TranscendOperation::Erf,
                            GraphOp::Tanh => TranscendOperation::Tanh,
                            GraphOp::Sin => TranscendOperation::Sin,
                            GraphOp::Cos => TranscendOperation::Cos,
                            GraphOp::Exp => TranscendOperation::Exp,
                            _ => TranscendOperation::Softplus,
                        }),
                    ),
                    (GraphOp::Reciprocal, Epilogue::None) => (
                        GraphKernel::Unary,
                        CardOp::Unary(UnaryOperation::Reciprocal),
                    ),
                    (GraphOp::Clip { lo, hi }, Epilogue::None) => (
                        GraphKernel::Unary,
                        CardOp::Unary(UnaryOperation::Clip { lo: *lo, hi: *hi }),
                    ),
                    (GraphOp::Cast { from, to }, Epilogue::None) => (
                        GraphKernel::Unary,
                        CardOp::Unary(match (*from, *to) {
                            (66, 66) => UnaryOperation::CastCopy,
                            (66, BOOL_BYTE) => UnaryOperation::CastToBool,
                            (BOOL_BYTE, 66) => UnaryOperation::CastFromBool,
                            (BOOL_BYTE, BOOL_BYTE) => UnaryOperation::CastBool,
                            _ => {
                                return Err(CardGraphError::Unsupported(
                                    "a Cast between these types",
                                ));
                            }
                        }),
                    ),
                    (GraphOp::PRelu, Epilogue::None) => (GraphKernel::Add, CardOp::PRelu),
                    (GraphOp::Equal, Epilogue::None) => (GraphKernel::Add, CardOp::Equal),
                    (GraphOp::Where, Epilogue::None) => (GraphKernel::Where, CardOp::Where),
                    (GraphOp::Expand { .. }, Epilogue::None) => {
                        (GraphKernel::CopyStrided, CardOp::Expand)
                    }
                    (GraphOp::Tile { .. }, Epilogue::None) => {
                        (GraphKernel::CopyStrided, CardOp::Tile)
                    }
                    (GraphOp::Pad { pads, edge, value }, Epilogue::None) => {
                        let rank = pads.len() / 2;
                        if pads.len() != 2 * rank {
                            return Err(CardGraphError::Invalid("a Pad's pads"));
                        }
                        (
                            GraphKernel::CopyStrided,
                            CardOp::Pad {
                                before: pads[..rank].to_vec(),
                                edge: *edge,
                                value: *value,
                            },
                        )
                    }
                    (GraphOp::Fill { value, .. }, Epilogue::None) => {
                        (GraphKernel::Unary, CardOp::Fill { value: *value })
                    }
                    (GraphOp::ConstantList { values, .. }, Epilogue::None) => (
                        GraphKernel::CopyStrided,
                        CardOp::ConstantList {
                            values: values.clone(),
                        },
                    ),
                    (GraphOp::Embedding, Epilogue::None) => {
                        (GraphKernel::Embedding, CardOp::Embedding)
                    }
                    (GraphOp::ReduceSum, Epilogue::None) => {
                        (GraphKernel::GlobalAveragePool, CardOp::ReduceSum)
                    }
                    (GraphOp::ArgMax, Epilogue::None) => {
                        (GraphKernel::RowPick, CardOp::Pick(PickResult::Token))
                    }
                    (GraphOp::ReduceMax, Epilogue::None) => {
                        (GraphKernel::RowPick, CardOp::Pick(PickResult::Value))
                    }
                    (GraphOp::LayerNorm { epsilon }, Epilogue::None) => (
                        GraphKernel::LayerNorm,
                        CardOp::LayerNorm { epsilon: *epsilon },
                    ),
                    _ => {
                        return Err(CardGraphError::Invalid(
                            "an epilogue its node's program does not have",
                        ));
                    }
                };
                // the bool byte only where a program reads or writes it as a byte
                let dtype = |value: u32| program.dtypes.get(value as usize).copied();
                let bytes_allowed = |position: Option<usize>| match &op {
                    CardOp::Unary(
                        UnaryOperation::CastToBool
                        | UnaryOperation::CastFromBool
                        | UnaryOperation::CastBool,
                    ) => true,
                    CardOp::Equal => position.is_none(),
                    CardOp::Where => position == Some(0),
                    _ => false,
                };
                let expected = |position: Option<usize>| -> u32 {
                    match (&op, position) {
                        (CardOp::Unary(UnaryOperation::CastToBool), None)
                        | (CardOp::Unary(UnaryOperation::CastFromBool), Some(_))
                        | (CardOp::Unary(UnaryOperation::CastBool), _)
                        | (CardOp::Equal, None)
                        | (CardOp::Where, Some(0)) => BOOL_BYTE,
                        (CardOp::Embedding, Some(1)) | (CardOp::Pick(PickResult::Token), None) => {
                            INT64
                        }
                        _ => 66,
                    }
                };
                for (position, value) in reads
                    .iter()
                    .enumerate()
                    .map(|(k, v)| (Some(k), *v))
                    .chain(std::iter::once((None, *write)))
                {
                    let found = dtype(value).ok_or(CardGraphError::Invalid("a value's dtype"))?;
                    if found != expected(position)
                        || (found == BOOL_BYTE && !bytes_allowed(position))
                    {
                        return Err(CardGraphError::Unsupported(
                            "a value of a type its program does not move",
                        ));
                    }
                }
                (kernel, op, reads.clone(), CardTarget::Value(*write))
            }
        };
        // A Concat is one scatter copy an operand, each in its own slot of the step's geometry:
        // the first carries the step's barrier, the last the batch's when the step is last. The
        // copies write disjoint parts of the result and read nothing another writes, so no
        // barrier stands between them.
        let parts = step_dispatches(program, step)
            .filter(|parts| *parts >= 1)
            .ok_or(CardGraphError::Invalid("a step the program does not have"))?;
        let part_slot = slot / parts as u64;
        for part in 0..parts {
            let op = match &op {
                CardOp::ConcatPart { axis, .. } => CardOp::ConcatPart {
                    axis: *axis,
                    operand: part,
                },
                other => other.clone(),
            };
            steps.push(CardStep {
                node: match step {
                    FusedStep::Node { node, .. } => Some(*node),
                    FusedStep::PortCopy { .. } => None,
                },
                kernel,
                op,
                reads: reads.clone(),
                target,
                barrier: (part == 0 && barriers.contains(&index))
                    || (part + 1 == parts && index == last),
                geometry: (geometry_at, part_slot),
            });
            geometry_at = geometry_at
                .checked_add(part_slot)
                .ok_or(CardGraphError::Unsupported("geometry size"))?;
        }
    }
    if fused_variant {
        steps = pad_steps(program, &mut fused, steps);
    }
    // the elementwise chains and the Convs' SiLU epilogues, by the planner's rule; the arena is the
    // grouped list's from here on
    if fused_variant {
        steps = group_card_steps(program, &mut fused, steps);
    }
    let input_half = page(wire_layout.input_bytes).ok_or(CardGraphError::Unsupported("staging"))?;
    let seat_staging = page(layout.output_bytes)
        .and_then(|output| output.checked_add(input_half))
        .ok_or(CardGraphError::Unsupported("staging"))?;
    let kernarg_offset = seat_staging
        .checked_mul(u64::from(seats))
        .ok_or(CardGraphError::Unsupported("staging"))?;
    // the host's figure is the admitted program's (it knows no fold)
    let staging_bytes = program_host_staging_bytes(admitted, seats, fused_variant)
        .ok_or(CardGraphError::Unsupported("staging"))?;
    // One seat's argument block of the figure; the lowered Convs take the blocks it still holds.
    let kernarg_seat_bytes = staging_bytes.saturating_sub(kernarg_offset)
        / u64::from(seats.max(1))
        / crate::memory::PAGE_BYTES
        * crate::memory::PAGE_BYTES;
    let room = usize::try_from(kernarg_seat_bytes / KERNARG_BLOCK)
        .unwrap_or(0)
        .saturating_sub(steps.len());
    // the Convs the tiled direct walk takes; the lowering takes what it leaves on the direct program
    steps = direct_tile_steps(program, steps);
    let patches_bytes;
    (steps, patches_bytes) = patch_steps(program, steps, room);
    if fused_variant && merged_copies() {
        steps = view_steps(program, &fused, steps);
        steps = nested_concat_steps(program, &fused, steps);
    }
    // last: the copies that are one run of bytes go, and the arena is planned over what stays
    if fused_variant && placed_copies() {
        steps = place_steps(program, &mut fused, steps);
    }
    // The rewrites above change what a dispatch reads and writes (a Conv that takes its SiLU reads
    // `x` and writes the chain's result; a view or a scatter reads and writes other values), so the
    // barriers are ordered again over the list that runs.
    order_card_steps(program, &fused, &layout, &mut steps, patches_bytes);
    // The host charges the figures of `fuse(program, fused_variant)`; the views-elided list runs only where its own are no
    // larger, so the load holds the charged buffers and uses at most them.
    let geometry_bytes = program_geometry_bytes(admitted, fused_variant)
        .ok_or(CardGraphError::Unsupported("geometry size"))?;
    if geometry_at > geometry_bytes {
        return Err(CardGraphError::Invalid(
            "the geometry slots are past the shared figure",
        ));
    }
    // The layout this file addresses is the formula's: the seats' pairs, then an argument block a seat.
    let kernargs = (steps.len() as u64)
        .checked_mul(KERNARG_BLOCK)
        .and_then(page)
        .ok_or(CardGraphError::Unsupported("staging"))?;
    if kernargs > kernarg_seat_bytes
        || kernarg_seat_bytes
            .checked_mul(u64::from(seats))
            .and_then(|blocks| blocks.checked_add(kernarg_offset))
            .is_none_or(|end| end > staging_bytes)
    {
        return Err(CardGraphError::Invalid(
            "the staging layout is past the host's figure",
        ));
    }
    let arena = fused.arena.arena_bytes_per_seat;
    let input_copy_at = page(arena).ok_or(CardGraphError::Unsupported("arena"))?;
    // the seat's device copy of the inputs is the folded program's: a port of bytes holds its table's `f32` there
    let copy_tail_at = page(layout.input_bytes)
        .and_then(|inputs| inputs.checked_add(input_copy_at))
        .ok_or(CardGraphError::Unsupported("arena"))?;
    let byte_tails_at = (program.input_count as u64)
        .checked_mul(COPY_TAIL_BYTES)
        .and_then(page)
        .and_then(|tail| tail.checked_add(copy_tail_at))
        .ok_or(CardGraphError::Unsupported("arena"))?;
    let mut byte_tails = 0_u64;
    let mut card_byte_ports = Vec::with_capacity(byte_ports.len());
    for fold in byte_ports {
        let unsupported = CardGraphError::Unsupported("a port of bytes past its lookups");
        let dims = program.max_dims(fold.port).ok_or(unsupported.clone())?;
        let lookups = dims
            .first()
            .and_then(|batch| batch.checked_mul(fold.channels))
            .filter(|lookups| (1..=BYTE_LOOKUP_CAP).contains(lookups))
            .ok_or(unsupported.clone())?;
        let table = fold
            .channels
            .checked_mul(BYTE_TABLE_BYTES)
            .ok_or(unsupported.clone())?;
        let table_at = byte_tails_at
            .checked_add(byte_tails)
            .ok_or(unsupported.clone())?;
        let blocks_at = table_at.checked_add(table).ok_or(unsupported.clone())?;
        byte_tails = lookups
            .checked_mul(KERNARG_BLOCK)
            .and_then(|blocks| blocks.checked_add(table))
            .and_then(|bytes| bytes.checked_add(byte_tails))
            .ok_or(unsupported)?;
        card_byte_ports.push(CardBytePort {
            fold: fold.clone(),
            table_at,
            blocks_at,
            lookups,
        });
    }
    let patches_at = page(byte_tails)
        .and_then(|tails| tails.checked_add(byte_tails_at))
        .ok_or(CardGraphError::Unsupported("arena"))?;
    let wire_inputs = (0..admitted.input_count as usize)
        .map(|port| Some((*admitted.dtypes.get(port)?, *wire_layout.inputs.get(port)?)))
        .collect::<Option<Vec<_>>>()
        .ok_or(CardGraphError::Invalid("an input port has no place"))?;
    let seat_device_bytes = page(patches_bytes)
        .and_then(|patches| patches.checked_add(patches_at))
        .ok_or(CardGraphError::Unsupported("arena"))?;
    let plan = CardPlan {
        steps,
        fused,
        layout,
        weight_offsets,
        input_half,
        seat_staging,
        kernarg_offset,
        kernarg_seat_bytes,
        staging_bytes,
        geometry_bytes,
        arena,
        input_copy_at,
        copy_tail_at,
        patches_at,
        patches_bytes,
        seat_device_bytes,
        wire_inputs,
        byte_ports: card_byte_ports,
    };
    // Every dispatch built once at the max bounds, on no buffer: a program's limits refuse here.
    let addresses = Addresses::nowhere(&plan);
    for step in &plan.steps {
        build_step(&plan, program, &program.symbol_bounds, step, &addresses, 0)?;
    }
    for port in 0..program.input_count {
        match plan.byte_ports.iter().find(|byte| byte.fold.port == port) {
            Some(byte) => {
                build_byte_lookups(&plan, program, &program.symbol_bounds, byte, &addresses, 0)?;
            }
            None => {
                build_input_copy(&plan, program, &program.symbol_bounds, port, &addresses, 0)?;
            }
        }
    }
    Ok(plan)
}

// ---- dispatch arguments ------------------------------------------------------------------------

/// One dispatch's arguments, as its program's builder made them.
#[derive(Clone, Debug)]
enum CardArgs {
    Chain(Box<ChainArguments>),
    Conv(ConvArguments),
    Pool(PoolArguments),
    Unary(UnaryArguments),
    Gather(GatherArguments),
    BatchNorm(BatchNormArguments),
    GlobalPool(GlobalPoolArguments),
    ConvTranspose(ConvTransposeArguments),
    Softmax(SoftmaxArguments),
    MatMul(MatMulArguments),
    Transcend(TranscendArguments),
    Embedding(EmbeddingArguments),
    LayerNorm(LayerNormArguments),
    TransposeTile(TransposeTileArguments),
    RowPick(RowPickArguments),
    ResizeLinear(ResizeLinearArguments),
}

impl CardArgs {
    fn kernarg(&self) -> Vec<u8> {
        match self {
            Self::Chain(args) => args.kernarg(),
            Self::Conv(args) => args.kernarg(),
            Self::Pool(args) => args.kernarg(),
            Self::Unary(args) => args.kernarg(),
            Self::Gather(args) => args.kernarg(),
            Self::BatchNorm(args) => args.kernarg(),
            Self::GlobalPool(args) => args.kernarg(),
            Self::ConvTranspose(args) => args.kernarg(),
            Self::Softmax(args) => args.kernarg(),
            Self::MatMul(args) => args.kernarg(),
            Self::Transcend(args) => args.kernarg(),
            Self::Embedding(args) => args.kernarg(),
            Self::LayerNorm(args) => args.kernarg(),
            Self::TransposeTile(args) => args.kernarg(),
            Self::RowPick(args) => args.kernarg(),
            Self::ResizeLinear(args) => args.kernarg(),
        }
    }

    fn workgroups(&self) -> u32 {
        match self {
            Self::Chain(args) => args.workgroups(),
            Self::Conv(args) => args.workgroups(),
            Self::Pool(args) => args.workgroups(),
            Self::Unary(args) => args.workgroups(),
            Self::Gather(args) => args.workgroups(),
            Self::BatchNorm(args) => args.workgroups(),
            Self::GlobalPool(args) => args.workgroups(),
            Self::ConvTranspose(args) => args.workgroups(),
            Self::Softmax(args) => args.workgroups(),
            Self::MatMul(args) => args.workgroups(),
            Self::Transcend(args) => args.workgroups(),
            Self::Embedding(args) => args.workgroups(),
            Self::LayerNorm(args) => args.workgroups(),
            Self::TransposeTile(args) => args.workgroups(),
            Self::RowPick(args) => args.workgroups(),
            Self::ResizeLinear(args) => args.workgroups(),
        }
    }
}

/// The base addresses a seat's dispatches resolve against.
struct Addresses {
    staging: u64,
    weights: u64,
    arena: u64,
    geometry: u64,
    input_half: u64,
    seat_staging: u64,
}

impl Addresses {
    /// Addresses of no buffer, for the build at load that only checks the programs' limits.
    fn nowhere(plan: &CardPlan) -> Self {
        Self {
            staging: 0,
            weights: 0,
            arena: 0,
            geometry: 0,
            input_half: plan.input_half,
            seat_staging: plan.seat_staging,
        }
    }

    /// Where `location` is for seat `slot`.
    fn of(
        &self,
        plan: &CardPlan,
        slot: u32,
        location: ValueLocation,
    ) -> Result<u64, CardGraphError> {
        let invalid = CardGraphError::Invalid("an operand's location");
        let seat = self
            .seat_staging
            .checked_mul(u64::from(slot))
            .and_then(|at| at.checked_add(self.staging))
            .ok_or(invalid.clone())?;
        let address = match location {
            // A node reads a request input from the seat's device copy of it, not from the staging.
            ValueLocation::Input(k) => self
                .arena
                .checked_add(plan.input_copy_at)
                .and_then(|copy| copy.checked_add(*plan.layout.inputs.get(k)?)),
            ValueLocation::Weight(k) => self
                .weights
                .checked_add(*plan.weight_offsets.get(k).ok_or(invalid.clone())?),
            ValueLocation::Arena(offset) => self.arena.checked_add(offset),
            ValueLocation::Output(port) => seat
                .checked_add(self.input_half)
                .and_then(|out| out.checked_add(*plan.layout.outputs.get(port)?)),
            ValueLocation::Unused | ValueLocation::Absorbed => None,
        };
        address.ok_or(invalid)
    }
}

/// A dispatch's geometry block, as the prepare streams it into the load's geometry buffer.
enum StepBlock {
    /// A gather's: records and tables, streamed.
    Gather(GatherGeometry),
    /// A chain's records ([`ChainArguments::block`]).
    Bytes(Vec<u8>),
}

impl StepBlock {
    fn encode_to(
        &self,
        mut sink: impl FnMut(&[u8]) -> Result<(), GraphArgumentError>,
    ) -> Result<(), GraphArgumentError> {
        match self {
            Self::Gather(geometry) => geometry.encode_to(sink),
            Self::Bytes(bytes) => sink(bytes),
        }
    }
}

/// The element count of `dims`.
fn count(dims: &[u64]) -> u64 {
    dims.iter().product()
}

/// **Builds one dispatch's arguments** for a binding, against a seat's addresses; for a gather it
/// also answers the geometry, which the caller streams into the load's geometry buffer. Checked
/// beyond the builders' own checks: every gather operand's reach lies inside its value, every
/// result's extent is its value's, the grid fits the packet's 32-bit size, and the block fits its
/// slot.
fn build_step(
    plan: &CardPlan,
    program: &GraphProgram,
    symbols: &Symbols,
    step: &CardStep,
    addresses: &Addresses,
    slot: u32,
) -> Result<(CardArgs, Option<StepBlock>), CardGraphError> {
    let dims = |value: u32| {
        program
            .dims_with(value, symbols)
            .ok_or(CardGraphError::Invalid("a dimension cannot be evaluated"))
    };
    let location = |value: u32| -> Result<ValueLocation, CardGraphError> {
        plan.fused
            .arena
            .locations
            .get(value as usize)
            .copied()
            .ok_or(CardGraphError::Invalid("a value has no location"))
    };
    let at = |value: u32| addresses.of(plan, slot, location(value)?);
    let read = |index: usize| -> Result<u32, CardGraphError> {
        step.reads
            .get(index)
            .copied()
            .ok_or(CardGraphError::Invalid("an operand is missing"))
    };
    let patches_address = addresses
        .arena
        .checked_add(plan.patches_at)
        .ok_or(CardGraphError::Invalid("the patch region"))?;
    let (dst, written) = match step.target {
        CardTarget::Value(value) => (at(value)?, value),
        CardTarget::Port { port, value } => (
            addresses.of(plan, slot, ValueLocation::Output(port))?,
            value,
        ),
        CardTarget::Patches { value } => (patches_address, value),
    };
    // a lowered Conv's patch matrix, held to the region the plan sized at the max bounds
    let patches_of = |x: u32, w: u32, shape: GraphConvShape| {
        let args = ConvArguments::new(
            GraphKernel::ConvPatches,
            patches_address,
            at(x)?,
            at(w)?,
            None,
            false,
            &dims(x)?,
            &dims(w)?,
            shape,
        )?;
        if count(&args.out_dims()).checked_mul(4) > Some(plan.patches_bytes) {
            return Err(CardGraphError::Invalid(
                "a patch matrix is past the patch region",
            ));
        }
        Ok(args)
    };
    let out_dims = dims(written)?;
    let geometry_address = addresses
        .geometry
        .checked_add(step.geometry.0)
        .ok_or(CardGraphError::Invalid("geometry address"))?;
    let gather = |geometry: GatherGeometry,
                  sources: [u32; 2],
                  operands: usize,
                  flags: u32|
     -> Result<(CardArgs, Option<StepBlock>), CardGraphError> {
        if geometry.count() != count(&out_dims) || geometry.block_bytes() > step.geometry.1 {
            return Err(CardGraphError::Invalid(
                "a gather's count or block is not its slot's",
            ));
        }
        let mut addresses_of = [0_u64; 2];
        for operand in 0..operands {
            let value = sources[operand];
            let elements = count(&dims(value)?);
            if geometry
                .reach(operand)
                .is_none_or(|reach| reach >= elements)
            {
                return Err(CardGraphError::Invalid("a gather reaches past its operand"));
            }
            addresses_of[operand] = at(value)?;
        }
        let args = GatherArguments::new(
            step.kernel,
            dst,
            addresses_of,
            geometry_address,
            &geometry,
            flags,
        )?;
        Ok((CardArgs::Gather(args), Some(StepBlock::Gather(geometry))))
    };
    let (args, geometry) = match &step.op {
        CardOp::Chain { ops } => {
            let operands = step
                .reads
                .iter()
                .map(|value| Ok((at(*value)?, dims(*value)?)))
                .collect::<Result<Vec<_>, CardGraphError>>()?;
            let borrowed: Vec<(u64, &[u64])> = operands
                .iter()
                .map(|(address, dims)| (*address, dims.as_slice()))
                .collect();
            let args = ChainArguments::new(dst, geometry_address, &out_dims, &borrowed, ops)?;
            if args.block_bytes() > step.geometry.1 {
                return Err(CardGraphError::Invalid("a chain's block is past its slot"));
            }
            let block = args.block()?;
            (
                CardArgs::Chain(Box::new(args)),
                Some(StepBlock::Bytes(block)),
            )
        }
        CardOp::Conv {
            shape,
            relu,
            rows,
            edge,
            silu,
            tail,
        } => {
            let (x, w) = (read(0)?, read(1)?);
            let (bias, own) = conv_reads(step).ok_or(CardGraphError::Invalid(
                "a Conv's reads are not its operands and its tail's",
            ))?;
            let mut x_dims = dims(x)?;
            if *rows {
                if x_dims.len() != 3 {
                    return Err(CardGraphError::Invalid(
                        "a folded Pad's input is not [N, C, W]",
                    ));
                }
                x_dims.insert(2, 1);
            }
            let args = ConvArguments::new(
                step.kernel,
                dst,
                at(x)?,
                at(w)?,
                match bias {
                    Some(bias) => Some(at(bias)?),
                    None => None,
                },
                *relu,
                &x_dims,
                &dims(w)?,
                *shape,
            )?;
            let args = if *edge {
                args.with_edge(step.kernel)?
            } else {
                args
            };
            let args = match silu {
                Some(sigmoid_first) => args.with_silu(step.kernel, *sigmoid_first)?,
                None => args,
            };
            let args = if tail.is_empty() {
                args
            } else {
                let mut own = own.iter();
                let mut operands = Vec::with_capacity(tail.len());
                for (kind, _) in tail {
                    operands.push(if kind.is_unary() {
                        None
                    } else {
                        let value = *own
                            .next()
                            .ok_or(CardGraphError::Invalid("a tail's operation has no operand"))?;
                        let value_dims = dims(value)?;
                        // the list of these addresses is every seat's (the geometry buffer); the
                        // tensor a sum adds lies in the block, a seat's own
                        if !matches!(
                            plan.fused.arena.locations.get(value as usize),
                            Some(ValueLocation::Weight(_))
                        ) && !conv_tail_sums_a_tensor(
                            step.kernel,
                            *kind,
                            &value_dims,
                            &args.out_dims(),
                        ) {
                            return Err(CardGraphError::Invalid(
                                "a tail's operand is not a weight",
                            ));
                        }
                        Some((at(value)?, value_dims))
                    });
                }
                let borrowed: Vec<Option<(u64, &[u64])>> = operands
                    .iter()
                    .map(|operand| operand.as_ref().map(|(at, dims)| (*at, dims.as_slice())))
                    .collect();
                args.with_tail(step.kernel, geometry_address, tail, &borrowed)?
            };
            if args.out_dims().as_slice() != out_dims.as_slice() {
                return Err(CardGraphError::Invalid(
                    "a Conv's result is not its value's",
                ));
            }
            // the addresses of a tail's operands lie in the step's geometry slot
            let list = args.tail_list();
            if list.len() as u64 > step.geometry.1 {
                return Err(CardGraphError::Invalid(
                    "a tail's operands are past the step's slot",
                ));
            }
            (
                CardArgs::Conv(args),
                (!list.is_empty()).then_some(StepBlock::Bytes(list)),
            )
        }
        CardOp::Patches { shape } => {
            let args = patches_of(read(0)?, read(1)?, *shape)?;
            let [n, _, ho, wo] = args.out_dims();
            if out_dims.len() != 4 || [n, ho, wo] != [out_dims[0], out_dims[2], out_dims[3]] {
                return Err(CardGraphError::Invalid(
                    "a patch matrix is not its Conv's result's",
                ));
            }
            (CardArgs::Conv(args), None)
        }
        CardOp::PatchedConv { shape, relu, silu } => {
            let (x, w) = (read(0)?, read(1)?);
            let patches = patches_of(x, w, *shape)?.out_dims();
            let m = *dims(w)?
                .first()
                .ok_or(CardGraphError::Invalid("a Conv's weights"))?;
            let args = ConvArguments::new(
                step.kernel,
                dst,
                patches_address,
                at(w)?,
                match step.reads.get(2) {
                    Some(bias) => Some(at(*bias)?),
                    None => None,
                },
                *relu,
                &patches,
                &[m, patches[1], 1, 1],
                POINTWISE,
            )?;
            let args = match silu {
                Some(sigmoid_first) => args.with_silu(step.kernel, *sigmoid_first)?,
                None => args,
            };
            if args.out_dims().as_slice() != out_dims.as_slice() {
                return Err(CardGraphError::Invalid(
                    "a Conv's result is not its value's",
                ));
            }
            (CardArgs::Conv(args), None)
        }
        CardOp::Pool { shape } => {
            let x = read(0)?;
            let args = PoolArguments::new(dst, at(x)?, &dims(x)?, *shape)?;
            if args.out_dims().as_slice() != out_dims.as_slice() {
                return Err(CardGraphError::Invalid(
                    "a MaxPool's result is not its value's",
                ));
            }
            (CardArgs::Pool(args), None)
        }
        CardOp::Unary(operation) => {
            let x = read(0)?;
            if dims(x)? != out_dims {
                return Err(CardGraphError::Invalid(
                    "a unary's result is not its value's",
                ));
            }
            let args = UnaryArguments::new(dst, at(x)?, count(&out_dims), *operation)?;
            (CardArgs::Unary(args), None)
        }
        CardOp::Add { gather: None } => {
            let (a, b) = (read(0)?, read(1)?);
            gather(
                GatherGeometry::broadcast(&dims(a)?, &dims(b)?)?,
                [a, b],
                2,
                0,
            )?
        }
        CardOp::Add {
            gather: Some((position, scales)),
        } => {
            let small = read(*position)?;
            let other = read(1 - (*position).min(1))?;
            gather(
                GatherGeometry::resize_add(&dims(small)?, scales, &dims(other)?)?,
                [small, other],
                2,
                0,
            )?
        }
        CardOp::Resize { scales } => {
            let x = read(0)?;
            gather(GatherGeometry::resize(&dims(x)?, scales)?, [x, x], 1, 0)?
        }
        CardOp::ResizeLinear { scales } => {
            let x = read(0)?;
            let x_dims = dims(x)?;
            // the plane alone is interpolated: the batch and the channels are the value's
            let (&[n, c, h, w], &[.., sh, sw], &[out_n, out_c, rows, columns]) =
                (x_dims.as_slice(), scales.as_slice(), out_dims.as_slice())
            else {
                return Err(CardGraphError::Invalid("a linear Resize takes NCHW"));
            };
            if (n, c) != (out_n, out_c) {
                return Err(CardGraphError::Invalid(
                    "a linear Resize's result is not its value's planes",
                ));
            }
            let (Some(row_taps), Some(column_taps)) = (
                resize_linear_axis(h, rows, sh),
                resize_linear_axis(w, columns, sw),
            ) else {
                return Err(CardGraphError::Invalid("a linear Resize's scale"));
            };
            let block = resize_linear_block(w, &row_taps, &column_taps)?;
            let args =
                ResizeLinearArguments::new(dst, at(x)?, geometry_address, &x_dims, rows, columns)?;
            if block.len() as u64 != args.block_bytes() || args.block_bytes() > step.geometry.1 {
                return Err(CardGraphError::Invalid(
                    "a linear Resize's taps are not its slot's",
                ));
            }
            (CardArgs::ResizeLinear(args), Some(StepBlock::Bytes(block)))
        }
        CardOp::Mul => {
            let (a, b) = (read(0)?, read(1)?);
            gather(
                GatherGeometry::broadcast(&dims(a)?, &dims(b)?)?,
                [a, b],
                2,
                GRAPH_ADD_MUL,
            )?
        }
        CardOp::Sub | CardOp::Div => {
            let (a, b) = (read(0)?, read(1)?);
            gather(
                GatherGeometry::broadcast(&dims(a)?, &dims(b)?)?,
                [a, b],
                2,
                if step.op == CardOp::Sub {
                    GRAPH_ADD_SUB
                } else {
                    GRAPH_ADD_DIV
                },
            )?
        }
        CardOp::Slice { selection } => {
            let x = read(0)?;
            let x_dims = dims(x)?;
            let rank = i64::try_from(x_dims.len()).map_err(|_| CardGraphError::Invalid("rank"))?;
            let selection = selection
                .iter()
                .map(|&(axis, start, end, step)| {
                    let axis = if axis < 0 { axis + rank } else { axis };
                    usize::try_from(axis)
                        .ok()
                        .filter(|axis| *axis < x_dims.len())
                        .map(|axis| (axis, start, end, step))
                        .ok_or(CardGraphError::Invalid("a Slice axis"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            gather(GatherGeometry::slice(&x_dims, &selection)?, [x, x], 1, 0)?
        }
        CardOp::ConcatPart { axis, operand } => {
            let rank =
                i64::try_from(out_dims.len()).map_err(|_| CardGraphError::Invalid("rank"))?;
            let axis = usize::try_from(if *axis < 0 { axis + rank } else { *axis })
                .ok()
                .filter(|axis| *axis < out_dims.len())
                .ok_or(CardGraphError::Invalid("a Concat axis"))?;
            let mut before = 0_u64;
            for earlier in 0..*operand {
                before = dims(read(earlier)?)?
                    .get(axis)
                    .and_then(|extent| before.checked_add(*extent))
                    .ok_or(CardGraphError::Invalid("a Concat operand's extent"))?;
            }
            let x = read(*operand)?;
            let x_dims = dims(x)?;
            let (geometry, start) = GatherGeometry::concat_part(&x_dims, &out_dims, axis, before)?;
            if geometry.block_bytes() > step.geometry.1
                || geometry.count() != count(&x_dims)
                || geometry
                    .reach(0)
                    .is_none_or(|reach| reach >= count(&x_dims))
            {
                return Err(CardGraphError::Invalid(
                    "a Concat operand's block or count is not its slot's",
                ));
            }
            // `start` is an element of the result (checked by `concat_part`), so the byte offset
            // is inside the result's value.
            let dst = start
                .checked_mul(4)
                .and_then(|bytes| dst.checked_add(bytes))
                .ok_or(CardGraphError::Invalid("a Concat operand's place"))?;
            let args = GatherArguments::new(
                step.kernel,
                dst,
                [at(x)?, 0],
                geometry_address,
                &geometry,
                GRAPH_COPY_SCATTER,
            )?;
            (CardArgs::Gather(args), Some(StepBlock::Gather(geometry)))
        }
        CardOp::StridedView { axes, base } => {
            let x = read(0)?;
            gather(GatherGeometry::strided_view(axes, *base)?, [x, x], 1, 0)?
        }
        CardOp::ConcatInto {
            axis,
            operand,
            outer_axis,
            offset,
        } => {
            let mut before = 0_u64;
            for earlier in 0..*operand {
                before = dims(read(earlier)?)?
                    .get(*axis)
                    .and_then(|extent| before.checked_add(*extent))
                    .ok_or(CardGraphError::Invalid("a Concat operand's extent"))?;
            }
            let x = read(*operand)?;
            let x_dims = dims(x)?;
            let out_strides = row_major_strides(&out_dims);
            if out_dims.len() != outer_axis + 1 || axis >= outer_axis || x_dims.len() <= *outer_axis
            {
                return Err(CardGraphError::Invalid(
                    "a nested Concat operand is not its outer result's",
                ));
            }
            // the axes from `outer_axis` on are flattened into the outer result's last axis
            let mut destination = out_strides.clone();
            destination.truncate(*outer_axis);
            for axis_from in *outer_axis..x_dims.len() {
                destination.push(
                    x_dims[axis_from + 1..]
                        .iter()
                        .try_fold(out_strides[*outer_axis], |product, extent| {
                            product.checked_mul(*extent)
                        })
                        .ok_or(CardGraphError::Invalid("a nested Concat's stride"))?,
                );
            }
            let start = before
                .checked_mul(out_strides[*axis])
                .zip(offset.checked_mul(out_strides[*outer_axis]))
                .and_then(|(a, b)| a.checked_add(b))
                .ok_or(CardGraphError::Invalid("a nested Concat operand's place"))?;
            let geometry = GatherGeometry::scatter(&x_dims, &destination)?;
            if geometry.block_bytes() > step.geometry.1
                || geometry.count() != count(&x_dims)
                || geometry
                    .reach(1)
                    .and_then(|reach| reach.checked_add(start))
                    .is_none_or(|end| end >= count(&out_dims))
            {
                return Err(CardGraphError::Invalid(
                    "a nested Concat operand's block, count or place is not its slot's",
                ));
            }
            let dst = start
                .checked_mul(4)
                .and_then(|bytes| dst.checked_add(bytes))
                .ok_or(CardGraphError::Invalid("a nested Concat operand's place"))?;
            let args = GatherArguments::new(
                step.kernel,
                dst,
                [at(x)?, 0],
                geometry_address,
                &geometry,
                GRAPH_COPY_SCATTER,
            )?;
            (CardArgs::Gather(args), Some(StepBlock::Gather(geometry)))
        }
        CardOp::Transpose {
            perm,
            sigmoid: false,
        } if step.kernel == GraphKernel::TransposeTile => {
            let x = read(0)?;
            let x_dims = dims(x)?;
            let mut want = x_dims.clone();
            let n = want.len();
            if n >= 2 {
                want.swap(n - 2, n - 1);
            }
            if want != out_dims {
                return Err(CardGraphError::Invalid(
                    "a Transpose's result is not its value's",
                ));
            }
            let args = TransposeTileArguments::new(dst, at(x)?, &x_dims, perm)?;
            (CardArgs::TransposeTile(args), None)
        }
        CardOp::Transpose { perm, sigmoid } => {
            let x = read(0)?;
            gather(
                GatherGeometry::transpose(&dims(x)?, perm)?,
                [x, x],
                1,
                if *sigmoid { GRAPH_COPY_SIGMOID } else { 0 },
            )?
        }
        CardOp::Copy => {
            let x = read(0)?;
            if count(&dims(x)?) != count(&out_dims) {
                return Err(CardGraphError::Invalid(
                    "a copy's result is not its value's",
                ));
            }
            // an `int64` value (a pick's token) is two words an element to the copy
            let words = match program.dtypes.get(x as usize) {
                Some(&INT64) => 2,
                _ => 1,
            };
            gather(
                GatherGeometry::contiguous(count(&out_dims) * words)?,
                [x, x],
                1,
                0,
            )?
        }
        CardOp::BatchNorm { epsilon } => {
            let x = read(0)?;
            let x_dims = dims(x)?;
            if x_dims != out_dims || x_dims.len() < 2 {
                return Err(CardGraphError::Invalid(
                    "a BatchNormalization's result is not its value's",
                ));
            }
            // scale, bias, mean and var: each `[C]`, so every channel index the program forms
            // reads inside it.
            let mut sources = [at(x)?, 0, 0, 0, 0];
            for (k, source) in sources.iter_mut().enumerate().skip(1) {
                let parameter = read(k)?;
                if dims(parameter)? != [x_dims[1]] {
                    return Err(CardGraphError::Invalid(
                        "a BatchNormalization parameter is not [C]",
                    ));
                }
                *source = at(parameter)?;
            }
            let args = BatchNormArguments::new(dst, sources, &x_dims, *epsilon)?;
            (CardArgs::BatchNorm(args), None)
        }
        CardOp::GlobalAveragePool => {
            let x = read(0)?;
            let x_dims = dims(x)?;
            if x_dims.len() != 4 || out_dims != [x_dims[0], x_dims[1], 1, 1] {
                return Err(CardGraphError::Invalid(
                    "a GlobalAveragePool's result is not its value's",
                ));
            }
            let args = GlobalPoolArguments::new(dst, at(x)?, &x_dims)?;
            (CardArgs::GlobalPool(args), None)
        }
        CardOp::ConvTranspose { kernel } => {
            let (x, w) = (read(0)?, read(1)?);
            let bias = step.reads.get(2).copied();
            let x_dims = dims(x)?;
            let w_dims = dims(w)?;
            if let Some(bias) = bias
                && w_dims
                    .get(1)
                    .is_none_or(|m| dims(bias).ok().as_deref() != Some(&[*m][..]))
            {
                return Err(CardGraphError::Invalid("a ConvTranspose bias is not [M]"));
            }
            let args = ConvTransposeArguments::new(
                dst,
                at(x)?,
                at(w)?,
                match bias {
                    Some(bias) => Some(at(bias)?),
                    None => None,
                },
                &x_dims,
                &w_dims,
                *kernel,
            )?;
            if args.out_dims().as_slice() != out_dims.as_slice() {
                return Err(CardGraphError::Invalid(
                    "a ConvTranspose's result is not its value's",
                ));
            }
            (CardArgs::ConvTranspose(args), None)
        }
        CardOp::ReduceMean => {
            let x = read(0)?;
            let x_dims = dims(x)?;
            let (&n, outer) = x_dims
                .split_last()
                .ok_or(CardGraphError::Invalid("a ReduceMean of a scalar"))?;
            if out_dims.split_last().map(|(last, rest)| (*last, rest)) != Some((1, outer)) {
                return Err(CardGraphError::Invalid(
                    "a ReduceMean's result is not its value's",
                ));
            }
            let args = GlobalPoolArguments::rows(dst, at(x)?, count(outer), n)?;
            (CardArgs::GlobalPool(args), None)
        }
        CardOp::AveragePool { kernel, strides } => {
            let x = read(0)?;
            let args = PoolArguments::average(dst, at(x)?, &dims(x)?, *kernel, *strides)?;
            if args.out_dims().as_slice() != out_dims.as_slice() {
                return Err(CardGraphError::Invalid(
                    "an AveragePool's result is not its value's",
                ));
            }
            (CardArgs::Pool(args), None)
        }
        CardOp::Softmax => {
            let x = read(0)?;
            let x_dims = dims(x)?;
            if x_dims != out_dims {
                return Err(CardGraphError::Invalid(
                    "a Softmax's result is not its value's",
                ));
            }
            let args = SoftmaxArguments::new(dst, at(x)?, &x_dims)?;
            (CardArgs::Softmax(args), None)
        }
        CardOp::Transcend(operation) => {
            let x = read(0)?;
            if dims(x)? != out_dims {
                return Err(CardGraphError::Invalid(
                    "a transcendental's result is not its value's",
                ));
            }
            let args = TranscendArguments::new(dst, at(x)?, count(&out_dims), *operation)?;
            (CardArgs::Transcend(args), None)
        }
        CardOp::PRelu | CardOp::Equal => {
            let (a, b) = (read(0)?, read(1)?);
            gather(
                GatherGeometry::broadcast(&dims(a)?, &dims(b)?)?,
                [a, b],
                2,
                if step.op == CardOp::PRelu {
                    GRAPH_ADD_PRELU
                } else {
                    GRAPH_ADD_EQUAL
                },
            )?
        }
        CardOp::Where => {
            let (c, x, y) = (read(0)?, read(1)?, read(2)?);
            let geometry = GatherGeometry::broadcast3(&dims(c)?, &dims(x)?, &dims(y)?)?;
            if geometry.count() != count(&out_dims) || geometry.block_bytes() > step.geometry.1 {
                return Err(CardGraphError::Invalid(
                    "a Where's count or block is not its slot's",
                ));
            }
            let mut sources = [0_u64; 3];
            for (operand, value) in [c, x, y].into_iter().enumerate() {
                let elements = count(&dims(value)?);
                if geometry
                    .reach(operand)
                    .is_none_or(|reach| reach >= elements)
                {
                    return Err(CardGraphError::Invalid("a gather reaches past its operand"));
                }
                sources[operand] = at(value)?;
            }
            let args = GatherArguments::where_select(dst, sources, geometry_address, &geometry)?;
            (CardArgs::Gather(args), Some(StepBlock::Gather(geometry)))
        }
        CardOp::Expand => {
            let x = read(0)?;
            gather(GatherGeometry::expand(&dims(x)?, &out_dims)?, [x, x], 1, 0)?
        }
        CardOp::Tile => {
            let x = read(0)?;
            gather(GatherGeometry::tile(&dims(x)?, &out_dims)?, [x, x], 1, 0)?
        }
        CardOp::Pad {
            before,
            edge,
            value,
        } => {
            let x = read(0)?;
            let x_dims = dims(x)?;
            let geometry = GatherGeometry::pad(&x_dims, before, &out_dims, *edge)?;
            if geometry.count() != count(&out_dims)
                || geometry.block_bytes() > step.geometry.1
                || geometry
                    .reach(0)
                    .is_none_or(|reach| reach >= count(&x_dims))
            {
                return Err(CardGraphError::Invalid(
                    "a Pad's count, block or reach is not its slot's",
                ));
            }
            let args = if *edge {
                GatherArguments::new(
                    step.kernel,
                    dst,
                    [at(x)?, 0],
                    geometry_address,
                    &geometry,
                    0,
                )?
            } else {
                GatherArguments::pad_constant(dst, at(x)?, geometry_address, &geometry, *value)?
            };
            (CardArgs::Gather(args), Some(StepBlock::Gather(geometry)))
        }
        CardOp::Fill { value } => {
            let args = UnaryArguments::new(
                dst,
                dst,
                count(&out_dims),
                UnaryOperation::Fill { value: *value },
            )?;
            (CardArgs::Unary(args), None)
        }
        CardOp::ConstantList { values } => {
            let geometry = GatherGeometry::constant_list(values)?;
            let source = geometry
                .payload_offset()
                .and_then(|offset| geometry_address.checked_add(offset))
                .ok_or(CardGraphError::Invalid("a constant list's place"))?;
            if geometry.count() != count(&out_dims) || geometry.block_bytes() > step.geometry.1 {
                return Err(CardGraphError::Invalid(
                    "a constant list's count or block is not its slot's",
                ));
            }
            let args = GatherArguments::new(
                step.kernel,
                dst,
                [source, 0],
                geometry_address,
                &geometry,
                0,
            )?;
            (CardArgs::Gather(args), Some(StepBlock::Gather(geometry)))
        }
        CardOp::Embedding => {
            let (table, ids) = (read(0)?, read(1)?);
            let table_dims = dims(table)?;
            let [rows, row] = table_dims.as_slice() else {
                return Err(CardGraphError::Unsupported(
                    "an embedding table of a rank other than two",
                ));
            };
            let id_count = count(&dims(ids)?);
            if id_count.checked_mul(*row) != Some(count(&out_dims)) {
                return Err(CardGraphError::Invalid(
                    "an embedding's result is not its value's",
                ));
            }
            let args = EmbeddingArguments::new(dst, at(table)?, at(ids)?, id_count, *rows, *row)?;
            (CardArgs::Embedding(args), None)
        }
        CardOp::ReduceSum => {
            let x = read(0)?;
            let x_dims = dims(x)?;
            let (&n, outer) = x_dims
                .split_last()
                .ok_or(CardGraphError::Invalid("a ReduceSum of a scalar"))?;
            if out_dims.split_last().map(|(last, rest)| (*last, rest)) != Some((1, outer)) {
                return Err(CardGraphError::Invalid(
                    "a ReduceSum's result is not its value's",
                ));
            }
            let args = GlobalPoolArguments::sums(dst, at(x)?, count(outer), n)?;
            (CardArgs::GlobalPool(args), None)
        }
        CardOp::Pick(pick) => {
            let x = read(0)?;
            let x_dims = dims(x)?;
            let (_, outer) = x_dims
                .split_last()
                .ok_or(CardGraphError::Invalid("a pick of a scalar"))?;
            if out_dims.split_last().map(|(last, rest)| (*last, rest)) != Some((1, outer)) {
                return Err(CardGraphError::Invalid(
                    "a pick's result is not its value's",
                ));
            }
            let args = RowPickArguments::new(dst, at(x)?, &x_dims, *pick)?;
            (CardArgs::RowPick(args), None)
        }
        CardOp::LayerNorm { epsilon } => {
            let (x, scale) = (read(0)?, read(1)?);
            let x_dims = dims(x)?;
            let n = *x_dims
                .last()
                .ok_or(CardGraphError::Invalid("a LayerNormalization of a scalar"))?;
            if x_dims != out_dims {
                return Err(CardGraphError::Invalid(
                    "a LayerNormalization's result is not its value's",
                ));
            }
            // scale and bias: `[n]` each, so every column the program forms reads inside them
            let parameter = |value: u32| -> Result<u64, CardGraphError> {
                if count(&dims(value)?) != n {
                    return Err(CardGraphError::Unsupported(
                        "a LayerNormalization parameter that is not the last axis",
                    ));
                }
                at(value)
            };
            let bias = match step.reads.get(2) {
                Some(bias) => Some(parameter(*bias)?),
                None => None,
            };
            let args =
                LayerNormArguments::new(dst, at(x)?, parameter(scale)?, bias, &x_dims, *epsilon)?;
            (CardArgs::LayerNorm(args), None)
        }
        CardOp::MatMul if step.kernel == GraphKernel::ConvPointwiseTile => {
            let (a, b) = (read(0)?, read(1)?);
            let (a_dims, b_dims) = (dims(a)?, dims(b)?);
            let args = ConvArguments::matmul_tile(dst, at(a)?, at(b)?, &a_dims, &b_dims)?;
            // the result's elements are the MatMul's own, `[batch, M, N]` row-major
            let shape = MatMulArguments::new(0, 0, 0, &a_dims, &b_dims)?;
            if shape.out_dims() != out_dims || count(&args.out_dims()) != count(&out_dims) {
                return Err(CardGraphError::Invalid(
                    "a MatMul's result is not its value's",
                ));
            }
            (CardArgs::Conv(args), None)
        }
        CardOp::MatMul => {
            let (a, b) = (read(0)?, read(1)?);
            let args = MatMulArguments::new(dst, at(a)?, at(b)?, &dims(a)?, &dims(b)?)?;
            if args.out_dims() != out_dims {
                return Err(CardGraphError::Invalid(
                    "a MatMul's result is not its value's",
                ));
            }
            (CardArgs::MatMul(args), None)
        }
    };
    if args.workgroups() == 0 || args.workgroups().checked_mul(GRAPH_THREADS).is_none() {
        return Err(CardGraphError::Unsupported(
            "a grid past the dispatch packet's 32-bit size",
        ));
    }
    Ok((args, geometry))
}

// ---- the state ---------------------------------------------------------------------------------

/// **One graph executor of a card and a security context** (the ADR-0039 amendment of 2026-11-02):
/// the AQL queue, its completion signal and the code buffer of the graph programs, shared by every
/// graph load of one [`QueueKey`] and taken out by one run at a time. Dropped with its last holder:
/// the queue's recorded destroy first (field order), then the code buffer parks with the card's
/// retention owner, which retires it only while the card is quiescent (ADR-0032), so no dispatch in
/// flight ever loses its code.
pub(crate) struct CardExecutor {
    queue: NativeQueue,
    signal: CompletionSignal,
    _code: MemoryBuffer,
    descriptors: [u64; GraphKernel::COUNT],
    /// The card's context, whose retention owner [`CardExecutor::retire`] reads.
    context: NativeContext,
    /// **The controls' fault hook** (never a GPU fault): the next batch on this executor is
    /// committed and its real completion wait reads the signal as still live under a zero deadline,
    /// so the run fails whether or not the batch has already finished and the queue's use record is
    /// left `WaitFailed` — the production road of a run whose completion was not proven, on this
    /// executor alone.
    #[cfg(test)]
    fail_next_wait: bool,
}

impl CardExecutor {
    /// **Drops the executor and answers whether its queue is proven destroyed** (review finding C):
    /// the queue's destroy is recorded before its buffers and the code buffer park (field order), and
    /// a destroy that did not return zero freezes the card's retention owner. So `true` — the owner's
    /// frozen-queue count did not move across the drop — means the queue no longer exists and every
    /// buffer a batch on it could address is parked, retired only by a quiescent drain. A freeze by
    /// another queue of the card at the same moment answers `false` too, which only keeps a charge.
    fn retire(self) -> bool {
        let context = self.context.clone();
        let before = context.retention_report().frozen_queues();
        drop(self);
        context.retention_report().frozen_queues() == before
    }
}

/// What a sealed load runs on: its buffers, and which binding and seat its geometry and argument
/// block currently hold. Taken out of the record by a run.
pub(crate) struct CardRun {
    staging: MemoryBuffer,
    geometry: Option<MemoryBuffer>,
    arenas: Vec<MemoryBuffer>,
    /// The binding the geometry buffer holds, and each dispatch's workgroups under it.
    geometry_for: Option<Symbols>,
    workgroups: Vec<u32>,
    /// Per seat, the binding its argument block holds.
    prepared: Vec<Option<Symbols>>,
    /// Per seat, the dispatches that bring its inputs onto the card, in port order: a strided copy a port, or a port
    /// of bytes' lookups; each one's program, workgroups and kernel-argument address in the seat's buffer.
    copies: Vec<Vec<(GraphKernel, u32, u64)>>,
    /// Per folded port of bytes, its table's bytes ([`byte_table`]), computed from the weights when the load is sealed.
    byte_tables: Vec<Vec<u8>>,
}

/// One graph load, from `begin_graph_load` to the release of both its handles.
pub(crate) struct CardGraphLoad {
    device: u64,
    /// The `gpu_id` of the card the load lives on, whose graph class account holds its charges.
    card: u32,
    /// The card's graph executor this load holds, in [`CardGraphs::queues`], from its begin to its
    /// abort or the release of its workspace.
    queue: u64,
    security: SecurityEnvelope,
    incarnation: u64,
    workspace: u64,
    model: Option<u64>,
    program: Arc<GraphProgram>,
    plan: Arc<CardPlan>,
    seats: u32,
    max_requests: u32,
    /// The answered `arena_bytes_per_seat`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the answer the load made, which control C8 reads back"
        )
    )]
    answered_arena: u64,
    /// The graph-class charge freed with the workspace (everything but the span and the card's
    /// executor, each charged once, on its [`CardSpan`] and its [`CardQueues`] slot).
    workspace_charge: u64,
    ledger: LeafLedger,
    /// The weights span this load holds a reference on, in [`CardGraphs::spans`] (none for a graph
    /// with no weights, and none once the model is released).
    span: Option<u64>,
    /// The granule charge of a span not taken at the begin because a live graph of this device
    /// holds an equal one (ABI 39): taken at the first chunk unless the load shares; zero otherwise.
    deferred_span: u64,
    /// The manifest's span root hash: what `share_graph_weights` compares (ABI 39).
    root: Option<ContentHash>,
    /// Whether a chunk was written (a load that wrote may not share).
    written: bool,
    /// Whether the load reads another load's span (ABI 39): its leaves count as verified.
    shared: bool,
    sealed: bool,
    run: Option<CardRun>,
    /// The seat whose run holds `run`.
    running: Option<u32>,
    /// A request's completion was not proven: the run state is kept and the charge never refunded.
    fenced: bool,
    model_released: bool,
    workspace_released: bool,
}

// SAFETY: the argument `unsafe impl Send for SharedAllocation` makes in `executor.rs`, restated for
// a graph load's buffers and queue: a mapped KFD allocation, a KFD queue, their handles and the file
// descriptors behind them belong to the process and not to the thread that made them, and dropping
// one parks it with the card's retention owner, which retires it on any thread (ADR-0032). A load
// lives inside `AmdBackend`, reachable only through the mutex in `executor::backend`; a run takes
// its `CardRun` out and uses it on the calling thread alone, and gives it back under the same mutex.
unsafe impl Send for CardGraphLoad {}
// SAFETY: as for `CardGraphLoad`: a `CardRun` is owned by one load record or one run at a time.
unsafe impl Send for CardRun {}
// SAFETY: as for `CardGraphLoad`: the executor's queue, signal and code buffer belong to the
// process; the executor lives in `CardGraphs::queues` under the backend mutex, and one run at a
// time takes it out and uses it on its own thread alone, giving it back under the same mutex.
unsafe impl Send for CardExecutor {}
// SAFETY: as for `CardGraphLoad`: a span's buffer is a mapped KFD allocation that belongs to the
// process; it lives in `CardGraphs` under the backend mutex, and a run reads only its address.
unsafe impl Send for CardSpan {}

/// One weights span on the card, held by one or more loads of one graph file (ABI 39).
struct CardSpan {
    buffer: MemoryBuffer,
    /// The `gpu_id` of the card it is on, whose graph class account its charge is.
    card: u32,
    /// The graph-class bytes charged for it, at the card's granule; refunded with its last holder.
    charge: u64,
    holders: u32,
    /// A fenced holder gave it back: a kernel may still read it, so its charge is never refunded.
    fenced: bool,
}

/// Every graph load of the backend, under its lock.
#[derive(Default)]
pub(crate) struct CardGraphs {
    loads: BTreeMap<u64, CardGraphLoad>,
    /// The weights spans, by a number of their own (ABI 39).
    spans: BTreeMap<u64, CardSpan>,
    next_span: u64,
    /// Model handle raw → load raw.
    models: BTreeMap<u64, u64>,
    /// Workspace handle raw → load raw.
    workspaces: BTreeMap<u64, u64>,
    /// **Each card's graph class account** (ADR-0069 step 2a), by `gpu_id`: an account
    /// `Graph { cap: AMD_GRAPH_ACCOUNT_UNCAPPED }` of the card's one ledger
    /// ([`NativeContext::device_ledger`]), opened at the card's first graph load, holding the
    /// card's graph loads' device bytes, granule-charged. It was one count over every card.
    accounts: BTreeMap<u32, tenta_cache::device_ledger::Account>,
    /// Pinned staging bytes allocated for graph loads now (control C35).
    staging_allocated: u64,
    /// Every card's graph executor (the ADR-0039 amendment of 2026-11-02).
    queues: CardQueues<CardExecutor>,
}

/// The class's figures, read by the controls (C9, C10, C35).
#[cfg(test)]
impl CardGraphs {
    /// The graph class's device bytes held now, over every card.
    #[must_use]
    pub(crate) fn charged(&self) -> u64 {
        self.accounts
            .values()
            .map(tenta_cache::device_ledger::Account::own_mapped)
            .sum()
    }

    /// The graph class's device bytes card `card` (its `gpu_id`) holds now.
    #[must_use]
    pub(crate) fn charged_on(&self, card: u32) -> u64 {
        self.accounts
            .get(&card)
            .map_or(0, tenta_cache::device_ledger::Account::own_mapped)
    }

    /// Pinned staging bytes the graph loads hold now.
    #[must_use]
    pub(crate) const fn staging_allocated(&self) -> u64 {
        self.staging_allocated
    }

    /// Code buffers the graph loads hold now: one a card's executor (control C10).
    #[must_use]
    pub(crate) fn code_buffers(&self) -> u64 {
        self.queues.executors() as u64
    }

    /// Weights spans on the card now (ABI 39).
    #[must_use]
    pub(crate) fn spans(&self) -> usize {
        self.spans.len()
    }

    /// The charges of the weights spans on the card now.
    #[must_use]
    pub(crate) fn span_charges(&self) -> u64 {
        self.spans.values().map(|span| span.charge).sum()
    }

    /// The charge of the weights span seat `seat`'s load holds (zero for none).
    #[must_use]
    pub(crate) fn span_charge_of(&self, seat: &SeatContextRepr) -> u64 {
        self.workspaces
            .get(&seat.workspace.0.raw)
            .and_then(|raw| self.loads.get(raw))
            .and_then(|record| record.span)
            .and_then(|span| self.spans.get(&span))
            .map_or(0, |span| span.charge)
    }

    /// Every time a run waited for its executor in this backend (the shared-queue controls).
    #[must_use]
    pub(crate) const fn queue_waits(&self) -> u64 {
        self.queues.waits()
    }

    /// The runs waiting now for the executor seat `seat`'s load holds.
    #[must_use]
    pub(crate) fn queue_waiters(&self, seat: &SeatContextRepr) -> usize {
        self.workspaces
            .get(&seat.workspace.0.raw)
            .and_then(|raw| self.loads.get(raw))
            .map_or(0, |record| self.queues.waiters(record.queue))
    }

    /// Whether the executor seat `seat`'s load holds is out with a run now.
    #[must_use]
    pub(crate) fn queue_out(&self, seat: &SeatContextRepr) -> bool {
        self.workspaces
            .get(&seat.workspace.0.raw)
            .and_then(|raw| self.loads.get(raw))
            .is_some_and(|record| self.queues.is_out(record.queue))
    }
}

impl CardGraphs {
    /// **Card `card`'s graph class account**, opened on `ledger` (the card's one ledger) at its first
    /// use: every graph load on the card charges it, with no cap of its own.
    fn class_account(
        &mut self,
        card: u32,
        ledger: &tenta_cache::device_ledger::DeviceLedger,
    ) -> &tenta_cache::device_ledger::Account {
        self.accounts.entry(card).or_insert_with(|| {
            match ledger.open(
                tenta_cache::device_ledger::OwnerKey::UNNAMED,
                tenta_cache::device_ledger::AccountClass::Graph {
                    cap: AMD_GRAPH_ACCOUNT_UNCAPPED,
                },
                DEVICE_ALLOCATION_GRANULE_BYTES,
            ) {
                Ok(account) => account,
                // only a pool account names a `P` to mismatch
                Err(mismatch) => unreachable!("{mismatch}"),
            }
        })
    }

    /// **Asks card `card`'s graph class for `bytes`** (granule-charged), before anything of them
    /// is allocated: `BUSY` where the class's cap does not hold them beside the card's other loads.
    fn ask_class(
        &mut self,
        card: u32,
        ledger: &tenta_cache::device_ledger::DeviceLedger,
        bytes: u64,
    ) -> Result<tenta_cache::one_budget::Grant, CardGraphError> {
        self.class_account(card, ledger)
            .request(bytes)
            .map_err(|_| CardGraphError::Busy("the graph class is held by other loads"))
    }

    /// **Asks card `card`'s graph class for `bytes`** where its account is open already (a load's
    /// begin opened it); `BUSY` where the cap does not hold them, or where no load of the card ever
    /// opened it.
    fn ask_open_class(
        &self,
        card: u32,
        bytes: u64,
    ) -> Result<tenta_cache::one_budget::Grant, CardGraphError> {
        let busy = CardGraphError::Busy("the graph class is held by other loads");
        self.accounts
            .get(&card)
            .ok_or(busy.clone())?
            .request(bytes)
            .map_err(|_| busy)
    }

    /// The grant was allocated: card `card`'s class holds it.
    fn hold_class(&self, card: u32, grant: tenta_cache::one_budget::Grant) {
        if let Some(account) = self.accounts.get(&card) {
            account.mapped(grant);
        }
    }

    /// Nothing of the grant was allocated: it goes back.
    fn cancel_class(&self, card: u32, grant: tenta_cache::one_budget::Grant) {
        if let Some(account) = self.accounts.get(&card) {
            account.cancelled(grant);
        }
    }

    /// Gives `bytes` of card `card`'s graph class back (at most what it holds).
    fn refund(&self, card: u32, bytes: u64) {
        if let Some(account) = self.accounts.get(&card)
            && bytes > 0
        {
            account.unmapped(bytes.min(account.own_mapped()));
        }
    }

    /// Registers a span one load allocated on card `card`, with that load its one holder.
    fn add_span(&mut self, buffer: MemoryBuffer, card: u32, charge: u64) -> u64 {
        self.next_span += 1;
        let id = self.next_span;
        self.spans.insert(
            id,
            CardSpan {
                buffer,
                card,
                charge,
                holders: 1,
                fenced: false,
            },
        );
        id
    }

    /// Gives one reference on a span back. The span is freed with its last holder, in any order,
    /// and its charge refunded then, unless a fenced holder gave it back (a request of it did not
    /// complete, so a kernel may still read the span): that charge stays, as it did before sharing.
    fn release_span(&mut self, id: u64, fenced: bool) {
        let last = match self.spans.get_mut(&id) {
            Some(span) => {
                span.fenced |= fenced;
                span.holders = span.holders.saturating_sub(1);
                span.holders == 0
            }
            None => false,
        };
        if last && let Some(span) = self.spans.remove(&id) {
            if !span.fenced {
                self.refund(span.card, span.charge);
            }
            drop(span.buffer);
        }
    }

    /// A holder of executor `id` goes; a `fenced` holder leaves its own run-state charge `kept` with
    /// the executor (finding C). With the last holder the executor is dropped ([`Self::settle`]).
    fn leave_queue(&mut self, id: u64, fenced: bool, kept: u64) {
        let left = self.queues.leave(id, fenced, kept);
        self.settle(left);
    }

    /// A run gives executor `id` back ([`CardQueues::give_back`]), and what that gave back is
    /// settled on the executor's card.
    fn give_back_queue(&mut self, id: u64, executor: Option<CardExecutor>, faulted: bool) {
        let left = self.queues.give_back(id, executor, faulted);
        self.settle(left);
    }

    /// **What a slot that went gives back** (review finding C): an unfenced slot's charge at once; a
    /// fenced slot's charge, with the run-state charges its fenced loads left it, only when dropping
    /// its executor proved the queue destroyed ([`CardExecutor::retire`]) — every buffer a batch on it
    /// could still address is then parked with the retention owner, which keeps them (and their
    /// ledger charge) until a quiescent drain. A fenced slot without an executor to drop, or whose
    /// destroy froze the card, keeps its charge for the life of the process, as before.
    /// The bytes go back to the card the slot served ([`Left::card`]).
    ///
    /// [`Left::card`]: crate::plugin::graph_queue::Left
    fn settle(&mut self, left: crate::plugin::graph_queue::Left<CardExecutor>) {
        let proven = left.dropped.is_some_and(CardExecutor::retire);
        if let Some(card) = left.card {
            self.refund(card, left.refund);
            if proven {
                self.refund(card, left.withheld);
            }
        }
    }

    /// The device address of a span, zero for none.
    fn span_va(&self, span: Option<u64>) -> u64 {
        span.and_then(|id| self.spans.get(&id))
            .map_or(0, |span| span.buffer.va())
    }

    /// Whether any graph load of `device` is still held.
    #[must_use]
    pub(crate) fn device_holds_loads(&self, device: u64) -> bool {
        self.loads.values().any(|load| load.device == device)
    }

    /// The raw device handle a graph load belongs to, if `load` is one.
    #[must_use]
    pub(crate) fn device_of_load(&self, load: ModelLoadHandle) -> Option<u64> {
        self.loads.get(&load.0.raw).map(|held| held.device)
    }

    /// The raw device handle a graph model belongs to, if `model` (a raw) is one.
    #[must_use]
    pub(crate) fn device_of_model(&self, model: u64) -> Option<u64> {
        let load = self.models.get(&model)?;
        self.loads.get(load).map(|held| held.device)
    }

    /// The raw device handle a graph workspace belongs to, if `workspace` (a raw) is one.
    #[must_use]
    pub(crate) fn device_of_workspace(&self, workspace: u64) -> Option<u64> {
        let load = self.workspaces.get(&workspace)?;
        self.loads.get(load).map(|held| held.device)
    }

    /// Whether `load` is a graph load handle of this backend.
    #[must_use]
    pub(crate) fn is_load(&self, load: ModelLoadHandle) -> bool {
        self.loads.contains_key(&load.0.raw)
    }

    /// Whether `model` is a graph model handle of this backend.
    #[must_use]
    pub(crate) fn is_model(&self, model: ModelHandle) -> bool {
        self.models.contains_key(&model.0.raw)
    }

    /// Whether `workspace` is a graph workspace handle of this backend.
    #[must_use]
    pub(crate) fn is_workspace(&self, workspace: WorkspaceHandle) -> bool {
        self.workspaces.contains_key(&workspace.0.raw)
    }
}

fn own_device(
    backend: &AmdBackend,
    device: DeviceHandle,
    context: &ModelLoadContextRepr,
) -> Result<u64, CardGraphError> {
    let (raw, security) = backend
        .graph_device(device)
        .map_err(|refusal| CardGraphError::backend(&refusal))?;
    if security != context.security || context.device_incarnation != device.generation() {
        return Err(CardGraphError::Denied);
    }
    Ok(raw)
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

/// Per weight value, its byte offset in the span, from the manifest tensor its binding names.
fn weight_offsets(
    head: &tenta_execution_artifact::OnnxGraphHead,
    manifest: &ExecutionManifest,
) -> Result<Vec<u64>, CardGraphError> {
    let mut offsets = vec![0_u64; usize::try_from(head.weight_count).unwrap_or(0)];
    for binding in &head.bindings {
        let weight = binding
            .value
            .checked_sub(head.input_count)
            .and_then(|w| usize::try_from(w).ok())
            .ok_or(CardGraphError::Invalid("binding"))?;
        let tensor = usize::try_from(binding.tensor)
            .ok()
            .and_then(|t| manifest.tensors.get(t))
            .ok_or(CardGraphError::Invalid("binding"))?;
        *offsets
            .get_mut(weight)
            .ok_or(CardGraphError::Invalid("binding"))? = tensor.offset;
    }
    Ok(offsets)
}

/// **The device bytes one load is charged** (packet §8 rule 1), each allocation at the card's
/// granule: `(span, per-load, one seat's device buffer)`. The per-load part is the geometry buffer;
/// the card's executor is charged apart, once a card ([`executor_bytes`]).
fn device_parts(plan: &CardPlan, span: u64) -> Option<(u64, u64, u64)> {
    let geometry = if plan.geometry_bytes == 0 {
        0
    } else {
        granule(page(plan.geometry_bytes)?)?
    };
    let span = if span == 0 { 0 } else { granule(span)? };
    Some((span, geometry, granule(plan.seat_device_bytes)?))
}

/// **The device bytes of a card's graph executor**, each allocation at the card's granule: the
/// code buffer and the queue's EOP and context-save areas (the card reports `cwsr_size`). Charged
/// once a card, by the load that finds the card without a live executor.
fn executor_bytes(cwsr_size: u32) -> Option<u64> {
    let [eop, cwsr] = crate::queue::device_buffer_bytes(cwsr_size);
    granule(GRAPH_CODE_BYTES)?
        .checked_add(granule(eop)?)?
        .checked_add(granule(cwsr)?)
}

/// **The answered `arena_bytes_per_seat`**: one seat's granule-charged arena plus its share of the
/// per-load device bytes, granule-rounded, so `seats × answer` is at least the arenas and the
/// per-load part together, and equal at one seat (PM decision (3)).
fn answered_arena(per_load: u64, arena: u64, seats: u32) -> Option<u64> {
    arena.checked_add(granule(per_load.div_ceil(u64::from(seats.max(1))))?)
}

/// [`answered_arena`] for a plan whose seat buffer is `seat` bytes and whose geometry is `geometry`
/// bytes, the card reporting `cwsr_size`; `pays_executor` for the load that finds the card without
/// a graph executor.
#[cfg(test)]
pub(crate) fn answered_arena_for_a_test(
    seat: u64,
    geometry: u64,
    cwsr_size: u32,
    seats: u32,
    pays_executor: bool,
) -> Option<u64> {
    let executor = if pays_executor {
        executor_bytes(cwsr_size)?
    } else {
        0
    };
    let per_load = granule(page(geometry)?)?.checked_add(executor)?;
    answered_arena(per_load, granule(seat)?, seats)
}

/// `begin_graph_load` (ADR-0045; the CPU's contract 6.2 steps, then this backend's memory).
#[allow(clippy::too_many_arguments)]
///
/// # Errors
/// The first step that refuses.
pub(crate) fn begin(
    backend: &mut AmdBackend,
    device: DeviceHandle,
    context: &ModelLoadContextRepr,
    artifact_hash: &ContentHashRepr,
    artifact_bytes: &[u8],
    load: &GraphLoadRepr,
    inputs: &[GraphPortRepr],
    outputs: &[GraphPortRepr],
) -> Result<GraphLoadAnswerRepr, CardGraphError> {
    backend
        .graph_admit(GroupFunction::BeginGraphLoad)
        .map_err(|refusal| CardGraphError::backend(&refusal))?;
    context
        .admit(GroupFunction::BeginGraphLoad)
        .map_err(|_| CardGraphError::Invalid("ModelLoadContextRepr"))?;
    let device_raw = own_device(backend, device, context)?;
    // 1. Sizes, reserved words, ranges.
    if load.struct_size != std::mem::size_of::<GraphLoadRepr>()
        || load.reserved != 0
        || !(1..=GRAPH_MAX_SEATS).contains(&load.seats)
        || !(1..=GRAPH_MAX_REQUESTS).contains(&load.max_requests)
        || inputs.iter().chain(outputs).any(|port| {
            port.struct_size != std::mem::size_of::<GraphPortRepr>() || port.reserved != 0
        })
    {
        return Err(CardGraphError::Invalid("graph load"));
    }
    // 2. The profile, of either version this backend loads.
    let version =
        graph_profile_version(&load.profile).ok_or(CardGraphError::Unsupported("profile"))?;
    let (descriptor, own) = profile_of(version)?;
    // 3. The artifact's identity and the snapshot, recomputed here.
    let identity = hash_repr(
        &onnx_graph_identity(artifact_bytes).map_err(|_| CardGraphError::Invalid("identity"))?,
    )?;
    if *artifact_hash != identity
        || load.source_artifact_hash != identity
        || load.source_artifact_length != artifact_bytes.len() as u64
    {
        return Err(CardGraphError::Invalid("artifact identity"));
    }
    let signature = graph_signature_hash(inputs, outputs);
    if signature != load.signature_hash
        || graph_snapshot_hash(&identity, load.source_artifact_length, &own, &signature)
            != load.snapshot_hash
    {
        return Err(CardGraphError::Invalid("snapshot"));
    }
    // 4. The parse (the S2 mapping: any parse refusal is INVALID).
    let (head, _) =
        decode_onnx_graph_head(artifact_bytes, &descriptor, &OnnxGraphParseLimits::FIXED)
            .map_err(|_| CardGraphError::Invalid("parse"))?;
    // 5. The received ports are the head's ports.
    let head_inputs: Vec<GraphPortRepr> = head.inputs.iter().map(port_repr).collect();
    let head_outputs: Vec<GraphPortRepr> =
        head.outputs.iter().map(|(row, _)| port_repr(row)).collect();
    if hash_repr(&head.signature)? != signature
        || graph_signature_hash(&head_inputs, &head_outputs) != signature
    {
        return Err(CardGraphError::Invalid("signature"));
    }
    // 6. Admission with the host's own table (PM decision (5)), 7. the plan of what this backend
    // runs: the fused program and its own arena (erratum E6-1).
    let admitted = admit(
        version,
        &head,
        &backend_realizations(AMD_QUEUE_BACKEND_ID),
        load.max_requests,
    )
    .map_err(CardGraphError::Admission)?;
    let manifest = ExecutionManifest::decode(&head.manifest)
        .map_err(|_| CardGraphError::Invalid("manifest"))?;
    let ledger =
        LeafLedger::of_span(&manifest, 0).map_err(|_| CardGraphError::Invalid("manifest"))?;
    let root = manifest
        .spans
        .iter()
        .find(|span| span.ordinal == 0)
        .map(|span| span.hash.clone());
    let offsets = weight_offsets(&head, &manifest)?;
    // a port of bytes folds into its table; the folded program is the one this load runs
    let (program, plan) = card_plan_of(&admitted, offsets, load.seats, fused_variant())?;
    // 8. Memory, charged before it is taken.
    let span = ledger.span_length();
    let card = backend
        .graph_context()
        .map_err(|refusal| CardGraphError::backend(&refusal))?;
    backend
        .graph_admit_card(device_raw, &card)
        .map_err(|refusal| CardGraphError::backend(&refusal))?;
    let never = CardGraphError::Unsupported("the graph class can never hold this load");
    let (span_charge, per_load, arena_charge) = device_parts(&plan, span).ok_or(never.clone())?;
    let executor_charge = executor_bytes(card.profile().cwsr_size).ok_or(never.clone())?;
    // **The executor is charged once a card and security context** (the ADR-0039 amendment of
    // 2026-11-02, review finding A): by this load when its key has no live one, and by nobody when
    // it joins one. Another context's loads on this card run on, and are charged for, their own.
    let queue_key = QueueKey {
        card: card.gpu_id(),
        security_context: context.security.security_context,
        tenant: context.security.tenant,
        incarnation: context.device_incarnation,
    };
    let executor_due = backend
        .graphs()
        .queues
        .join_cost(queue_key, executor_charge);
    let answered = per_load
        .checked_add(executor_due)
        .and_then(|beside| answered_arena(beside, arena_charge, load.seats))
        .ok_or(never.clone())?;
    let workspace_charge = arena_charge
        .checked_mul(u64::from(load.seats))
        .and_then(|arenas| arenas.checked_add(per_load))
        .ok_or(never.clone())?;
    let whole = span_charge
        .checked_add(workspace_charge)
        .ok_or(never.clone())?;
    // **A span a live graph of this device already holds is not taken at the begin** (ABI 39): a
    // load whose manifest span root hash is that of a sealed, live graph of the same device and
    // envelope is the one `share_graph_weights` will be asked about, so its span is charged and
    // allocated only if it writes a chunk instead ([`write_chunk`]). Charging it here would ask
    // the class for a span the load never holds: the Supertonic batch-2 estimator variants, begun
    // beside the three buckets, were refused `BUSY` under the 1 GiB cap for exactly that.
    let deferred = span > 0
        && root.is_some()
        && backend.graphs().loads.values().any(|other| {
            other.device == device_raw
                && other.security == context.security
                && other.incarnation == context.device_incarnation
                && other.sealed
                && !other.model_released
                && !other.fenced
                && other.span.is_some()
                && other.root == root
        });
    let (demand, deferred_span) = if deferred {
        (workspace_charge, span_charge)
    } else {
        (whole, 0)
    };
    let demand = demand.checked_add(executor_due).ok_or(never)?;
    // **the card's graph class holds the demand before anything is allocated** (ADR-0069 step 2a)
    let card_id = card.gpu_id();
    let grant = backend
        .graphs_mut()
        .ask_class(card_id, card.device_ledger(), demand)?;
    let free = match card.device_memory() {
        Ok(memory) => memory.available().saturating_sub(DRIVER_HEADROOM_BYTES),
        Err(error) => {
            backend.graphs().cancel_class(card_id, grant);
            return Err(CardGraphError::Device(error.to_string()));
        }
    };
    // **a load the card could never hold is refused for good** (the ADR-0047 amendment of
    // 2026-12-01): past the card's whole memory less its headroom no wait frees room, so it is
    // `UNSUPPORTED`, where a demand only past what is free now is the ordinary `BUSY`
    if card
        .memory_totals()
        .device_total
        .is_some_and(|total| demand > total.saturating_sub(DRIVER_HEADROOM_BYTES))
    {
        backend.graphs().cancel_class(card_id, grant);
        return Err(CardGraphError::Unsupported(
            "the card's memory can never hold this load",
        ));
    }
    if demand > free {
        backend.graphs().cancel_class(card_id, grant);
        return Err(CardGraphError::Busy("the card's free memory is held"));
    }
    let weights = if span == 0 || deferred {
        None
    } else {
        match MemoryBuffer::allocate(&card, span, MemoryKind::DeviceData) {
            Ok(buffer) => Some(buffer.held_as(ChargedAs::Graph)),
            Err(_) => {
                backend.graphs().cancel_class(card_id, grant);
                return Err(CardGraphError::Busy(
                    "the weights span could not be allocated",
                ));
            }
        }
    };
    let (raw, generation) = backend.graph_raw();
    let (workspace, _) = backend.graph_raw();
    let graphs = backend.graphs_mut();
    graphs.hold_class(card_id, grant);
    let (queue, paid) = graphs.queues.join(queue_key, executor_charge);
    debug_assert_eq!(
        paid, executor_due,
        "the executor's charge is the one checked"
    );
    graphs.workspaces.insert(workspace, raw);
    let span = weights.map(|buffer| graphs.add_span(buffer, card_id, span_charge));
    graphs.loads.insert(
        raw,
        CardGraphLoad {
            device: device_raw,
            card: card_id,
            queue,
            security: context.security,
            incarnation: context.device_incarnation,
            workspace,
            model: None,
            program: Arc::new(program),
            plan: Arc::new(plan),
            seats: load.seats,
            max_requests: load.max_requests,
            answered_arena: answered,
            workspace_charge,
            ledger,
            span,
            deferred_span,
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
        load: ModelLoadHandle::new(raw, generation),
        workspace: WorkspaceHandle::new(workspace, generation),
        arena_bytes_per_seat: answered,
        reserved: 0,
    })
}

fn load_of_handle(
    backend: &AmdBackend,
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
    function: GroupFunction,
) -> Result<u64, CardGraphError> {
    backend
        .graph_admit(function)
        .map_err(|refusal| CardGraphError::backend(&refusal))?;
    context
        .admit(function)
        .map_err(|_| CardGraphError::Invalid("ModelLoadContextRepr"))?;
    if load.generation() != backend.generation() {
        return Err(CardGraphError::Denied);
    }
    let record = backend
        .graphs()
        .loads
        .get(&load.0.raw)
        .ok_or(CardGraphError::Invalid("load handle"))?;
    if record.security != context.security || record.incarnation != context.device_incarnation {
        return Err(CardGraphError::Denied);
    }
    Ok(load.0.raw)
}

fn chunk_hash_of(repr: &ContentHashRepr) -> Result<ContentHash, CardGraphError> {
    let name = repr
        .schema_name
        .get(..repr.schema_name_len as usize)
        .and_then(|n| std::str::from_utf8(n).ok())
        .ok_or(CardGraphError::Invalid("chunk hash"))?;
    Ok(ContentHash::new(
        SchemaId::new(name, repr.schema_version)
            .map_err(|_| CardGraphError::Invalid("chunk hash"))?,
        repr.digest,
    ))
}

/// `write_model_chunk` for a graph load: component 0 only, at most 16 MiB, verified leaf by leaf
/// before a byte reaches the card's weights span.
///
/// # Errors
/// Component past 0, a range off the leaves, a rewrite, a bad hash; a sealed load.
pub(crate) fn write_chunk(
    backend: &mut AmdBackend,
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
    component: u32,
    offset: u64,
    bytes: &[u8],
    hash: &ContentHashRepr,
) -> Result<(), CardGraphError> {
    let raw = load_of_handle(backend, load, context, GroupFunction::WriteModelChunk)?;
    take_deferred_span(backend, raw)?;
    let graphs = backend.graphs_mut();
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CardGraphError::Invalid("load handle"))?;
    if record.sealed {
        return Err(CardGraphError::Invalid("the load is sealed"));
    }
    if component != 0 {
        return Err(CardGraphError::Invalid(
            "an onnx-graph load has only component 0",
        ));
    }
    if bytes.len() as u64 > ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES {
        return Err(CardGraphError::Invalid("chunk past 16 MiB"));
    }
    let range = record
        .ledger
        .locate(offset, bytes.len() as u64)
        .map_err(CardGraphError::Leaf)?;
    let chunk_hash = chunk_hash_of(hash)?;
    record
        .ledger
        .verify(range, bytes, &chunk_hash)
        .map_err(CardGraphError::Leaf)?;
    let start = usize::try_from(offset).map_err(|_| CardGraphError::Invalid("offset"))?;
    let (span, shared) = (
        record
            .span
            .ok_or(CardGraphError::Invalid("a write to a load with no weights"))?,
        record.shared,
    );
    // A load that shares another's span has its chunk verified above and not written: a running
    // kernel never sees the bytes of the span it reads rewritten.
    if !shared {
        graphs
            .spans
            .get_mut(&span)
            .ok_or(CardGraphError::Invalid("a write to a load with no weights"))?
            .buffer
            .write(start, bytes)
            .map_err(|_| CardGraphError::Invalid("range"))?;
    }
    if let Some(record) = graphs.loads.get_mut(&raw) {
        record.ledger.mark(range);
        record.written = true;
    }
    Ok(())
}

/// **Takes the span a load's begin deferred** (ABI 39), at its first chunk: the load did not
/// share, so it holds its own span after all, charged to the card's graph account and against
/// the card's free memory before it is allocated, exactly as the begin would have.
///
/// # Errors
/// `BUSY` when the class or the card cannot hold the span now; the load stays as it was.
fn take_deferred_span(backend: &mut AmdBackend, raw: u64) -> Result<(), CardGraphError> {
    let (charge, bytes, card_id) = match backend.graphs().loads.get(&raw) {
        Some(record) if record.deferred_span > 0 && !record.shared && !record.sealed => (
            record.deferred_span,
            record.ledger.span_length(),
            record.card,
        ),
        _ => return Ok(()),
    };
    // **the class first, then the card** (main's order): the load's begin opened its card's class
    // account, so a full class answers `BUSY` whatever the context
    let grant = backend.graphs().ask_open_class(card_id, charge)?;
    let card = match backend.graph_context() {
        Ok(card) => card,
        Err(refusal) => {
            backend.graphs().cancel_class(card_id, grant);
            return Err(CardGraphError::backend(&refusal));
        }
    };
    let free = match card.device_memory() {
        Ok(memory) => memory.available().saturating_sub(DRIVER_HEADROOM_BYTES),
        Err(error) => {
            backend.graphs().cancel_class(card_id, grant);
            return Err(CardGraphError::Device(error.to_string()));
        }
    };
    if charge > free {
        backend.graphs().cancel_class(card_id, grant);
        return Err(CardGraphError::Busy("the card's free memory is held"));
    }
    let buffer = match MemoryBuffer::allocate(&card, bytes, MemoryKind::DeviceData) {
        Ok(buffer) => buffer.held_as(ChargedAs::Graph),
        Err(_) => {
            backend.graphs().cancel_class(card_id, grant);
            return Err(CardGraphError::Busy(
                "the weights span could not be allocated",
            ));
        }
    };
    let graphs = backend.graphs_mut();
    graphs.hold_class(card_id, grant);
    let span = graphs.add_span(buffer, card_id, charge);
    if let Some(record) = graphs.loads.get_mut(&raw) {
        record.span = Some(span);
        record.deferred_span = 0;
    }
    Ok(())
}

/// **`share_graph_weights`** (ABI 39 group 37): the load, which has written nothing, takes a
/// reference on the weights span of a sealed graph model of the same device and gives back the span
/// it allocated at its begin (never written, so freed at once and its charge refunded). The span
/// root hashes of the two manifests must be equal; every leaf then counts as verified, and a chunk
/// written anyway is verified and not written.
///
/// # Errors
/// `weights-not-graph` (a model that is no graph's, or one released, unsealed or fenced),
/// `weights-other-device` (another device, envelope or incarnation), `weights-empty` (a span of no
/// bytes), `weights-differ` (another span root hash), `weights-after-write` (a chunk was written,
/// or the load already shares): all `INVALID`, with no effect. A stale context, a draining backend
/// and a foreign handle refuse as for every model word.
pub(crate) fn share_weights(
    backend: &mut AmdBackend,
    load: ModelLoadHandle,
    from: ModelHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), CardGraphError> {
    let raw = load_of_handle(backend, load, context, GroupFunction::ShareGraphWeights)?;
    if from.generation() != backend.generation() {
        return Err(CardGraphError::Denied);
    }
    let graphs = backend.graphs_mut();
    let source_raw = *graphs
        .models
        .get(&from.0.raw)
        .ok_or(CardGraphError::Invalid("weights-not-graph"))?;
    let (source_span, source_root, source_device) = {
        let source = graphs
            .loads
            .get(&source_raw)
            .ok_or(CardGraphError::Invalid("weights-not-graph"))?;
        if source.security != context.security || source.incarnation != context.device_incarnation {
            return Err(CardGraphError::Invalid("weights-other-device"));
        }
        if !source.sealed || source.model_released || source.fenced {
            return Err(CardGraphError::Invalid("weights-not-graph"));
        }
        (
            source
                .span
                .ok_or(CardGraphError::Invalid("weights-empty"))?,
            source.root.clone(),
            source.device,
        )
    };
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CardGraphError::Invalid("load handle"))?;
    if record.sealed || record.written || record.shared {
        return Err(CardGraphError::Invalid("weights-after-write"));
    }
    if record.device != source_device {
        return Err(CardGraphError::Invalid("weights-other-device"));
    }
    // The load's own span: allocated at its begin, or deferred there because a live graph of
    // this device held an equal one.
    let own = record.span;
    if own.is_none() && record.deferred_span == 0 {
        return Err(CardGraphError::Invalid("weights-empty"));
    }
    if source_root.is_none() || record.root != source_root {
        return Err(CardGraphError::Invalid("weights-differ"));
    }
    if own == Some(source_span) {
        return Err(CardGraphError::Invalid("weights-after-write"));
    }
    record.span = Some(source_span);
    record.deferred_span = 0;
    record.shared = true;
    if let Some(span) = graphs.spans.get_mut(&source_span) {
        span.holders = span.holders.saturating_add(1);
    }
    // The span this load allocated at its begin goes back: it was never written.
    if let Some(own) = own {
        graphs.release_span(own, false);
    }
    Ok(())
}

/// **The card's graph executor**, made at the first seal of a card that has none: the graph
/// programs in their own code buffer, and the AQL queue and its completion signal.
fn open_executor(context: &NativeContext) -> std::io::Result<CardExecutor> {
    let mut code = MemoryBuffer::allocate(context, GRAPH_CODE_BYTES, MemoryKind::DeviceCode)?
        .held_as(ChargedAs::Graph);
    code.zero()?;
    let mut descriptors = [0_u64; GraphKernel::COUNT];
    for program in GraphKernel::ALL {
        let module = program
            .build(Emitter::gfx1201())
            .map_err(|error| std::io::Error::other(format!("{program:?}: {error:?}")))?;
        module
            .validate()
            .map_err(|error| std::io::Error::other(format!("{program:?}: {error:?}")))?;
        if module.image.len() as u64 > GRAPH_MODULE_BYTES {
            return Err(std::io::Error::other(format!(
                "{program:?} is larger than its slot"
            )));
        }
        let base = GRAPH_MODULE_BYTES * program.index() as u64;
        code.write(base as usize, &module.image)?;
        descriptors[program.index()] = code.va() + base + module.descriptor_offset;
    }
    let mut queue = NativeQueue::create(context)?;
    // the queue's card areas are the executor's, which the graph class holds (ADR-0069 step 2a)
    queue.hold_as(ChargedAs::Graph);
    let signal = queue.create_signal()?;
    Ok(CardExecutor {
        queue,
        signal,
        _code: code,
        descriptors,
        context: context.clone(),
        #[cfg(test)]
        fail_next_wait: false,
    })
}

/// The load's run state, allocated at the seal: the geometry buffer, one arena a seat and the
/// pinned staging of the host's figure.
fn open_run(context: &NativeContext, plan: &CardPlan, seats: u32) -> std::io::Result<CardRun> {
    let geometry = if plan.geometry_bytes == 0 {
        None
    } else {
        Some(
            MemoryBuffer::allocate(context, plan.geometry_bytes, MemoryKind::DeviceData)?
                .held_as(ChargedAs::Graph),
        )
    };
    let mut arenas = Vec::with_capacity(seats as usize);
    for _ in 0..seats {
        arenas.push(
            MemoryBuffer::allocate(context, plan.seat_device_bytes, MemoryKind::DeviceData)?
                .held_as(ChargedAs::Graph),
        );
    }
    let mut staging = MemoryBuffer::allocate(context, plan.staging_bytes, MemoryKind::HostData)?;
    staging.zero()?;
    Ok(CardRun {
        staging,
        geometry,
        arenas,
        geometry_for: None,
        workgroups: Vec::new(),
        prepared: vec![None; seats as usize],
        copies: vec![Vec::new(); seats as usize],
        byte_tables: Vec::new(),
    })
}

/// `seal_model` for a graph load: every leaf verified, then the run state (fallible: `BUSY`, with
/// the reservation kept for the abort).
///
/// # Errors
/// An unverified leaf; `BUSY` when the card cannot give the run state.
pub(crate) fn seal(
    backend: &mut AmdBackend,
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<ModelHandle, CardGraphError> {
    let raw = load_of_handle(backend, load, context, GroupFunction::SealModel)?;
    let generation = backend.generation();
    let (plan, seats, queue) = {
        let record = backend
            .graphs()
            .loads
            .get(&raw)
            .ok_or(CardGraphError::Invalid("load handle"))?;
        if record.workspace != workspace.0.raw || workspace.generation() != generation {
            return Err(CardGraphError::Denied);
        }
        if record.sealed {
            return Err(CardGraphError::Invalid("already sealed"));
        }
        if !record.shared && !record.ledger.is_complete() {
            return Err(CardGraphError::Invalid("a weight leaf was not written"));
        }
        (Arc::clone(&record.plan), record.seats, record.queue)
    };
    if backend.graphs().queues.is_fenced(queue) {
        return Err(CardGraphError::Device(
            "a request on the card's graph queue did not complete; the queue is fenced".to_owned(),
        ));
    }
    let card = backend
        .graph_context()
        .map_err(|refusal| CardGraphError::backend(&refusal))?;
    let mut run = open_run(&card, &plan, seats)
        .map_err(|_| CardGraphError::Busy("the card could not give the load its run state"))?;
    run.byte_tables = byte_tables_of(backend.graphs(), raw, &plan)?;
    // The card's executor, made lazily by the first seal: the queue and code every load shares.
    if backend.graphs().queues.needs_executor(queue) {
        let executor = open_executor(&card)
            .map_err(|_| CardGraphError::Busy("the card could not give its graph queue"))?;
        if let Err(executor) = backend.graphs_mut().queues.install(queue, executor) {
            drop(executor);
        }
    }
    let (model, _) = backend.graph_raw();
    let graphs = backend.graphs_mut();
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CardGraphError::Invalid("load handle"))?;
    record.run = Some(run);
    record.sealed = true;
    record.model = Some(model);
    graphs.staging_allocated = graphs.staging_allocated.saturating_add(plan.staging_bytes);
    graphs.models.insert(model, raw);
    Ok(ModelHandle::new(model, generation))
}

/// **The tables of a load's folded ports of bytes** (ADR-0045 amendment of 2026-11-30, the byte input): the planner's
/// [`byte_table`] over the chain's constants, read back from the load's weights span, which is whole at the seal (its own
/// leaves written, or a sealed load's it shares). The host computes them, so a table's bits are the host's on every card.
fn byte_tables_of(
    graphs: &CardGraphs,
    raw: u64,
    plan: &CardPlan,
) -> Result<Vec<Vec<u8>>, CardGraphError> {
    if plan.byte_ports.is_empty() {
        return Ok(Vec::new());
    }
    let record = graphs
        .loads
        .get(&raw)
        .ok_or(CardGraphError::Invalid("load handle"))?;
    let program = &record.program;
    let span = record.span.and_then(|span| graphs.spans.get(&span));
    let constant = |value: u32| -> Option<Vec<f32>> {
        let weight = usize::try_from(value.checked_sub(program.input_count)?).ok()?;
        let offset = usize::try_from(*plan.weight_offsets.get(weight)?).ok()?;
        let bytes = count(&program.max_dims(value)?).checked_mul(4)?;
        let mut raw = vec![0_u8; usize::try_from(bytes).ok()?];
        span?.buffer.read(offset, &mut raw).ok()?;
        Some(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect(),
        )
    };
    plan.byte_ports
        .iter()
        .map(|byte| {
            let table = byte_table(&byte.fold, constant)
                .ok_or(CardGraphError::Invalid("a port of bytes' constants"))?;
            Ok(table.iter().flat_map(|value| value.to_le_bytes()).collect())
        })
        .collect()
}

/// `abort_model_load` for a graph load: the weights span released and the reservation refunded.
///
/// # Errors
/// A foreign or sealed load.
pub(crate) fn abort(
    backend: &mut AmdBackend,
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), CardGraphError> {
    let raw = load_of_handle(backend, load, context, GroupFunction::AbortModelLoad)?;
    let graphs = backend.graphs_mut();
    let record = graphs
        .loads
        .get(&raw)
        .ok_or(CardGraphError::Invalid("load handle"))?;
    if record.workspace != workspace.0.raw {
        return Err(CardGraphError::Denied);
    }
    if record.sealed {
        return Err(CardGraphError::Invalid(
            "a sealed load is released, not aborted",
        ));
    }
    if let Some(record) = graphs.loads.remove(&raw) {
        graphs.refund(record.card, record.workspace_charge);
        graphs.workspaces.remove(&record.workspace);
        if let Some(span) = record.span {
            graphs.release_span(span, false);
        }
        graphs.leave_queue(record.queue, false, 0);
    }
    Ok(())
}

fn check_owner(
    record: &CardGraphLoad,
    context: &ModelLoadContextRepr,
    generation: u64,
    handle_generation: u64,
) -> Result<(), CardGraphError> {
    if handle_generation != generation
        || record.security != context.security
        || record.incarnation != context.device_incarnation
    {
        return Err(CardGraphError::Denied);
    }
    Ok(())
}

fn retire(graphs: &mut CardGraphs, raw: u64) {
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

/// `release_model` on a graph model: `BUSY` while a run holds the load; otherwise its reference on
/// the weights span is given back, the span freed and its charge refunded with its last holder —
/// unless a fenced load held it, whose charge stays.
///
/// # Errors
/// `BUSY`, a foreign handle, a second release.
pub(crate) fn release_model(
    backend: &mut AmdBackend,
    model: ModelHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), CardGraphError> {
    backend
        .graph_admit(GroupFunction::ReleaseModel)
        .map_err(|refusal| CardGraphError::backend(&refusal))?;
    context
        .admit(GroupFunction::ReleaseModel)
        .map_err(|_| CardGraphError::Invalid("ModelLoadContextRepr"))?;
    let generation = backend.generation();
    let graphs = backend.graphs_mut();
    let raw = *graphs
        .models
        .get(&model.0.raw)
        .ok_or(CardGraphError::Invalid("model handle"))?;
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CardGraphError::Invalid("model"))?;
    check_owner(record, context, generation, model.generation())?;
    if record.model_released {
        return Err(CardGraphError::AlreadyReleased);
    }
    if record.running.is_some() {
        return Err(CardGraphError::Busy("a run holds the load"));
    }
    record.model_released = true;
    let (span, fenced) = (record.span.take(), record.fenced);
    if let Some(span) = span {
        graphs.release_span(span, fenced);
    }
    retire(graphs, raw);
    Ok(())
}

/// `release_workspace` on a graph workspace: `BUSY` while a run holds the load; otherwise the run
/// state (geometry, arenas, staging) is released and its charge refunded — unless the load is
/// fenced, whose charge goes to its fenced executor — and the load's hold on its executor given
/// back (the executor dropped with its last holder; its charge refunded then, and a fenced one's,
/// with what its fenced loads left it, once the drop proved its queue destroyed).
///
/// # Errors
/// `BUSY`, a foreign handle, a second release, an unsealed load (it is aborted instead).
pub(crate) fn release_workspace(
    backend: &mut AmdBackend,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), CardGraphError> {
    backend
        .graph_admit(GroupFunction::ReleaseWorkspace)
        .map_err(|refusal| CardGraphError::backend(&refusal))?;
    context
        .admit(GroupFunction::ReleaseWorkspace)
        .map_err(|_| CardGraphError::Invalid("ModelLoadContextRepr"))?;
    let generation = backend.generation();
    let graphs = backend.graphs_mut();
    let raw = *graphs
        .workspaces
        .get(&workspace.0.raw)
        .ok_or(CardGraphError::Invalid("workspace handle"))?;
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CardGraphError::Invalid("workspace"))?;
    check_owner(record, context, generation, workspace.generation())?;
    if record.workspace_released {
        return Err(CardGraphError::AlreadyReleased);
    }
    if !record.sealed {
        return Err(CardGraphError::Invalid(
            "an unsealed load is aborted, not released",
        ));
    }
    if record.running.is_some() {
        return Err(CardGraphError::Busy("a run holds the load"));
    }
    record.workspace_released = true;
    let held_run = record.run.take().is_some();
    // A fenced load's run-state charge is not refunded here: it goes with the load's hold to its
    // fenced executor, refunded with it once its queue is proven destroyed (review finding C).
    let (refund, kept) = if record.fenced {
        (0, record.workspace_charge)
    } else {
        (record.workspace_charge, 0)
    };
    record.workspace_charge = 0;
    let staging = record.plan.staging_bytes;
    let (queue, fenced, card) = (record.queue, record.fenced, record.card);
    graphs.refund(card, refund);
    if held_run {
        graphs.staging_allocated = graphs.staging_allocated.saturating_sub(staging);
    }
    graphs.leave_queue(queue, fenced, kept);
    retire(graphs, raw);
    Ok(())
}

// ---- runs --------------------------------------------------------------------------------------

/// What a run took from the record: its run state and everything it reads, without the lock.
pub(crate) struct CardClaim {
    load: u64,
    slot: u32,
    program: Arc<GraphProgram>,
    plan: Arc<CardPlan>,
    weights: u64,
    max_requests: u32,
    run: Option<CardRun>,
    /// The card's executor this run has out, and its number.
    executor: Option<CardExecutor>,
    queue: u64,
    /// Set from a batch's commit until its completion is proven.
    in_flight: bool,
}

// SAFETY: as for `CardRun`, which this carries; a claim lives on the calling thread of one run.
unsafe impl Send for CardClaim {}

impl CardClaim {
    /// The load's `max_requests`, for the FFI layer's bound on the request array.
    #[must_use]
    pub(crate) fn max_requests(&self) -> usize {
        self.max_requests as usize
    }
}

/// **How long a run waits for its executor** before it is refused `BUSY` by name (review: a waiter
/// has its own deadline). One run's own deadline: a run ahead either proves its completion within
/// [`RUN_DEADLINE`] or fences the executor, which wakes every waiter at once, so a waiter still
/// waiting after this long is behind a line of healthy runs, and the host is told to come back
/// rather than held for as long as the whole line might take.
const QUEUE_WAIT_DEADLINE: Duration = RUN_DEADLINE;

/// **Claims a seat for a run, waiting for its executor** (the ADR-0039 amendment of 2026-11-02):
/// [`claim`] under the backend lock, and while another run has the executor out or an older waiter
/// is ahead, the lock given up until this run's turn comes (or the executor is fenced, which
/// answers `DEVICE_LOST` at once), first come first served. What `run_graph` calls; a held queue
/// makes it wait, and it is refused `BUSY` (retryable) only once [`QUEUE_WAIT_DEADLINE`] passed.
///
/// # Errors
/// What [`claim`] answers, never [`CardGraphError::QueueHeld`]; `BUSY` past the wait's deadline.
pub(crate) fn claim_waiting(seat: &SeatContextRepr) -> Result<CardClaim, CardGraphError> {
    claim_waiting_within(seat, QUEUE_WAIT_DEADLINE)
}

/// [`claim_waiting`] with its deadline `patience` from now.
fn claim_waiting_within(
    seat: &SeatContextRepr,
    patience: Duration,
) -> Result<CardClaim, CardGraphError> {
    let deadline = std::time::Instant::now() + patience;
    // This run's place in its executor's line: (slot, ticket), from its first wait on; given back
    // by its drop if the claim unwinds before the explicit give-back below.
    let place = LinePlace(std::cell::Cell::new(None));
    let ticket = &place.0;
    let (mut guard, claimed) = until_done(
        crate::plugin::executor::backend(),
        |backend| {
            let mut mine = ticket.get();
            let claimed = claim_in_line(backend, seat, &mut mine);
            ticket.set(mine);
            match claimed {
                Err(CardGraphError::QueueHeld(id)) => Attempt::Wait(id),
                other => Attempt::Done(other),
            }
        },
        |guard, id| {
            drop(guard);
            let mine = ticket.get().map(|(_, number)| number);
            crate::plugin::executor::backend_when_until(
                |state| state.graphs().queues.may_take(id, mine),
                deadline,
            )
        },
        |_| {
            Err(CardGraphError::Busy(
                "the run waited past its deadline for its graph queue; ask again",
            ))
        },
    );
    // A run that leaves the line without the executor (its load went, a refusal before its take,
    // or the deadline) gives its ticket back, so the next one is served.
    if let Some((id, number)) = ticket.take()
        && guard.graphs_mut().queues.cancel(id, number)
    {
        crate::plugin::executor::notify_graph_returned();
    }
    drop(guard);
    claimed
}

/// **A waiting run's place in its executor's line, given back however the claim ends** (re-review
/// finding 5): the claim gives its ticket back explicitly under the lock it already holds and
/// leaves this empty; a claim that unwinds between taking a ticket and that give-back (a panic in
/// an attempt or in the wait) gives it back here, under the backend lock, and wakes the line, so
/// no ticket is left at the front for the waiters behind it to wait out their deadline on.
struct LinePlace(std::cell::Cell<Option<(u64, u64)>>);

impl Drop for LinePlace {
    fn drop(&mut self) {
        if let Some((id, number)) = self.0.take()
            && crate::plugin::executor::backend()
                .graphs_mut()
                .queues
                .cancel(id, number)
        {
            crate::plugin::executor::notify_graph_returned();
        }
    }
}

/// [`claim_waiting_within`] for the controls: a run that waits at most `patience`.
#[cfg(test)]
pub(crate) fn claim_waiting_for_a_test(
    seat: &SeatContextRepr,
    patience: Duration,
) -> Result<CardClaim, CardGraphError> {
    claim_waiting_within(seat, patience)
}

/// **Claims a seat for a run** (under the lock), as a first attempt with no place in a line: the
/// load's run state and its executor leave the record.
///
/// # Errors
/// What [`claim_in_line`] answers; a run that would wait answers [`CardGraphError::QueueHeld`]
/// and leaves no ticket behind.
#[cfg(test)]
pub(crate) fn claim(
    backend: &mut AmdBackend,
    seat: &SeatContextRepr,
) -> Result<CardClaim, CardGraphError> {
    let mut ticket = None;
    let claimed = claim_in_line(backend, seat, &mut ticket);
    if let Some((id, number)) = ticket {
        backend.graphs_mut().queues.cancel(id, number);
    }
    claimed
}

/// **Claims a seat for a run** (under the lock), holding `ticket` — this run's place in its
/// executor's line, given at its first wait — across attempts: the load's run state and its
/// executor leave the record.
///
/// # Errors
/// A seat context that is not this load's; a slot past the seats; `BUSY` while another run holds
/// the load's argument block; `DEVICE_LOST` for a fenced load or a fenced executor;
/// [`CardGraphError::QueueHeld`] while another run has the executor or an older waiter is ahead.
fn claim_in_line(
    backend: &mut AmdBackend,
    seat: &SeatContextRepr,
    ticket: &mut Option<(u64, u64)>,
) -> Result<CardClaim, CardGraphError> {
    backend
        .graph_admit(GroupFunction::RunGraph)
        .map_err(|refusal| CardGraphError::backend(&refusal))?;
    let generation = backend.generation();
    let graphs = backend.graphs_mut();
    let raw = *graphs
        .workspaces
        .get(&seat.workspace.0.raw)
        .ok_or(CardGraphError::Invalid("workspace"))?;
    let weights = graphs.span_va(graphs.loads.get(&raw).and_then(|record| record.span));
    let record = graphs
        .loads
        .get_mut(&raw)
        .ok_or(CardGraphError::Invalid("workspace"))?;
    if seat.workspace.generation() != generation
        || seat.model.generation() != generation
        || record.model != Some(seat.model.0.raw)
        || record.security != seat.security
        || record.incarnation != seat.device_incarnation
    {
        return Err(CardGraphError::Denied);
    }
    if !record.sealed || record.model_released || record.workspace_released {
        return Err(CardGraphError::Invalid("the load is not runnable"));
    }
    if record.fenced {
        return Err(CardGraphError::Device(
            "a request of this load did not complete; the load is fenced".to_owned(),
        ));
    }
    if seat.slot >= record.seats {
        return Err(CardGraphError::Invalid("slot past the seats"));
    }
    if record.run.is_none() {
        return Err(CardGraphError::Busy(
            "a run holds the load's argument block",
        ));
    }
    let queue = record.queue;
    // A load's executor never changes, so a ticket is always for this one.
    let mut mine = ticket
        .filter(|(id, _)| *id == queue)
        .map(|(_, number)| number);
    let taken = graphs.queues.take(queue, &mut mine);
    *ticket = mine.map(|number| (queue, number));
    let executor = match taken {
        Take::Ready(executor) => executor,
        Take::Wait => return Err(CardGraphError::QueueHeld(queue)),
        Take::Fenced => {
            return Err(CardGraphError::Device(
                "a request on this graph queue did not complete; the queue is fenced".to_owned(),
            ));
        }
        Take::Absent => {
            return Err(CardGraphError::Device(
                "the card's graph queue is gone".to_owned(),
            ));
        }
    };
    let Some(record) = graphs.loads.get_mut(&raw) else {
        graphs.give_back_queue(queue, Some(executor), false);
        return Err(CardGraphError::Invalid("workspace"));
    };
    let run = record.run.take();
    record.running = Some(seat.slot);
    Ok(CardClaim {
        load: raw,
        slot: seat.slot,
        program: Arc::clone(&record.program),
        plan: Arc::clone(&record.plan),
        weights,
        max_requests: record.max_requests,
        run,
        executor: Some(executor),
        queue,
        in_flight: false,
    })
}

/// **Gives a claimed seat and its executor back** (under the lock), and wakes the runs waiting for
/// the executor. A claim whose batch was committed and not proven complete fences the load and the
/// executor: their run state is kept with them, and their charges are refunded only once the
/// executor's last holder is gone and its queue proven destroyed (review finding C); every waiting
/// and later run on that executor answers `DEVICE_LOST`. Another security context's executor on the
/// same card is untouched (finding A).
pub(crate) fn unclaim(backend: &mut AmdBackend, mut claim: CardClaim) {
    let faulted = claim.in_flight || claim.run.is_none() || claim.executor.is_none();
    let graphs = backend.graphs_mut();
    if let Some(record) = graphs.loads.get_mut(&claim.load) {
        record.running = None;
        if faulted {
            record.fenced = true;
        }
        record.run = claim.run.take();
    }
    graphs.give_back_queue(claim.queue, claim.executor.take(), faulted);
    crate::plugin::executor::notify_graph_returned();
}

/// One request's borrowed tensors, as the FFI layer lends them.
pub(crate) struct CardRequestIo<'a> {
    pub(crate) inputs: Vec<(GraphTensorRepr, &'a [u8])>,
    pub(crate) outputs: Vec<(GraphOutputRepr, &'a mut [u8])>,
}

/// What a request answered per output: `(rank, shape, written)`.
pub(crate) type CardOutputAnswer = (u32, [u64; 8], u64);

/// **Runs every request of a call on a claimed load** (ADR-0045, contract 5.6): every request is
/// checked before any batch is published. A call of several requests of one binding, no more of them
/// than the load has seats, runs them at once as one batch, request `i` on seat `i` whatever seat
/// the call's context names (the claim holds the load's whole run, every seat of it; [`execute_on`];
/// the ADR-0045 note of 2026-11-30); any other call, and one whose packets together pass
/// [`MAX_GRAPH_DISPATCHES`], runs each request as its own batch on the claimed seat.
///
/// # Errors
/// `INVALID` for a request the second line refuses; `DEVICE_LOST` for a batch that did not
/// complete; never `UNSUPPORTED`.
pub(crate) fn run(
    claim: &mut CardClaim,
    requests: &mut [&mut CardRequestIo<'_>],
) -> Result<Vec<Vec<CardOutputAnswer>>, CardGraphError> {
    if requests.is_empty() || requests.len() > claim.max_requests as usize {
        return Err(CardGraphError::Invalid("request count"));
    }
    let program = Arc::clone(&claim.program);
    let mut symbols_of = Vec::with_capacity(requests.len());
    for request in requests.iter() {
        symbols_of.push(check_request(&claim.plan, &program, request)?);
    }
    let seats = claim.run.as_ref().map_or(0, |run| run.arenas.len());
    let packets = claim
        .plan
        .steps
        .len()
        .saturating_add(claim.plan.input_packets());
    if let [first, rest @ ..] = symbols_of.as_slice()
        && !rest.is_empty()
        && requests.len() <= seats
        && rest.iter().all(|symbols| symbols == first)
        && call_fits_one_batch(requests.len(), packets)
    {
        let slots: Vec<u32> = (0..requests.len() as u32).collect();
        return execute_on(claim, requests, &slots, first);
    }
    // more requests than seats, requests that bind different symbols (the geometry buffer holds one
    // binding), or more packets than a batch carries: one after another on the claimed seat
    let slot = [claim.slot];
    let mut answers = Vec::with_capacity(requests.len());
    for (request, symbols) in requests.iter_mut().zip(&symbols_of) {
        answers.extend(execute_on(
            claim,
            std::slice::from_mut(request),
            &slot,
            symbols,
        )?);
    }
    Ok(answers)
}

fn check_request(
    plan: &CardPlan,
    program: &GraphProgram,
    request: &CardRequestIo<'_>,
) -> Result<Symbols, CardGraphError> {
    let invalid = CardGraphError::Invalid("request");
    if request.inputs.len() != program.input_count as usize
        || request.outputs.len() != program.outputs.len()
    {
        return Err(invalid);
    }
    let mut shapes: Vec<&[u64]> = Vec::with_capacity(request.inputs.len());
    for (port, (tensor, bytes)) in request.inputs.iter().enumerate() {
        // the dtype a request carries: a folded port of bytes is a byte on the wire
        let (dtype, _) = *plan.wire_inputs.get(port).ok_or(invalid.clone())?;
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
    // Static input dimensions must equal the head's.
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

fn device(error: &std::io::Error) -> CardGraphError {
    CardGraphError::Device(error.to_string())
}

/// **Makes the run state hold `symbols` and `slot`**: the geometry buffer rewritten when the
/// binding changed, the argument block when the seat or the binding did. A sealed static graph
/// does this once, at its first request.
fn prepare(
    plan: &CardPlan,
    program: &GraphProgram,
    run: &mut CardRun,
    weights: u64,
    slot: u32,
    symbols: &Symbols,
) -> Result<(), CardGraphError> {
    let geometry_stale = run.geometry_for.as_ref() != Some(symbols);
    let prepared = run
        .prepared
        .get(slot as usize)
        .ok_or(CardGraphError::Invalid("slot past the seats"))?
        .as_ref()
        == Some(symbols);
    if prepared && !geometry_stale {
        return Ok(());
    }
    if geometry_stale {
        // the geometry buffer is every seat's: a block written under another binding is stale with it
        run.prepared.fill(None);
    }
    if let Some(seat) = run.prepared.get_mut(slot as usize) {
        *seat = None;
    }
    let arena = run
        .arenas
        .get(slot as usize)
        .map(MemoryBuffer::va)
        .ok_or(CardGraphError::Invalid("slot past the seats"))?;
    let addresses = Addresses {
        staging: run.staging.va(),
        weights,
        arena,
        geometry: run.geometry.as_ref().map_or(0, MemoryBuffer::va),
        input_half: plan.input_half,
        seat_staging: plan.seat_staging,
    };
    let blocks_len = usize::try_from(plan.steps.len() as u64 * KERNARG_BLOCK)
        .map_err(|_| CardGraphError::Invalid("kernel arguments"))?;
    let mut blocks = vec![0_u8; blocks_len];
    let mut workgroups = Vec::with_capacity(plan.steps.len());
    if geometry_stale {
        run.geometry_for = None;
    }
    for (index, step) in plan.steps.iter().enumerate() {
        let (args, geometry) = build_step(plan, program, symbols, step, &addresses, slot)?;
        if geometry_stale && let Some(geometry) = geometry {
            let buffer = run
                .geometry
                .as_mut()
                .ok_or(CardGraphError::Invalid("a gather with no geometry buffer"))?;
            let mut at = usize::try_from(step.geometry.0)
                .map_err(|_| CardGraphError::Invalid("geometry offset"))?;
            geometry.encode_to(|piece| {
                buffer
                    .write(at, piece)
                    .map_err(|_| GraphArgumentError::Allocation("the geometry buffer"))?;
                at += piece.len();
                Ok(())
            })?;
        }
        let kernarg = args.kernarg();
        let base = index * KERNARG_BLOCK as usize;
        blocks
            .get_mut(base..base + kernarg.len())
            .ok_or(CardGraphError::Invalid("kernel arguments"))?
            .copy_from_slice(&kernarg);
        workgroups.push(args.workgroups());
    }
    let offset = usize::try_from(seat_kernargs(plan, slot)?)
        .map_err(|_| CardGraphError::Invalid("kernel arguments"))?;
    run.staging
        .write(offset, &blocks)
        .map_err(|error| device(&error))?;
    let mut copies = Vec::with_capacity(program.input_count as usize);
    for port in 0..program.input_count {
        if let Some((index, byte)) = plan
            .byte_ports
            .iter()
            .enumerate()
            .find(|(_, byte)| byte.fold.port == port)
        {
            let table = run
                .byte_tables
                .get(index)
                .ok_or(CardGraphError::Invalid("a port of bytes has no table"))?;
            let seat = run
                .arenas
                .get_mut(slot as usize)
                .ok_or(CardGraphError::Invalid("slot past the seats"))?;
            let place = |at: u64| {
                usize::try_from(at).map_err(|_| CardGraphError::Invalid("a port of bytes"))
            };
            seat.write(place(byte.table_at)?, table)
                .map_err(|error| device(&error))?;
            for (args, block) in build_byte_lookups(plan, program, symbols, byte, &addresses, slot)?
            {
                seat.write(place(block)?, &args.kernarg())
                    .map_err(|error| device(&error))?;
                copies.push((GraphKernel::Unary, args.workgroups(), arena + block));
            }
            continue;
        }
        let (args, geometry, tail) =
            build_input_copy(plan, program, symbols, port, &addresses, slot)?;
        let seat = run
            .arenas
            .get_mut(slot as usize)
            .ok_or(CardGraphError::Invalid("slot past the seats"))?;
        let at = usize::try_from(tail).map_err(|_| CardGraphError::Invalid("an input copy"))?;
        seat.write(at, &args.kernarg())
            .map_err(|error| device(&error))?;
        let mut geometry_at = at + KERNARG_BLOCK as usize;
        geometry.encode_to(|piece| {
            seat.write(geometry_at, piece)
                .map_err(|_| GraphArgumentError::Allocation("a seat's buffer"))?;
            geometry_at += piece.len();
            Ok(())
        })?;
        copies.push((GraphKernel::CopyStrided, args.workgroups(), arena + tail));
    }
    *run.copies
        .get_mut(slot as usize)
        .ok_or(CardGraphError::Invalid("slot past the seats"))? = copies;
    run.workgroups = workgroups;
    run.geometry_for = Some(symbols.clone());
    *run.prepared
        .get_mut(slot as usize)
        .ok_or(CardGraphError::Invalid("slot past the seats"))? = Some(symbols.clone());
    Ok(())
}

/// Where seat `slot`'s kernel-argument block starts in the staging buffer.
fn seat_kernargs(plan: &CardPlan, slot: u32) -> Result<u64, CardGraphError> {
    plan.kernarg_seat_bytes
        .checked_mul(u64::from(slot))
        .and_then(|at| at.checked_add(plan.kernarg_offset))
        .ok_or(CardGraphError::Invalid("kernel arguments"))
}

/// One packet of a batch: its program, its workgroups, its kernel arguments' address and whether it
/// carries the barrier bit.
type BatchPacket = (GraphKernel, u32, u64, bool);

/// One place of a batch's order: an input copy of a seat, or a dispatch of a seat and whether its
/// packet carries the barrier bit. The seat is its position in the call (`slots[seat]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchPlace {
    Copy {
        seat: usize,
        port: usize,
    },
    Dispatch {
        seat: usize,
        index: usize,
        barrier: bool,
    },
}

/// **The order of a batch of dispatches `range` over `seats` seats**: every seat's `copies` input
/// copies when `with_copies`, then dispatch by dispatch, each seat's packet of it. A dispatch's
/// barrier is on its first seat's packet alone: that packet waits for everything published before
/// it, and the other seats' packets of the same dispatch follow it in the queue, so each of them
/// starts after its own seat's earlier dispatches as it would alone, and beside the other seats'.
/// The seats share nothing a dispatch writes (each has its arena, its staging pair, its patch
/// region and its arguments), so a request's bytes are the ones it answers alone.
pub(crate) fn batch_order(
    plan: &CardPlan,
    range: std::ops::Range<usize>,
    seats: usize,
    copies: usize,
    with_copies: bool,
) -> Vec<BatchPlace> {
    let mut order = Vec::new();
    if with_copies {
        for seat in 0..seats {
            order.extend((0..copies).map(|port| BatchPlace::Copy { seat, port }));
        }
    }
    let copied = !order.is_empty();
    for index in range.clone() {
        let planned = plan.steps.get(index).is_some_and(|step| step.barrier);
        order.extend((0..seats).map(|seat| BatchPlace::Dispatch {
            seat,
            index,
            barrier: seat == 0 && (planned || (copied && index == range.start)),
        }));
    }
    order
}

/// The packets of [`batch_order`] over the prepared seats `slots`.
fn batch_packets(
    plan: &CardPlan,
    run: &CardRun,
    range: std::ops::Range<usize>,
    slots: &[u32],
    with_copies: bool,
) -> Result<Vec<BatchPacket>, CardGraphError> {
    let slot_of = |seat: usize| {
        slots
            .get(seat)
            .copied()
            .ok_or(CardGraphError::Invalid("slot past the seats"))
    };
    let copies = slots
        .first()
        .and_then(|slot| run.copies.get(*slot as usize))
        .map_or(0, Vec::len);
    // every seat of the batch is prepared for the one program: the same copies a seat
    if slots
        .iter()
        .any(|slot| run.copies.get(*slot as usize).map(Vec::len) != Some(copies))
    {
        return Err(CardGraphError::Invalid("an input copy"));
    }
    let order = batch_order(plan, range, slots.len(), copies, with_copies);
    if order.len() > MAX_GRAPH_DISPATCHES.saturating_add(copies) {
        return Err(CardGraphError::Invalid("a batch past the queue's ring"));
    }
    order
        .into_iter()
        .map(|place| match place {
            BatchPlace::Copy { seat, port } => {
                let (kernel, workgroups, address) = *run
                    .copies
                    .get(slot_of(seat)? as usize)
                    .and_then(|copies| copies.get(port))
                    .ok_or(CardGraphError::Invalid("an input copy"))?;
                Ok((kernel, workgroups, address, false))
            }
            BatchPlace::Dispatch {
                seat,
                index,
                barrier,
            } => {
                let step = plan
                    .steps
                    .get(index)
                    .ok_or(CardGraphError::Invalid("dispatch"))?;
                let workgroups = *run
                    .workgroups
                    .get(index)
                    .ok_or(CardGraphError::Invalid("dispatch"))?;
                let kernargs = run
                    .staging
                    .va()
                    .checked_add(seat_kernargs(plan, slot_of(seat)?)?)
                    .and_then(|block| block.checked_add(index as u64 * KERNARG_BLOCK))
                    .ok_or(CardGraphError::Invalid("kernel arguments"))?;
                Ok((step.kernel, workgroups, kernargs, barrier))
            }
        })
        .collect()
}

/// **How a batch's packets are published**, from the barrier bits of its order ([`batch_order`]): the first acquires
/// and the last releases at system scope and both wait; every other that waits acquires at agent scope, for itself and
/// for the packets beside it ([`Fences::orders`]: a graph's dispatches state no ranges).
pub(crate) fn packet_orders(barriers: impl ExactSizeIterator<Item = bool>) -> Vec<Order> {
    let last = barriers.len().saturating_sub(1);
    let scope = |system: bool, other| if system { FenceScope::System } else { other };
    let mut orders: Vec<Order> = barriers
        .enumerate()
        .map(|(position, barrier)| Order {
            waits: barrier || position == last,
            acquire: scope(position == 0, FenceScope::None),
            release: scope(position == last, FenceScope::Agent),
        })
        .collect();
    Fences::default().orders(&mut orders, |_| None);
    orders
}

/// **Publishes dispatches `range` of the prepared seats `slots` as one batch and waits for it**
/// ([`batch_packets`]), after the seats' input copies when `with_copies`: the barrier bit where the
/// plan carries one, on the first node after the copies, and on the batch's last packet, which
/// carries the completion signal.
fn submit(
    plan: &CardPlan,
    run: &mut CardRun,
    executor: &mut CardExecutor,
    in_flight: &mut bool,
    range: std::ops::Range<usize>,
    slots: &[u32],
    with_copies: bool,
) -> Result<(), CardGraphError> {
    #[cfg_attr(not(test), expect(unused_mut, reason = "a test repeats the packets"))]
    let mut packets = batch_packets(plan, run, range, slots, with_copies)?;
    #[cfg(test)]
    repeat_for_a_test(&mut packets);
    executor.signal.arm().map_err(|error| device(&error))?;
    let last = packets.len().saturating_sub(1);
    let orders = packet_orders(packets.iter().map(|(.., barrier)| *barrier));
    let mut submitted = None;
    for (position, (kernel, workgroups, kernarg, _)) in packets.into_iter().enumerate() {
        let threads = kernel.threads();
        let packet = KernelDispatchPacket::new(
            [threads, 1, 1],
            [workgroups * u32::from(threads), 1, 1],
            executor.descriptors[kernel.index()],
            kernarg,
            if position == last {
                executor.signal.va()
            } else {
                0
            },
        )
        .map_err(|_| CardGraphError::Invalid("dispatch packet"))?;
        let mut packet = orders[position].on(packet);
        packet.group_segment_size = kernel.group_segment();
        submitted = Some(
            executor
                .queue
                .publish_deferred(packet)
                .map_err(|error| device(&error))?,
        );
    }
    let Some(submitted) = submitted else {
        return Ok(());
    };
    *in_flight = true;
    executor
        .queue
        .commit_deferred(submitted)
        .map_err(|error| device(&error))?;
    // The controls' fault hook (`fail_next_wait_for_a_test`), on this executor alone: the real
    // completion wait reads the signal as still live and has a zero deadline, so it answers timed
    // out and leaves the queue's use record `WaitFailed` exactly as a production timeout leaves it,
    // whether or not the batch has already finished (deterministic: a zero deadline alone reads the
    // real signal first and answers `Ok` for a batch that finished).
    #[cfg(test)]
    let deadline = if std::mem::take(&mut executor.fail_next_wait) {
        executor.queue.read_next_signal_live_for_a_test();
        Duration::ZERO
    } else {
        RUN_DEADLINE
    };
    #[cfg(not(test))]
    let deadline = RUN_DEADLINE;
    executor
        .queue
        .wait_completion(&executor.signal, submitted, deadline)
        .map_err(|error| device(&error))?;
    *in_flight = false;
    Ok(())
}

/// **Arms the controls' fault hook on the executor seat `seat`'s load runs on** (never a GPU
/// fault): its next batch is committed and its real completion wait reads the signal as still live
/// under a zero deadline (`NativeQueue::read_next_signal_live_for_a_test`), so the run fences as one
/// whose completion was not proven, deterministically. Per executor, consumed by that one batch. Answers
/// whether the executor was home to arm.
#[cfg(test)]
pub(crate) fn fail_next_wait_for_a_test(backend: &mut AmdBackend, seat: &SeatContextRepr) -> bool {
    let graphs = backend.graphs_mut();
    let Some(queue) = graphs
        .workspaces
        .get(&seat.workspace.0.raw)
        .and_then(|raw| graphs.loads.get(raw))
        .map(|record| record.queue)
    else {
        return false;
    };
    graphs.queues.executor_mut(queue).is_some_and(|executor| {
        executor.fail_next_wait = true;
        true
    })
}

/// **The copy of request input `port` from the seat's pinned staging into its device buffer**: a
/// contiguous strided copy, its arguments and geometry, and where its tail block sits in the
/// seat's buffer. The node that reads the input then reads it from the card's own memory (the
/// packet's second staging option, §4; S6-AMD-2 measured the stem reading the staging directly at
/// about 0.4 ms of a 1.15 ms batch).
fn build_input_copy(
    plan: &CardPlan,
    program: &GraphProgram,
    symbols: &Symbols,
    port: u32,
    addresses: &Addresses,
    slot: u32,
) -> Result<(GatherArguments, GatherGeometry, u64), CardGraphError> {
    let invalid = CardGraphError::Invalid("an input copy");
    let dims = program.dims_with(port, symbols).ok_or(invalid.clone())?;
    // an `int64` port (the embedding's indices) is two words an element to the copy
    let words = match program.dtypes.get(port as usize) {
        Some(&INT64) => 2,
        _ => 1,
    };
    let geometry = GatherGeometry::contiguous(count(&dims) * words)?;
    let offset = *plan
        .layout
        .inputs
        .get(port as usize)
        .ok_or(invalid.clone())?;
    let tail = u64::from(port)
        .checked_mul(COPY_TAIL_BYTES)
        .and_then(|at| at.checked_add(plan.copy_tail_at))
        .ok_or(invalid.clone())?;
    // the staging is laid out as the request is carried, the seat's copy as the nodes read it: the two differ past a
    // port of bytes, whose table's values are four bytes where the request held one
    let (_, staged) = *plan.wire_inputs.get(port as usize).ok_or(invalid.clone())?;
    let source = addresses
        .seat_staging
        .checked_mul(u64::from(slot))
        .and_then(|at| at.checked_add(addresses.staging))
        .and_then(|at| at.checked_add(staged))
        .ok_or(invalid.clone())?;
    let destination = addresses
        .arena
        .checked_add(plan.input_copy_at)
        .and_then(|at| at.checked_add(offset))
        .ok_or(invalid.clone())?;
    let geometry_address = addresses
        .arena
        .checked_add(tail + KERNARG_BLOCK)
        .ok_or(invalid.clone())?;
    if geometry.block_bytes() > COPY_TAIL_BYTES - KERNARG_BLOCK {
        return Err(invalid);
    }
    let args = GatherArguments::new(
        GraphKernel::CopyStrided,
        destination,
        [source, source],
        geometry_address,
        &geometry,
        0,
    )?;
    if args.workgroups() == 0 || args.workgroups().checked_mul(GRAPH_THREADS).is_none() {
        return Err(CardGraphError::Unsupported(
            "a grid past the dispatch packet's 32-bit size",
        ));
    }
    Ok((args, geometry, tail))
}

/// One table's bytes in a seat's device buffer: 256 `f32` a channel.
const BYTE_TABLE_BYTES: u64 = 4 * BYTE_VALUES as u64;

/// **The lookups that fill a folded port of bytes** (ADR-0045 amendment of 2026-11-30, the byte input), in place of its
/// input copy: one dispatch of the unary program a batch element and channel, each reading that plane's bytes from the
/// seat's input staging and writing `table[byte]` where the nodes read the port, in the seat's device copy of the inputs.
/// The planes are disjoint, so no barrier stands between them. Each lookup with its block's offset in the seat's buffer.
fn build_byte_lookups(
    plan: &CardPlan,
    program: &GraphProgram,
    symbols: &Symbols,
    byte: &CardBytePort,
    addresses: &Addresses,
    slot: u32,
) -> Result<Vec<(UnaryArguments, u64)>, CardGraphError> {
    let invalid = CardGraphError::Invalid("a port of bytes");
    let port = byte.fold.port;
    let dims = program.dims_with(port, symbols).ok_or(invalid.clone())?;
    let (Some(batch), Some(channels)) = (dims.first().copied(), dims.get(1).copied()) else {
        return Err(invalid);
    };
    let lookups = batch.checked_mul(channels).ok_or(invalid.clone())?;
    if channels != byte.fold.channels || lookups > byte.lookups {
        return Err(invalid);
    }
    let plane = count(dims.get(2..).ok_or(invalid.clone())?);
    let (_, staged) = *plan.wire_inputs.get(port as usize).ok_or(invalid.clone())?;
    let source = addresses
        .seat_staging
        .checked_mul(u64::from(slot))
        .and_then(|at| at.checked_add(addresses.staging))
        .and_then(|at| at.checked_add(staged))
        .ok_or(invalid.clone())?;
    let destination = plan
        .layout
        .inputs
        .get(port as usize)
        .and_then(|offset| offset.checked_add(plan.input_copy_at))
        .and_then(|at| at.checked_add(addresses.arena))
        .ok_or(invalid.clone())?;
    let table = addresses
        .arena
        .checked_add(byte.table_at)
        .ok_or(invalid.clone())?;
    (0..lookups)
        .map(|lookup| {
            let first = lookup.checked_mul(plane).ok_or(invalid.clone())?;
            let operation = UnaryOperation::ByteTable {
                table: table + (lookup % channels) * BYTE_TABLE_BYTES,
            };
            let args = UnaryArguments::new(
                destination
                    .checked_add(first.checked_mul(4).ok_or(invalid.clone())?)
                    .ok_or(invalid.clone())?,
                source.checked_add(first).ok_or(invalid.clone())?,
                plane,
                operation,
            )?;
            if args.workgroups() == 0 || args.workgroups().checked_mul(GRAPH_THREADS).is_none() {
                return Err(CardGraphError::Unsupported(
                    "a grid past the dispatch packet's 32-bit size",
                ));
            }
            Ok((args, byte.blocks_at + lookup * KERNARG_BLOCK))
        })
        .collect()
}

/// **Runs `requests` at once, request `i` on seat `slots[i]`, as one batch** (all of one binding):
/// every request's inputs are written to its seat's staging and its seat prepared, the batch is
/// published and waited for ([`submit`]), then every request's outputs are read from its seat. One
/// request on the claimed seat is the batch of one.
fn execute_on(
    claim: &mut CardClaim,
    requests: &mut [&mut CardRequestIo<'_>],
    slots: &[u32],
    symbols: &Symbols,
) -> Result<Vec<Vec<CardOutputAnswer>>, CardGraphError> {
    let plan = Arc::clone(&claim.plan);
    let program = Arc::clone(&claim.program);
    let run = claim
        .run
        .as_mut()
        .ok_or(CardGraphError::Device("the run state is gone".to_owned()))?;
    let executor = claim.executor.as_mut().ok_or(CardGraphError::Device(
        "the card's graph queue is gone".to_owned(),
    ))?;
    if requests.len() != slots.len() {
        return Err(CardGraphError::Invalid("request count"));
    }
    let seat_of = |slot: u32| {
        plan.seat_staging
            .checked_mul(u64::from(slot))
            .ok_or(CardGraphError::Invalid("seat"))
    };
    for (request, slot) in requests.iter().zip(slots) {
        let seat = seat_of(*slot)?;
        for (port, (_, bytes)) in request.inputs.iter().enumerate() {
            let at = plan
                .wire_inputs
                .get(port)
                .and_then(|(_, offset)| seat.checked_add(*offset))
                .and_then(|at| usize::try_from(at).ok())
                .ok_or(CardGraphError::Invalid("input"))?;
            run.staging
                .write(at, bytes)
                .map_err(|error| device(&error))?;
        }
        prepare(&plan, &program, run, claim.weights, *slot, symbols)?;
    }
    submit(
        &plan,
        run,
        executor,
        &mut claim.in_flight,
        0..plan.steps.len(),
        slots,
        true,
    )?;
    let mut all = Vec::with_capacity(requests.len());
    for (request, slot) in requests.iter_mut().zip(slots) {
        let outputs = seat_of(*slot)?
            .checked_add(plan.input_half)
            .ok_or(CardGraphError::Invalid("seat"))?;
        let mut answers = Vec::with_capacity(program.outputs.len());
        for (port, value) in program.outputs.iter().enumerate() {
            let dims = program
                .dims_with(*value, symbols)
                .ok_or(CardGraphError::Invalid("dims"))?;
            let written = program
                .bytes_with(*value, symbols)
                .ok_or(CardGraphError::Invalid("bytes"))?;
            let len = usize::try_from(written).map_err(|_| CardGraphError::Invalid("bytes"))?;
            let at = plan
                .layout
                .outputs
                .get(port)
                .and_then(|offset| outputs.checked_add(*offset))
                .and_then(|at| usize::try_from(at).ok())
                .ok_or(CardGraphError::Invalid("output"))?;
            let (_, target) = request
                .outputs
                .get_mut(port)
                .ok_or(CardGraphError::Invalid("output"))?;
            let target = target
                .get_mut(..len)
                .ok_or(CardGraphError::Invalid("capacity"))?;
            run.staging
                .read(at, target)
                .map_err(|error| device(&error))?;
            let mut shape = [0_u64; 8];
            for (slot, d) in shape.iter_mut().zip(&dims) {
                *slot = *d;
            }
            answers.push((u32::try_from(dims.len()).unwrap_or(0), shape, written));
        }
        all.push(answers);
    }
    Ok(all)
}

// ---- test seams --------------------------------------------------------------------------------

/// **One dispatch alone, fed `reads` and answering what it wrote** (control C33, teacher-forced):
/// the claimed seat's plan is prepared for `symbols`, each operand's bytes are written where the
/// dispatch reads them (arena slots on the card, the seat's staging, the weights), the dispatch is
/// published as its own batch, and its target's bytes are read back.
///
/// # Errors
/// What the run would answer; an operand with no location.
#[cfg(test)]
pub(crate) fn run_one_dispatch(
    claim: &mut CardClaim,
    symbols: &Symbols,
    index: usize,
    reads: &[Vec<u8>],
) -> Result<Vec<u8>, CardGraphError> {
    let plan = Arc::clone(&claim.plan);
    let program = Arc::clone(&claim.program);
    let weights = claim.weights;
    let slot = claim.slot;
    let run = claim
        .run
        .as_mut()
        .ok_or(CardGraphError::Device("the run state is gone".to_owned()))?;
    let executor = claim.executor.as_mut().ok_or(CardGraphError::Device(
        "the card's graph queue is gone".to_owned(),
    ))?;
    prepare(&plan, &program, run, weights, slot, symbols)?;
    let step = plan
        .steps
        .get(index)
        .ok_or(CardGraphError::Invalid("dispatch"))?
        .clone();
    let seat = plan.seat_staging * u64::from(slot);
    let place = |run: &mut CardRun, location: ValueLocation, bytes: &[u8]| {
        let failed = |_| CardGraphError::Invalid("a teacher write");
        match location {
            ValueLocation::Arena(offset) => run.arenas[slot as usize]
                .write(offset as usize, bytes)
                .map_err(failed),
            ValueLocation::Input(k) => run.arenas[slot as usize]
                .write((plan.input_copy_at + plan.layout.inputs[k]) as usize, bytes)
                .map_err(failed),
            ValueLocation::Output(port) => run
                .staging
                .write(
                    (seat + plan.input_half + plan.layout.outputs[port]) as usize,
                    bytes,
                )
                .map_err(failed),
            // The weights are the load's own, written at its load.
            ValueLocation::Weight(_) => Ok(()),
            ValueLocation::Unused | ValueLocation::Absorbed => {
                Err(CardGraphError::Invalid("an operand with no location"))
            }
        }
    };
    // only the values whose bytes the dispatch reads: a Concat part's other operands give it their
    // extents, and a placed plan gives them no location
    for (position, (value, bytes)) in step.reads.iter().zip(reads).enumerate() {
        if !reads_bytes_at(&step, position) {
            continue;
        }
        let location = plan.fused.arena.locations[*value as usize];
        place(run, location, bytes)?;
    }
    // a lowered Conv's two halves run together, so either answers the Conv's result
    let range = match step.op {
        CardOp::Patches { .. } => index..index + 2,
        CardOp::PatchedConv { .. } => index.saturating_sub(1)..index + 1,
        _ => index..index + 1,
    };
    let target = plan
        .steps
        .get(range.end - 1)
        .ok_or(CardGraphError::Invalid("dispatch"))?
        .target;
    submit(
        &plan,
        run,
        executor,
        &mut claim.in_flight,
        range,
        &[slot],
        false,
    )?;
    let (location, value) = match target {
        CardTarget::Value(value) => (plan.fused.arena.locations[value as usize], value),
        CardTarget::Port { port, value } => (ValueLocation::Output(port), value),
        CardTarget::Patches { .. } => {
            return Err(CardGraphError::Invalid(
                "a patch matrix ends no dispatch range",
            ));
        }
    };
    let len = program
        .bytes_with(value, symbols)
        .ok_or(CardGraphError::Invalid("bytes"))? as usize;
    let mut out = vec![0_u8; len];
    match location {
        ValueLocation::Arena(offset) => {
            run.arenas[slot as usize]
                .read(offset as usize, &mut out)
                .map_err(|error| device(&error))?;
        }
        ValueLocation::Output(port) => {
            run.staging
                .read(
                    (seat + plan.input_half + plan.layout.outputs[port]) as usize,
                    &mut out,
                )
                .map_err(|error| device(&error))?;
        }
        _ => return Err(CardGraphError::Invalid("a target with no location")),
    }
    Ok(out)
}

/// The dispatch list of a claimed seat's plan, for a teacher-forced control: per dispatch, the
/// head node it leads (`None` for a port copy), the values it reads and the value it writes.
#[cfg(test)]
pub(crate) fn claimed_dispatches(claim: &CardClaim) -> Vec<(Option<usize>, Vec<u32>, u32)> {
    claim
        .plan
        .steps
        .iter()
        .map(|step| {
            let value = match step.target {
                CardTarget::Value(value)
                | CardTarget::Port { value, .. }
                | CardTarget::Patches { value } => value,
            };
            (step.node, step.reads.clone(), value)
        })
        .collect()
}

/// Each dispatch of a claimed seat's plan as `(operation, result dims, operand dims)` under `symbols` (a diagnostic).
#[cfg(test)]
pub(crate) fn claimed_step_labels(
    claim: &CardClaim,
    symbols: &Symbols,
) -> Vec<(String, Vec<u64>, Vec<Vec<u64>>)> {
    let program = &claim.program;
    claim
        .plan
        .steps
        .iter()
        .map(|step| {
            let op = format!("{:?}", step.op);
            let name = op
                .split(|c: char| !c.is_alphanumeric())
                .next()
                .unwrap_or_default()
                .to_owned();
            let value = match step.target {
                CardTarget::Value(value)
                | CardTarget::Port { value, .. }
                | CardTarget::Patches { value } => value,
            };
            let dims = |value: u32| program.dims_with(value, symbols).unwrap_or_default();
            (
                name,
                dims(value),
                step.reads.iter().map(|read| dims(*read)).collect(),
            )
        })
        .collect()
}

/// **What one claimed load's run state is made of** (a diagnostic of the TF-P02-082 performance
/// slice), each figure as `begin` charges it, at the card's granule: `(code, geometry, EOP, context
/// save, one seat's buffer, the seat's fused arena as planned, the seat's buffer as planned)`.
#[cfg(test)]
pub(crate) fn run_state_parts_for_a_test(
    backend: &mut AmdBackend,
    claim: &CardClaim,
) -> Option<[u64; 7]> {
    let cwsr_size = backend.graph_context().ok()?.profile().cwsr_size;
    let [eop, cwsr] = crate::queue::device_buffer_bytes(cwsr_size);
    let plan = &claim.plan;
    let geometry = if plan.geometry_bytes == 0 {
        0
    } else {
        granule(page(plan.geometry_bytes)?)?
    };
    Some([
        granule(GRAPH_CODE_BYTES)?,
        geometry,
        granule(eop)?,
        granule(cwsr)?,
        granule(plan.seat_device_bytes)?,
        plan.arena,
        plan.seat_device_bytes,
    ])
}

/// The program a claimed seat runs, for a teacher-forced control.
#[cfg(test)]
pub(crate) fn claimed_program(claim: &CardClaim) -> Arc<GraphProgram> {
    Arc::clone(&claim.program)
}

/// **Claims seat `slot` of the one sealed graph load of this backend**, for a control that drives
/// a run from inside (C15, C33).
///
/// # Errors
/// No sealed graph load, or what [`claim`] answers.
#[cfg(test)]
pub(crate) fn claim_the_only_load(
    backend: &mut AmdBackend,
    slot: u32,
) -> Result<CardClaim, CardGraphError> {
    let generation = backend.generation();
    let seat = {
        let record = backend
            .graphs()
            .loads
            .values()
            .find(|record| record.sealed)
            .ok_or(CardGraphError::Invalid("no sealed graph load"))?;
        SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: record.security,
            device_incarnation: record.incarnation,
            model: ModelHandle::new(record.model.unwrap_or(0), generation),
            workspace: WorkspaceHandle::new(record.workspace, generation),
            slot,
            reserved: 0,
        }
    };
    claim(backend, &seat)
}

/// **Seat `slot` of every sealed graph load**, in the order the loads began (the shared-queue
/// controls of the ADR-0039 amendment of 2026-11-02).
#[cfg(test)]
pub(crate) fn sealed_seats_for_a_test(backend: &AmdBackend, slot: u32) -> Vec<SeatContextRepr> {
    let generation = backend.generation();
    backend
        .graphs()
        .loads
        .values()
        .filter(|record| record.sealed && !record.model_released && !record.workspace_released)
        .map(|record| SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: record.security,
            device_incarnation: record.incarnation,
            model: ModelHandle::new(record.model.unwrap_or(0), generation),
            workspace: WorkspaceHandle::new(record.workspace, generation),
            slot,
            reserved: 0,
        })
        .collect()
}

/// **The graph-class bytes of one executor on the backend's card** (code buffer, EOP and
/// context-save areas, granule-charged): what the load that creates an executor pays.
#[cfg(test)]
pub(crate) fn executor_charge_for_a_test(backend: &mut AmdBackend) -> Option<u64> {
    executor_bytes(backend.graph_context().ok()?.profile().cwsr_size)
}

/// **Begins a load of `head_bytes` beside seat `seat`'s load** (same device, security envelope and
/// incarnation) and shares that load's weights span, leaving it begun and unsealed: a holder of
/// the same executor that has not sealed yet (the fenced-seal control). Answers the handles and
/// the context to seal or abort it with.
///
/// # Errors
/// What `begin` and `share_weights` answer.
#[cfg(test)]
pub(crate) fn begin_beside_for_a_test(
    backend: &mut AmdBackend,
    seat: &SeatContextRepr,
    head_bytes: &[u8],
) -> Result<(ModelLoadHandle, WorkspaceHandle, ModelLoadContextRepr), CardGraphError> {
    use tenta_device::plugin::repr::SourceOperationContext;
    let device_raw = backend
        .graphs()
        .workspaces
        .get(&seat.workspace.0.raw)
        .and_then(|raw| backend.graphs().loads.get(raw))
        .map(|record| record.device)
        .ok_or(CardGraphError::Invalid("workspace"))?;
    let (head, _) =
        decode_onnx_graph_head(head_bytes, &profile_of(1)?.0, &OnnxGraphParseLimits::FIXED)
            .map_err(|_| CardGraphError::Invalid("parse"))?;
    let inputs: Vec<GraphPortRepr> = head.inputs.iter().map(port_repr).collect();
    let outputs: Vec<GraphPortRepr> = head.outputs.iter().map(|(row, _)| port_repr(row)).collect();
    let identity = hash_repr(
        &onnx_graph_identity(head_bytes).map_err(|_| CardGraphError::Invalid("identity"))?,
    )?;
    let own = profile_of(1)?.1;
    let signature = graph_signature_hash(&inputs, &outputs);
    let load = GraphLoadRepr {
        struct_size: std::mem::size_of::<GraphLoadRepr>(),
        source_artifact_hash: identity,
        source_artifact_length: head_bytes.len() as u64,
        profile: own,
        signature_hash: signature,
        snapshot_hash: graph_snapshot_hash(&identity, head_bytes.len() as u64, &own, &signature),
        seats: 1,
        max_requests: 1,
        weights_on_card_kind: tenta_device::plugin::repr::WorkspacePolicyRepr::WEIGHTS_FIT,
        reserved: 0,
        weights_on_card_value: 0,
        inputs: tenta_device::plugin::repr::SliceRepr {
            ptr: inputs.as_ptr(),
            len: inputs.len(),
        },
        outputs: tenta_device::plugin::repr::SliceRepr {
            ptr: outputs.as_ptr(),
            len: outputs.len(),
        },
    };
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: seat.security,
        device_incarnation: seat.device_incarnation,
        source_operation: SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 1,
            parent_incarnation: 1,
            row_id: 1,
            row_incarnation: 1,
            transport_incarnation: 1,
            operation_nonce: 1,
        },
    };
    let device = DeviceHandle::new(device_raw, seat.device_incarnation);
    let answer = begin(
        backend, device, &context, &identity, head_bytes, &load, &inputs, &outputs,
    )?;
    share_weights(backend, answer.load, seat.model, &context)?;
    Ok((answer.load, answer.workspace, context))
}

/// `release_workspace` of the one sealed graph load, with its own context (control C15).
#[cfg(test)]
pub(crate) fn release_the_only_workspace(backend: &mut AmdBackend) -> Result<(), CardGraphError> {
    let generation = backend.generation();
    let (workspace, context) = {
        let record = backend
            .graphs()
            .loads
            .values()
            .find(|record| record.sealed)
            .ok_or(CardGraphError::Invalid("no sealed graph load"))?;
        (
            WorkspaceHandle::new(record.workspace, generation),
            test_context(record.security, record.incarnation),
        )
    };
    release_workspace(backend, workspace, &context)
}

#[cfg(test)]
fn test_context(security: SecurityEnvelope, incarnation: u64) -> ModelLoadContextRepr {
    use tenta_device::plugin::repr::SourceOperationContext;
    ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security,
        device_incarnation: incarnation,
        source_operation: SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 1,
            parent_incarnation: 1,
            row_id: 1,
            row_incarnation: 1,
            transport_incarnation: 1,
            operation_nonce: 1,
        },
    }
}

/// The answered arena of the one sealed graph load (control C8).
#[cfg(test)]
pub(crate) fn answered_arena_of_the_only_load(backend: &AmdBackend) -> Option<u64> {
    backend
        .graphs()
        .loads
        .values()
        .find(|record| record.sealed)
        .map(|record| record.answered_arena)
}

/// **Dispatches `range` of a claimed seat's prepared plan as one batch and times it** (a
/// diagnostic, never a gate result): from the first packet's publication to the proven completion
/// of the last.
///
/// # Errors
/// What the run would answer.
#[cfg(test)]
pub(crate) fn time_dispatches_for_a_test(
    claim: &mut CardClaim,
    symbols: &Symbols,
    range: std::ops::Range<usize>,
) -> Result<Duration, CardGraphError> {
    let plan = Arc::clone(&claim.plan);
    let program = Arc::clone(&claim.program);
    let (weights, slot) = (claim.weights, claim.slot);
    let run = claim
        .run
        .as_mut()
        .ok_or(CardGraphError::Device("the run state is gone".to_owned()))?;
    let executor = claim.executor.as_mut().ok_or(CardGraphError::Device(
        "the card's graph queue is gone".to_owned(),
    ))?;
    prepare(&plan, &program, run, weights, slot, symbols)?;
    let started = std::time::Instant::now();
    let whole = range.start == 0 && range.end == plan.steps.len();
    submit(
        &plan,
        run,
        executor,
        &mut claim.in_flight,
        range,
        &[slot],
        whole,
    )?;
    Ok(started.elapsed())
}

#[cfg(test)]
thread_local! {
    /// How many times [`submit`] publishes each packet, every copy with the barrier bit (a
    /// diagnostic; 1 is the plan as it is).
    static REPEATS_FOR_A_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
}

#[cfg(test)]
fn repeat_for_a_test(packets: &mut Vec<(GraphKernel, u32, u64, bool)>) {
    let repeats = REPEATS_FOR_A_TEST.with(std::cell::Cell::get);
    if repeats > 1 {
        *packets = packets
            .iter()
            .flat_map(|&(kernel, workgroups, kernarg, _)| {
                std::iter::repeat_n((kernel, workgroups, kernarg, true), repeats)
            })
            .collect();
    }
}

/// **Dispatch `index` of a claimed seat's prepared plan published `repeats` times back to back** in
/// one batch, each with the barrier bit, the wall time of the submit and its completion wait (a
/// diagnostic: the difference between two repeat counts over their difference is the dispatch's
/// serial in-batch cost on the card, without the batch's submit and completion).
///
/// # Errors
/// What the run would answer.
#[cfg(test)]
pub(crate) fn time_repeated_dispatch_for_a_test(
    claim: &mut CardClaim,
    symbols: &Symbols,
    index: usize,
    repeats: usize,
) -> Result<Duration, CardGraphError> {
    REPEATS_FOR_A_TEST.with(|cell| cell.set(repeats));
    let elapsed = time_dispatches_for_a_test(claim, symbols, index..index + 1);
    REPEATS_FOR_A_TEST.with(|cell| cell.set(1));
    elapsed
}

/// Each dispatch's whole operation, in its `Debug` form (a diagnostic).
#[cfg(test)]
pub(crate) fn claimed_step_ops(claim: &CardClaim) -> Vec<String> {
    claim
        .plan
        .steps
        .iter()
        .map(|step| format!("{:?}", step.op))
        .collect()
}

/// Each dispatch's program, of a claimed seat's plan (a diagnostic).
#[cfg(test)]
pub(crate) fn claimed_kernels(claim: &CardClaim) -> Vec<GraphKernel> {
    claim.plan.kernels()
}

/// Each dispatch's barrier bit and its prepared workgroup count, of a claimed seat's plan (a
/// diagnostic; the workgroups are the prepared run state's, empty before the first prepare).
#[cfg(test)]
pub(crate) fn claimed_barriers_and_workgroups(claim: &CardClaim) -> (Vec<usize>, Vec<u32>) {
    (
        claim.plan.barriers(),
        claim
            .run
            .as_ref()
            .map(|run| run.workgroups.clone())
            .unwrap_or_default(),
    )
}

#[cfg(test)]
mod class_tests {
    use super::{CardGraphs, DEVICE_ALLOCATION_GRANULE_BYTES};
    use tenta_cache::device_ledger::DeviceLedger;

    /// **The graph class is a card's, with no cap of its own** (ADR-0069 step 2a; the ADR-0047
    /// amendment of 2026-12-01): each card's graph loads are charged to a `Graph` account of that
    /// card's ledger, past the 1 GiB decision S6-3 once set, another card's loads do not count
    /// against it, and a refund gives back to the card it was charged on. The account takes
    /// nothing of `P`.
    ///
    /// **Mutation.** Open one account for every card, refund on another card than the charge's, or
    /// give the account a 1 GiB cap again: an assertion below fails.
    #[test]
    fn the_graph_class_is_charged_to_the_card_the_load_lives_on() {
        const PAST_THE_OLD_CAP: u64 = 3 << 30;
        let (first, second) = (DeviceLedger::new(), DeviceLedger::new());
        let mut graphs = CardGraphs::default();
        let granule = DEVICE_ALLOCATION_GRANULE_BYTES;
        let whole = graphs
            .ask_class(1, &first, PAST_THE_OLD_CAP)
            .expect("the first card holds graphs past 1 GiB");
        graphs.hold_class(1, whole);
        let more = graphs
            .ask_class(1, &first, granule)
            .expect("and more beside them");
        graphs.hold_class(1, more);
        let other = graphs
            .ask_class(2, &second, PAST_THE_OLD_CAP)
            .expect("the second card's own class");
        graphs.hold_class(2, other);
        assert_eq!(first.backed(), PAST_THE_OLD_CAP + granule);
        assert_eq!(second.backed(), PAST_THE_OLD_CAP);
        assert_eq!(graphs.charged(), 2 * PAST_THE_OLD_CAP + granule);
        graphs.refund(1, PAST_THE_OLD_CAP);
        assert_eq!(graphs.charged_on(1), granule);
        assert_eq!(graphs.charged_on(2), PAST_THE_OLD_CAP);
        assert_eq!(first.backed(), granule);
        // a cancelled ask gives everything back; a refund past what the card holds gives what it holds
        let asked = graphs.ask_class(1, &first, granule).expect("room again");
        graphs.cancel_class(1, asked);
        graphs.refund(1, PAST_THE_OLD_CAP);
        assert_eq!(graphs.charged_on(1), 0);
        assert_eq!(first.promised(), 0);
        assert_eq!(first.accounts(), 0, "a class account is no pool account");
    }
}
