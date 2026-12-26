// =============================================================================
// File: gemma4_dflash.rs
// Description: Gemma 4 31B's DFlash drafter (z-lab/gemma-4-31B-it-DFlash) inside Gemma 4's AMD program: the
// target's hidden states captured after the six layers the drafter names, the drafter's own context keys and
// values, and the draft pass of five Qwen3 layers (four causal sliding, one full) over the target's word table
// and tied head.
//              The same drafter, its two-tap convolutions and its candidate selector, is the mixed engine's shared
//              DFlash 2 drafter (Qwen4-35B-A3B's, ADR-0016 amendment of 2026-12-09): captured inside the routed
//              stream's passes and appended on the target's own queue, drafting over the program's word table and head.
// Example: Gemma4Engine::attach_dflash, then Gemma4Engine::draft
// =============================================================================

//! **Gemma 4's DFlash drafter on AMD's dense engine** (ADR-0016 amendment of 2026-12-07).
//!
//! The drafter is a child of Gemma 4's program, not a second engine: Gemma's waves copy the residual after each
//! captured layer into [`Gemma4Drafter::capture`], and after a wave has run the drafter appends those rows to its
//! seat's context (`fc` over the six layers, `hidden_norm`, then each layer's `k_proj`/`v_proj`, key norm and
//! rotary) on its own queue. A draft gathers the raw word rows of `[anchor, mask × 15]` through Gemma's gather (no
//! embedding scale: the publisher feeds the table's rows), runs the five layers on the drafter's queue, and reads
//! the proposals through Gemma's tied head and an argmax a row. The soft-cap of the drafter's logits changes no
//! argmax, so a greedy proposal never applies it.
//!
//! The context keys and values are half precision, a block of sixteen positions at a time from one pool shared by
//! every seat (every seat's served window as records of `P`, [`GEMMA4_DRAFT_POSITIONS`] where no budget is named), a
//! block of every layer under one entry of the seat's
//! row. **A published prefix keeps the drafter's blocks of its positions** beside the target's
//! ([`Gemma4Drafter::publish`]), and a seat that attaches it adopts them ([`Gemma4Drafter::attach`]), so a seat
//! whose prompt reused a cached prefix (a chat's next turn) drafts from its first new row. A seat whose context the
//! pool cannot hold (once the handles' blocks were given back, oldest first), or whose target started past what it
//! holds (a prefix the drafter never saw), drafts nothing until it starts again from zero: its proposals are the
//! empty answer, and the target's text is the target's.
//!
//! **A draft pass carries every seat that will ask** ([`Gemma4Engine::draft`]): the host asks seat by seat, and the
//! first ask of a round drafts every seat whose last verify named its next anchor on the card (its greedy picks), the
//! others' proposals kept for their asks.
//!
//! **A chained pass captures as an ordinary step does** (ABI 44 group 41): each chained lane has its own capture, and
//! the pass's rows are appended when it is collected, so a round run chained leaves no gap in the drafter's context.
//!
//! **The mixed engine's shared drafter** ([`Feed::Passes`], Qwen4-35B-A3B's DFlash 2 drafter, ADR-0016 amendment of
//! 2026-12-09): every layer sliding (its contexts in the shared plan's rings, `ring_count`, one a seat), sixteen heads
//! over two of 128 and a block of eight, each mixer and MLP wrapped in its two-tap convolutions, proposals picked by
//! the candidate selector. It is fed inside the target's passes: tap `k` is copied where layer `k + 1`'s attention
//! read leaves its rows, and the append runs behind the pass on the target's own queue ([`Gemma4Drafter::pass_append`]),
//! so a packed prompt pass, a chunk run, a chained, deferred or verify pass all feed it in queue order. Its draft runs
//! on the target's queue too, over the program's own word table and head ([`Gemma4Drafter::draft_layers_plan`],
//! [`Gemma4Drafter::proposals_plan`]).
//!
//! **Muse Glimmer's drafter** ([`muse_geometry`], Meta's DFlash 2 drafter, ADR-0016 amendment of 2026-12-19) drafts in
//! Gemma 4's program too: its file names no windows but one radius, so every layer is cut as a sliding layer of 2,047
//! (`draft_contexts::layered_shape`) whose rows see the block's later rows ([`Program::AttentionFlashMuseDflashSeats`]),
//! each mixer and MLP in its two convolutions, its `Q4_K` projections read as the GGUF stores them by the step product
//! (laid out in groups of 32 rows at the attach), its block rows the target's raw `Q4_K` word rows, and its proposals the
//! selector's walk over the target's head `W h` before the logit scale.

use std::io;

use tenta_execution_artifact::{
    DFlashEncoding, DFlashLayout, DFlashMatrix, DFlashShape, DFlashVector,
};
use tenta_pool_runtime::draft_contexts::{
    self, DRAFT_BLOCK as BLOCK, DRAFT_REQUESTS, DraftContextImage, DraftContexts, DrafterBuffers,
    RING_BLOCKS, RINGS, RingCopy, drafter_image_bytes, ring_bytes,
};

use super::Gemma4Engine;
use crate::kernels::chunk::RowVa;
use crate::kernels::dflash::{
    CACHE_ROW, DraftRequest, SELECTOR_TOP_K, Selector, add, conv, copy, half, head_norm_rotary,
    rms, silu, vector_va,
};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{
    DispatchRunner, SubmittedPlan, attention_flash_wide_arguments, kv_append_arguments,
};
use crate::kernels::resident::{Kind, Plane};
use crate::memory::{MemoryBuffer, MemoryKind, PoolLedger, SlotArena};
use crate::submit::NativeContext;

/// **The target layers' rows one capture holds**: Gemma's widest wave, a lone prompt's wide wave
/// ([`super::GEMMA4_WIDE_WAVE_ROWS`]), which runs with the drafter attached since 2026-12-08 (its capture and append
/// take the wave's two words at once).
pub(crate) const CAPTURE_ROWS: usize = super::GEMMA4_WIDE_WAVE_ROWS;
/// **The rows a chained lane's capture holds** (lanes past zero; lane zero is the ordinary step's capture): a chained
/// pass's rows (`CHAIN_ROWS`).
const CHAINED_CAPTURE_ROWS: usize = crate::kernels::schedule::CHAIN_ROWS;
/// **Positions the drafter's context pool holds over every seat** (the shared plan's,
/// `tenta_pool_runtime::draft_contexts`).
pub(crate) const GEMMA4_DRAFT_POSITIONS: usize = draft_contexts::GEMMA4_DRAFT_POSITIONS;
/// **The whole rings a promise backs at least once any seat is promised** (AMD's row of the shared
/// `DraftContexts::ring_promise_floor`): a draft pass's seats. The key/value pool backs the card's room behind the warm-up
/// and gives a drafter extent back only from its free top, so rings backed by reach alone left a burst's promises short:
/// one R9700 serving Gemma 4 31B decoded 89.6 against 117.7 tok/s at 8 clients and 2K and refused its 64K and 120K turns
/// after the 2K cells (2026-12-10, `evidence/TF-P02-104/gemma4-31b-amd-drafter-ring-growth-20261210.md`).
const RING_PROMISE_FLOOR: usize = DRAFT_REQUESTS;
/// Workgroups one seat of the Qwen4 DFlash 2 all-seats attention takes, as a shift (kernel-forge's
/// `QWEN4_DFLASH_SEAT_SHIFT`: sixteen heads, [`KEY_SPLITS`] splits).
const STREAM_SEAT_SHIFT: u32 = 7;
/// Workgroups one seat of a pair rank's share of it takes (kernel-forge's `QWEN4_DFLASH_RANK_SEAT_SHIFT`: eight heads,
/// [`KEY_SPLITS`] splits).
const STREAM_RANK_SEAT_SHIFT: u32 = 6;
/// Key splits a head's walk is cut into (kernel-forge's `GEMMA4_DFLASH_KEY_SPLITS`).
const KEY_SPLITS: usize = 8;
/// Bytes one split of one head publishes (kernel-forge's `SPLIT_SLOT` and `SPLIT_PAIR`).
const SPLIT_SLOT_BYTES: usize = 8 * 32 * 8 * 4 + 32 * 8;

/// **Bytes one seat's split scratch takes at `heads` heads**: every head's splits' accumulators, maxima and totals, a
/// counter a head (kernel-forge's `DFLASH_SPLIT_REGION` rule).
const fn split_region(heads: usize) -> usize {
    (heads * KEY_SPLITS * SPLIT_SLOT_BYTES + heads * 4).next_multiple_of(4096)
}
/// Where the split attention reads its scratch region in a seat's record.
const SPLIT_ARGUMENT: usize = 40;
/// Bytes of one seat's record of the all-seats attention.
const SEAT_RECORD_BYTES: usize = 64;
/// Bytes of one pick's record (the selection page's).
const SELECTION_RECORD_BYTES: usize = 16;
/// **The blocks one extent of an arena holds at a key row of `kv` halves**: one allocation granule of it (the shared
/// `draft_contexts::extent_blocks_of`; Gemma 4's row of 1,024 takes `CONTEXT_EXTENT_BLOCKS`, Qwen4's DFlash 2 row of 256
/// four times as many), so an extent is charged what it holds.
const fn extent_blocks(kv: usize) -> usize {
    draft_contexts::extent_blocks_of(
        kv,
        crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES as usize,
    )
}

/// The card's allocation granule, a ring piece's rounding.
const DEVICE_GRANULE: usize = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES as usize;

/// Bytes of one extent of one arena (a layer's keys or values) at a key row of `kv` halves.
const fn extent_bytes(kv: usize) -> u64 {
    (extent_blocks(kv) * BLOCK * kv * 2) as u64
}

/// **How the drafter is fed**: by Gemma 4's waves, or inside the mixed engine's passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Feed {
    /// Gemma 4's program: a capture of its widest wave and a second one, a capture a chained lane, each wave's append
    /// on the drafter's own queue.
    Waves,
    /// **The mixed engine's routed stream**: a capture of `rows` rows (its widest pass) and a second for a pass cut at a
    /// layer's end (ABI 80: the passes run between its segments capture into the first), appended inside the pass on the
    /// target's queue, drafted on the target's queue.
    Passes(usize),
}

impl Feed {
    /// The feed of a drafter of `shape` beside a target whose passes carry at most `rows` rows.
    #[must_use]
    pub(crate) fn of(shape: &DFlashShape, rows: usize) -> Self {
        if stream_shape(shape) {
            Self::Passes(rows.max(crate::kernels::schedule::PACKED_PROMPT_ROWS))
        } else {
            Self::Waves
        }
    }
}

fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// **What one device allocation of `bytes` takes of the card**: whole allocation granules, at least a page.
const fn granule_bytes(bytes: u64) -> u64 {
    let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
    crate::kernels::qwen::allocation_bytes(bytes).div_ceil(granule) * granule
}

fn device(context: &NativeContext, bytes: usize) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(
        context,
        crate::kernels::qwen::allocation_bytes(bytes as u64),
        MemoryKind::DeviceData,
    )?;
    buffer.zero()?;
    Ok(buffer)
}

fn host(context: &NativeContext, bytes: usize) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(
        context,
        crate::kernels::qwen::allocation_bytes(bytes as u64),
        MemoryKind::HostData,
    )?;
    buffer.zero()?;
    Ok(buffer)
}

/// **Whether a drafter shape is one this module computes**: one of z-lab's Gemma 4 drafters' geometries or a pair rank's
/// share of one ([`gemma4_attention`]: the 31B's sixty-four heads of 128 over eight, the 12B's thirty-two over eight, a
/// cache row of 1,024, sliding layers of radius 2,047 and full layers with no mask, no convolution and no selector), or
/// the shared DFlash 2 geometry the mixed engine drafts with ([`stream_geometry`]).
#[must_use]
pub(crate) fn computes(shape: &DFlashShape) -> bool {
    gemma4_geometry(shape)
        || stream_shape(shape)
        || muse_geometry(shape)
        || muse_rank_geometry(shape)
}

/// **Muse Glimmer's width**, the one DFlash 2 drafter geometry that drafts in Gemma 4's program at its heads: the mixed
/// engine's DFlash 2 drafters of the same heads (Qwen 3.8 27B's, 5,120 wide) stay its own.
const MUSE_DRAFTER_WIDTH: usize = 6_656;

/// **Whether a drafter shape is Meta's Muse Glimmer DFlash 2 drafter** (ADR-0016 amendment of 2026-12-19), drafted in
/// Gemma 4's program: no windows of its own but one radius of 2,047 every layer attends under, non-causal, which the
/// shared plan cuts as sliding layers (`draft_contexts::layered_shape`); thirty-two heads of 128 over eight (a cache row
/// of 1,024), a block of sixteen, its two-tap convolutions over a power-of-two group, a selector of the top-sixteen
/// program's width, at Muse Glimmer's width.
#[must_use]
pub(crate) fn muse_geometry(shape: &DFlashShape) -> bool {
    muse_heads(shape, (32, 8))
}

/// **Whether a drafter shape is a pair rank's share of Meta's Muse Glimmer drafter** (the drafter split over a tensor
/// group by key heads, `tenta_execution_artifact::dflash_rank_shape` of [`muse_geometry`]'s shape over two cards):
/// sixteen heads of 128 over four, a cache row of 512, the rank program's geometry; everything else the whole shape's.
#[must_use]
pub(crate) fn muse_rank_geometry(shape: &DFlashShape) -> bool {
    muse_heads(shape, (16, 4))
}

/// Muse Glimmer's drafter geometry at `heads` query heads over `kv_heads` key heads of 128.
fn muse_heads(shape: &DFlashShape, (heads, kv_heads): (usize, usize)) -> bool {
    let (layered, non_causal) = draft_contexts::layered_shape(shape);
    non_causal
        && shape.radius == draft_contexts::DRAFT_RADIUS
        && draft_contexts::shared_drafter_shape(&layered)
        && shape.model_dim == MUSE_DRAFTER_WIDTH
        && shape.heads == heads
        && shape.kv_heads == kv_heads
        && shape.kv_width() == kv_heads * 128
        && shape.block_size == draft_contexts::DRAFT_BLOCK
        && shape.has_convolutions()
        && shape.conv_group.is_power_of_two()
        && shape
            .selector
            .is_some_and(|selector| selector.top_k == SELECTOR_TOP_K && selector.rank > 0)
}

/// **The planes of `layout`'s `kind` matrix `index` as the drafter's products read it**: an interleaved `Q8_0` plane
/// (the `Q8_0` products), or a GGUF drafter's `Q4_K` plane (the step product, `product::q4k_step_product`), whose rows
/// [`Gemma4Engine::attach_dflash`] lays out in groups of 32 before any product reads them.
fn drafter_plane(layout: &DFlashLayout, kind: DFlashMatrix, index: usize) -> io::Result<Plane> {
    let placed = layout
        .placed_matrix(kind, index)
        .map_err(|error| refused(error.to_string()))?;
    match placed.encoding {
        DFlashEncoding::Q8_0 => crate::kernels::dflash::q8_plane(layout, kind, index),
        DFlashEncoding::Q4K => Ok(Plane {
            offset: placed.offset as u64,
            scales: 0,
            rows: placed.rows,
            groups: placed.rows / 32,
            columns: placed.columns,
            kind: Kind::Q4,
            bytes: placed.bytes(),
            block_bytes: crate::kernels::qwen::GEMM_Q4_BLOCK_BYTES,
            group_shift: 32_u32.trailing_zeros(),
            tensor_scale: 1.0,
        }),
    }
}

/// **One product of the drafter's**: `output = activation tile · planeᵀ` over `tokens` rows of the tile, by the plane's
/// encoding (the `Q8_0` products, or the `Q4_K` step product, which keeps `d` and `dmin` in single precision).
fn gemm(
    plane: &Plane,
    output: u64,
    activation: u64,
    base: u64,
    tokens: usize,
) -> io::Result<Dispatch> {
    if plane.kind == Kind::Q4 {
        return crate::kernels::product::q4k_step_product(
            *plane,
            base + plane.offset,
            output,
            activation,
            tokens,
        );
    }
    crate::kernels::dflash::gemm(plane, output, activation, base, tokens)
}

/// **The shape a rank's share of a drafter split over `ranks` cards by key heads computes over on this backend**: the
/// shared cut's (`tenta_execution_artifact::dflash_rank_shape`), its feed-forward padded to whole pairs of 256-column
/// blocks where its projections are `Q4_K` (the step product's unit, `product::Q4K_STEP_PAIR_COLUMNS`: Muse Glimmer's
/// drafter's 9,984 columns a rank of a pair, 39 blocks, laid out as 10,240). The rows and columns past the share are zero
/// blocks of the rank's image (`DFlashLayout::rank_copies` copies nothing there): gate and up answer zero there, so
/// SwiGLU does, and down adds nothing for them.
///
/// # Errors
///
/// A group the shared cut refuses.
pub(crate) fn rank_shape_of(
    shape: &DFlashShape,
    ranks: usize,
    projections: DFlashEncoding,
) -> io::Result<DFlashShape> {
    let mut rank = tenta_execution_artifact::dflash_rank_shape(shape, ranks)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error.to_string()))?;
    if projections == DFlashEncoding::Q4K {
        rank.hidden_dim = rank
            .hidden_dim
            .next_multiple_of(crate::kernels::product::Q4K_STEP_PAIR_COLUMNS);
    }
    Ok(rank)
}

/// Read the published geometry before layering turns Muse's radius into explicit windows.
fn rank_share_of(shape: &DFlashShape) -> bool {
    gemma4_rank_geometry(shape) || muse_rank_geometry(shape)
}

/// **The rings a drafter of the layered `shape` keeps over `seats` seats**: the shared plan's
/// (`draft_contexts::ring_count`, one a seat where every layer slides), but a pair rank's share of Muse Glimmer's
/// drafter keeps [`RINGS`] at most: a dense group's rank has no ledger, so every ring is backed whole at the attach
/// ([`Gemma4Drafter::draw_contexts_on`]), and a seat that holds no ring does not draft, as beside Gemma 4's full layers.
fn rings_of(shape: &DFlashShape, seats: usize, rank_share: bool) -> usize {
    let rings = draft_contexts::ring_count(shape, seats);
    if rank_share && shape.every_layer_slides() {
        rings.min(RINGS)
    } else {
        rings
    }
}

/// **Muse Glimmer's drafter's block attention** (both programs the one non-causal program, a pair rank's share its own)
/// and its workgroups a seat as a shift, `None` another shape.
fn muse_attention(shape: &DFlashShape) -> Option<(Program, Program, u32)> {
    let program = if muse_geometry(shape) {
        Program::AttentionFlashMuseDflashSeats
    } else if muse_rank_geometry(shape) {
        Program::AttentionFlashMuseDflashRankSeats
    } else {
        return None;
    };
    Some((
        program,
        program,
        (shape.heads * KEY_SPLITS).trailing_zeros(),
    ))
}

/// **Whether a drafter shape drafts inside the mixed engine's passes**: the whole DFlash 2 geometry
/// ([`stream_geometry`]) or a pair rank's share of it ([`stream_rank_geometry`]).
#[must_use]
pub(crate) fn stream_shape(shape: &DFlashShape) -> bool {
    stream_geometry(shape) || stream_rank_geometry(shape)
}

/// **Whether a drafter shape is a pair rank's share of the DFlash 2 geometry the mixed engine's routed stream drafts
/// with** (the drafter split over a tensor group by key heads, `tenta_execution_artifact::dflash_rank_shape` of
/// [`stream_geometry`]'s shape over two cards): eight heads of 128 over one, a cache row of 128, the rank program's
/// geometry; everything else the whole shape's.
#[must_use]
pub(crate) fn stream_rank_geometry(shape: &DFlashShape) -> bool {
    draft_contexts::shared_drafter_shape(shape)
        && shape.every_layer_slides()
        && shape.heads == 8
        && shape.kv_heads == 1
        && shape.block_size.is_power_of_two()
        && shape.has_convolutions()
        && shape.conv_group.is_power_of_two()
        && shape
            .selector
            .is_some_and(|selector| selector.top_k == SELECTOR_TOP_K && selector.rank > 0)
}

fn gemma4_geometry(shape: &DFlashShape) -> bool {
    gemma4_attention(shape).is_some()
}

/// **A Gemma 4 drafter geometry's two block attention programs** (sliding, full) **and the workgroups one seat of them
/// takes, as a shift** (kernel-forge's `GEMMA4_DFLASH_SEAT_SHIFT` and its kin: the heads times [`KEY_SPLITS`] splits),
/// `None` a shape none of them computes: z-lab's Gemma 4 31B drafter (sixty-four heads over eight, a cache row of
/// 1,024) and a pair rank's share of it (thirty-two over four); z-lab's Gemma 4 12B drafter (thirty-two heads over eight,
/// the same cache row; ADR-0016 amendment of 2026-12-16) and a pair rank's share of it (sixteen over four). Every one is
/// the shared plan's shape with a block of sixteen, no convolution and no selector.
fn gemma4_attention(shape: &DFlashShape) -> Option<(Program, Program, u32)> {
    if !(draft_contexts::shared_drafter_shape(shape)
        && shape.block_size == draft_contexts::DRAFT_BLOCK
        && shape.conv_group == 0
        && shape.selector.is_none())
    {
        return None;
    }
    let programs = match (shape.heads, shape.kv_heads, shape.kv_width()) {
        (64, 8, CACHE_ROW) => (
            Program::AttentionFlashGemma4DflashSlidingSeats,
            Program::AttentionFlashGemma4DflashFullSeats,
        ),
        (32, 4, row) if row == CACHE_ROW / 2 => (
            Program::AttentionFlashGemma4DflashRankSlidingSeats,
            Program::AttentionFlashGemma4DflashRankFullSeats,
        ),
        (32, 8, CACHE_ROW) => (
            Program::AttentionFlashGemma4Dflash12bSlidingSeats,
            Program::AttentionFlashGemma4Dflash12bFullSeats,
        ),
        (16, 4, row) if row == CACHE_ROW / 2 => (
            Program::AttentionFlashGemma4Dflash12bRankSlidingSeats,
            Program::AttentionFlashGemma4Dflash12bRankFullSeats,
        ),
        _ => return None,
    };
    Some((
        programs.0,
        programs.1,
        (shape.heads * KEY_SPLITS).trailing_zeros(),
    ))
}

/// **Whether a drafter shape is a pair rank's share of one of z-lab's Gemma 4 drafters** (the drafter split over a
/// tensor group by key heads, `tenta_execution_artifact::dflash_rank_shape` of the published shape over two cards): four
/// key heads of 128, a cache row of 512 (the 31B's thirty-two heads, the 12B's sixteen), the rank programs' geometry;
/// everything else the published shape's.
#[must_use]
pub(crate) fn gemma4_rank_geometry(shape: &DFlashShape) -> bool {
    shape.kv_heads == 4 && gemma4_attention(shape).is_some()
}

/// **Whether a drafter shape is the DFlash 2 geometry the mixed engine's routed stream drafts with** (RadixArk's
/// Qwen4-35B-A3B drafter, ADR-0016 amendment of 2026-12-09): the shared plan's shape with every layer sliding, the
/// attention program's sixteen heads of 128 over two (a cache row of 256), a power-of-two block, its two-tap
/// convolutions over a power-of-two group, and a selector of the top-sixteen program's width.
#[must_use]
pub(crate) fn stream_geometry(shape: &DFlashShape) -> bool {
    draft_contexts::shared_drafter_shape(shape)
        && shape.every_layer_slides()
        && shape.heads == 16
        && shape.kv_heads == 2
        && shape.block_size.is_power_of_two()
        && shape.has_convolutions()
        && shape.conv_group.is_power_of_two()
        && shape
            .selector
            .is_some_and(|selector| selector.top_k == SELECTOR_TOP_K && selector.rank > 0)
}

/// The key row the append program writes, by the shape's width (a pair rank's share of the stream drafter, one key head
/// of 128, takes the dense group's row of 128, whose workgroup writes one key head of one position).
fn append_program(kv: usize) -> io::Result<Program> {
    if kv == 128 {
        return Ok(Program::KvAppendBatched128);
    }
    crate::kernels::dspine::dspine_append(kv)
        .ok_or_else(|| refused(format!("no append program writes a key row of {kv}")))
}

/// **A DFlash 2 layer's convolutions**: the mixer's and the MLP's coefficient planes and their two sides' taps.
struct ConvLayer {
    mixer: Plane,
    mixer_pre: u64,
    mixer_post: u64,
    mlp: Plane,
    mlp_pre: u64,
    mlp_post: u64,
}

struct DraftLayer {
    input_norm: u64,
    post_norm: u64,
    query_norm: u64,
    key_norm: u64,
    query: Plane,
    key: Plane,
    value: Plane,
    output: Plane,
    gate: Plane,
    up: Plane,
    down: Plane,
    context_key: Plane,
    context_value: Plane,
    /// The layer's attention: the sliding program for a causal layer, the full one for a layer with no mask.
    attention: Program,
    /// A DFlash 2 drafter's convolutions (`None` without them).
    conv: Option<ConvLayer>,
}

/// **The bytes of every buffer the drafter allocates on its card**: the shared table
/// (`tenta_pool_runtime::draft_contexts::DrafterBuffers`) for a wave's appends and every lane's capture (lane zero's a
/// wave, every later chained lane's a chained pass), and this backend's split scratch.
struct DeviceBuffers {
    shared: DrafterBuffers,
    split: usize,
    /// The proposal rows' logits as the head writes them: a power of two of whole tiles of rows on either engine (each
    /// head runs a tiled product over every proposal row of a pass), and on Gemma's the room of the words a draft never
    /// proposes behind them ([`LIST_ROOM`]).
    logits: usize,
}

/// **The room behind Gemma's proposal rows for the words a draft never proposes** (ADR-0016 amendment of 2026-12-16):
/// the most a shape carries, a `u32` each, whatever its own list's length, so the plan (made before the target's words
/// are read) and the load price the drafter alike.
const LIST_ROOM: usize = tenta_execution_artifact::MAX_NEVER_PROPOSED * 4;

/// **The bytes the head's rows take of a draft pass**: whole tiles over every proposal row of [`DRAFT_REQUESTS`] seats
/// (eight seats of fifteen proposals are 120 rows, whose product writes 128).
const fn proposal_logits_bytes(shape: &DFlashShape) -> usize {
    compact_rows(DRAFT_REQUESTS * (shape.block_size - 1)) * shape.vocabulary as usize * 4
}

impl DeviceBuffers {
    fn of(shape: &DFlashShape, feed: Feed) -> Self {
        let (append_rows, capture_rows) = match feed {
            // lane zero's two captures (a wave's append runs behind the next wave, [`Gemma4Drafter::append`]), then
            // every later chained lane's
            Feed::Waves => (
                CAPTURE_ROWS,
                2 * CAPTURE_ROWS
                    + (crate::kernels::whisper_runner::CHAIN_LANES - 1) * CHAINED_CAPTURE_ROWS,
            ),
            // a pass's capture and a cut pass's, which the passes between its segments leave alone, then the parked
            // lane's rows (`draft_contexts::ParkedLane`)
            Feed::Passes(rows) => (rows, draft_contexts::pass_capture_rows(rows)),
        };
        let shared = DrafterBuffers::of(shape, append_rows, capture_rows);
        let logits = match feed {
            Feed::Waves => proposal_logits_bytes(shape) + LIST_ROOM,
            Feed::Passes(_) => proposal_logits_bytes(shape),
        };
        Self {
            shared,
            split: DRAFT_REQUESTS * split_region(shape.heads),
            logits,
        }
    }
}

/// **A seat's proposals from its rows' greedy pick records** (`[token, candidates, value bits, reserved]`, the
/// `GreedyPickRepr` the pick writes): its tokens up to the first row whose pick is no proposal. A row with no candidate
/// (every element negative infinity or a masked word, the rest `NaN`), a `NaN` or negative infinite value, or a token
/// past the vocabulary (the no-token pick of a row with no number) ends the seat's proposals there: a masked word, the
/// first element of a row with no number, is never proposed.
pub(crate) fn proposals_of(records: &[[u32; 4]], vocabulary: usize) -> Vec<u32> {
    records
        .iter()
        .take_while(|[token, candidates, value, _]| {
            let value = f32::from_bits(*value);
            *candidates > 0
                && !value.is_nan()
                && value != f32::NEG_INFINITY
                && (*token as usize) < vocabulary
        })
        .map(|[token, ..]| *token)
        .collect()
}

/// **The rows the head runs over `read` proposal rows**: a power of two of whole tiles.
const fn compact_rows(read: usize) -> usize {
    let rows = read.next_power_of_two();
    if rows < BLOCK { BLOCK } else { rows }
}

/// **Where a rank's share of the drafter sums its partial with the group's**: the index in a draft pass's plan the sum
/// goes before, and the exchange it is cut as (`2l` after layer `l`'s attention output, `2l + 1` after its feed-forward).
pub(crate) type ReducePoint = (usize, usize);

/// **The drafter on one card**: its image, its queue, its context pool and its pass buffers.
pub(crate) struct Gemma4Drafter {
    runner: DispatchRunner,
    shape: DFlashShape,
    /// How the drafter is fed ([`Feed`]).
    feed: Feed,
    /// A key row's halves (`kv_heads · head_dim`), and the draft block's rows.
    kv: usize,
    block: usize,
    /// The attention's workgroups a seat as a shift, and a seat's split scratch.
    seat_shift: u32,
    split_region: usize,
    /// The append program of a key row of [`Self::kv`].
    append_program: Program,
    /// A DFlash 2 drafter's convolution coefficients (each draft row's) and its convolved rows (`None` without them).
    conv: Option<(MemoryBuffer, MemoryBuffer)>,
    /// A DFlash 2 drafter's candidate selector (`None` for an argmax drafter).
    selector: Option<Selector>,
    /// The draft block's word ids, for the mixed engine's gather.
    ids: MemoryBuffer,
    /// **The image's `Q4_K` planes still row-major as the file stores them** (a GGUF drafter's, Muse Glimmer's): laid
    /// out in groups of 32 rows by [`Gemma4Engine::attach_dflash`], once, before any product reads them.
    row_major: Vec<Plane>,
    /// **Whether this is Muse Glimmer's drafter** ([`muse_geometry`]): its block rows are the target's raw `Q4_K` word
    /// rows and its proposals the selector's walk over the target's untied head.
    muse: bool,
    /// **The shape its file names and the encoding of its projections** (Muse Glimmer's one radius is laid as sliding
    /// layers in [`Self::shape`]): the layout a rank's image is cut by.
    published: (DFlashShape, DFlashEncoding),
    /// **Whether this is a pair rank's share of a drafter split by key heads** (the rank programs' geometry): it drafts
    /// in a frame of its group.
    rank_share: bool,
    _image: std::rc::Rc<MemoryBuffer>,
    /// The seats, the served window and the capture rows it was made for (a rank's share is made for the same).
    made: (usize, usize, usize),
    layers: Vec<DraftLayer>,
    context: Vec<Plane>,
    context_norm: u64,
    output_norm: u64,
    /// Each layer's key and value blocks, `[blocks + 1][16][kv]` half precision: a fixed range backed an extent at a time
    /// ([`extent_blocks`]), each extent a record of the target card's `P` where the target draws on one budget
    /// ([`Self::draw_contexts_on`]); the extent of the last block (the one past the pool) backed at the attach.
    /// `None` for a sliding layer whose keys and values are slices of [`Self::ring_arena`].
    keys: Vec<Option<SlotArena>>,
    values: Vec<Option<SlotArena>>,
    /// **The rings' one arena where every layer slides** (the shared DFlash 2 drafter's,
    /// `draft_contexts::shared_drafter_ring_extent_blocks`): ring `k` is slot `k`, a piece of every sliding layer's keys and
    /// values of one ring, each layer's keys then its values a ring's slice after another, so one ring's record is one
    /// piece in the card's whole granules.
    ring_arena: Option<SlotArena>,
    /// **Whether each layer is a sliding one**: its keys and values are rings (`DraftContexts::ring_windows`), backed by
    /// the rings' extents and read through a seat's ring row.
    windowed: Vec<bool>,
    /// The card the arenas map on.
    card: NativeContext,
    /// Whether a refused extent was told on stderr since the last one mapped (one line a shortage).
    told_short: bool,
    table_buffer: MemoryBuffer,
    /// **The context pool's table and every seat's figures** (the shared bookkeeping).
    pub(super) contexts: DraftContexts,
    /// The target's residual after each captured layer: lane zero's `[taps][CAPTURE_ROWS][model_dim]` f32, then each
    /// later chained lane's `[taps][CHAINED_CAPTURE_ROWS][model_dim]`, then lane zero's second capture.
    pub(super) capture: MemoryBuffer,
    /// **Whether lane zero's next wave captures into its second capture**: turned at every append left in flight, so
    /// the wave behind it writes the capture the append does not read.
    second_capture: bool,
    /// **A mixed engine's pass append planned and not yet run** ([`Self::pass_append`]): its seats' contexts move only
    /// once the pass ran ([`Self::settle_pass_append`]), never at the plan, which the target may still refuse.
    pass_appended: Vec<draft_contexts::ContextAppend>,
    /// **The parked lane** (`draft_contexts::ParkedLane`, a pass-fed drafter's): one seat past its idle passes keeps
    /// its context and its taps in the capture's last [`draft_contexts::PARKED_ROWS`] rows until a draft catches it up.
    parked: draft_contexts::ParkedLane,
    /// **Counts every move of a seat's context other than an append** (a release, a cut, a let-go, an attach, an image
    /// adopted, an extent unmapped): a plan kept with an append in it (`ScheduleEngine::prebuild_chained`) names the
    /// rows its seat's context stood at, so it is submitted only where this has not moved since
    /// ([`Self::context_generation`]).
    context_generation: u64,
    /// **An ordinary step's append left in flight** ([`Self::append`]): its submission, its plan and the seats it
    /// appends to. Waited for ([`Self::settle`]) before anything else writes the drafter's tables or submits.
    in_flight: Option<(SubmittedPlan, Vec<Dispatch>, Vec<usize>)>,
    accumulated: MemoryBuffer,
    part: MemoryBuffer,
    tile: MemoryBuffer,
    key: MemoryBuffer,
    value: MemoryBuffer,
    /// The draft pass's rows: `[DRAFT_REQUESTS · 16][width]` f32 each.
    pub(super) hidden: MemoryBuffer,
    normed: MemoryBuffer,
    query: MemoryBuffer,
    attended: MemoryBuffer,
    projected: MemoryBuffer,
    gate: MemoryBuffer,
    up: MemoryBuffer,
    records: MemoryBuffer,
    split: MemoryBuffer,
    /// The proposal rows' logits, `[DRAFT_REQUESTS · 15][vocabulary]` f32, and their words and records.
    pub(super) logits: MemoryBuffer,
    pub(super) words: MemoryBuffer,
    pub(super) picks: MemoryBuffer,
    /// **Where the words a draft never proposes lie in [`Self::logits`], and their count** (ADR-0016 amendment of
    /// 2026-12-16), read by the head's mask before every row's pick; `None` where the shape names none.
    pub(super) never_proposed: Option<(u64, u32)>,
    /// The seats of the step Gemma's program runs now, run by run (set by the dense engine before a step).
    pub(super) run_seats: Vec<usize>,
    /// **The seats each of the last [`LIVE_STEPS`] steps ran**, the newest last: the live seats the drafter's line reads.
    stepped: std::collections::VecDeque<usize>,
    /// **Whether the step about to run is past the drafter's line** (set as its seats are named): its seats let their
    /// contexts go and no seat starts one.
    past_line: bool,
    /// **Whether the step about to run captures its rows for the drafter** ([`Gemma4Engine::capture_for`]): one of its
    /// seats feeds the drafter or one of its runs starts a context. A step of seats the gate let go captures nothing, so
    /// it is the step with no drafter (2026-12-09: the capture copies of every 32-row step cost 4 % of the 32-client rate
    /// on one R9700).
    captures: bool,
    /// **Steps named so far, and the step each seat's context started at** (a run from position zero): past the line a
    /// context younger than [`LIVE_STEPS`] steps is kept, so a load that fell below the line drafts from its first
    /// requests on, where the line, a maximum over the last steps, still stands past it (2026-12-09: 8 clients after 32
    /// on one R9700 never drafted, every new seat's context refused or let go in the steps the old load still counted).
    steps: usize,
    born: Vec<usize>,
    /// **The seats of the step about to run where every one of them is young**: a step of new requests alone, whose
    /// count is the live seats ([`Gemma4Engine::live_seats`]) whatever the old load's steps counted.
    fresh: Option<usize>,
}

/// The steps over which the live seats are the most any of them ran (one block of decode rows).
const LIVE_STEPS: usize = BLOCK;

/// An append left in flight finishes before the drafter's buffers and queue are given back.
impl Drop for Gemma4Drafter {
    fn drop(&mut self) {
        self.settle();
    }
}

impl Gemma4Drafter {
    /// **The bytes the drafter allocates on its card besides its image**, for the host's plan: every buffer
    /// [`Self::new`] cuts, each in whole allocation granules as the allocator takes them, its block table's granule,
    /// and its own queue's (`DispatchRunner::device_allocations`). **Its
    /// context pool is no part of it** (the coordinator's design of 2026-12-08, as vLLM's drafter layers are cache groups
    /// of the target's one pool): every extent of it is a record of the card's `P`, mapped as a seat's context grows.
    ///
    /// # Errors
    /// A geometry the block table refuses.
    pub(crate) fn device_bytes(
        shape: &DFlashShape,
        (seats, window): (usize, usize),
        feed: Feed,
    ) -> io::Result<u64> {
        let rank_share = rank_share_of(shape);
        let (shape, _) = draft_contexts::layered_shape(shape);
        let shape = &shape;
        let buffers = DeviceBuffers::of(shape, feed);
        let runner: u64 = DispatchRunner::device_allocations(DispatchRunner::kernarg_kind())
            .into_iter()
            .map(granule_bytes)
            .sum();
        let granules = |bytes: usize| granule_bytes(bytes as u64);
        // the shared plan's pass buffers and its block table (every seat's row over its served window and the rings'
        // rows, `draft_contexts::shared_drafter_bytes`), then this backend's rows: its split scratch, its head's
        // logits past the table's rows, and its queue; less the selector's rows, which this backend keeps in host
        // memory (`kernels::dflash::Selector::load`: Qwen4's drafter was priced two granules of the card past what it
        // held, its served `vram_parts` line 4,194,304 bytes over, until 2026-12-11)
        let (append_rows, capture_rows) = match feed {
            Feed::Waves => (
                CAPTURE_ROWS,
                buffers.shared.capture / (shape.target_layers.len() * shape.model_dim * 4),
            ),
            Feed::Passes(rows) => (rows, draft_contexts::pass_capture_rows(rows)),
        };
        let shared = draft_contexts::shared_drafter_bytes_with_rings(
            shape,
            (seats, window, rings_of(shape, seats, rank_share)),
            (append_rows, capture_rows),
            granules,
        )?;
        let in_host = [buffers.shared.selector_hidden, buffers.shared.candidates]
            .into_iter()
            .filter(|bytes| *bytes > 0)
            .map(granules)
            .sum::<u64>();
        Ok(shared + granules(buffers.split) + granules(buffers.logits)
            - granules(buffers.shared.logits)
            - in_host
            + runner)
    }

    /// **The bytes of `P` one drafting seat's ring takes on the mixed engine** (the ring rule of 2026-11-19: what a request
    /// that may draft asks room for beside its promise): the piece of its own a ring is backed in, every sliding layer's
    /// keys and values of one ring in the card's whole granules (`draft_contexts::shared_drafter_seat_record_bytes`), as
    /// [`Self::map_extent`] maps it.
    /// `None` for a drafter that is not the mixed engine's ([`stream_geometry`]: Gemma 4's contexts are promised with
    /// their seat's blocks on the dense engine).
    #[must_use]
    pub(crate) fn seat_ring_record_bytes(shape: &DFlashShape) -> Option<u64> {
        // (Muse Glimmer's drafter, every layer a ring of its radius, maps a ring a seat as the mixed engine's does)
        if !(stream_shape(shape) || muse_geometry(shape)) {
            return None;
        }
        let (shape, _) = draft_contexts::layered_shape(shape);
        draft_contexts::shared_drafter_seat_record_bytes(&shape, DEVICE_GRANULE)
    }

    /// **The bytes a drafter whose every layer slides backs whole beside a target that backs its own pool whole** (a rank
    /// of a dense tensor group, where [`Self::draw_contexts_on`] has no ledger and maps every ring at the attach): every
    /// ring's piece of the rings' one arena, as [`Self::new`] reserves it for `seats` seats of a served window of `window`
    /// positions; zero for a drafter with full layers (its pool is [`Self::context_pool_bytes`]).
    ///
    /// # Errors
    ///
    /// A window the context table refuses.
    pub(crate) fn rings_backed_whole_bytes(
        shape: &DFlashShape,
        seats: usize,
        window: usize,
    ) -> io::Result<u64> {
        let rank_share = rank_share_of(shape);
        let (shape, _) = draft_contexts::layered_shape(shape);
        let Some(piece) = draft_contexts::shared_drafter_ring_extent_blocks(&shape, DEVICE_GRANULE)
        else {
            return Ok(0);
        };
        let kv = shape.kv_width();
        let mut contexts = DraftContexts::new(seats, window, kv)?;
        contexts.size_by_need()?;
        contexts.back_in_extents(extent_blocks(kv))?;
        contexts.ring_windows(rings_of(&shape, seats, rank_share));
        contexts.ring_extent_blocks(piece);
        Ok(contexts.ring_pool_extents() as u64 * (piece * BLOCK * kv * 2) as u64)
    }

    /// **The bytes its context pool takes backed whole**: every extent of every layer's keys and values (beside a target
    /// that backs its own pool whole at the cut, where no extent is a record of `P`).
    /// A drafter whose every layer slides (the mixed engine's) attaches only beside a target under one budget, where
    /// every extent is a record of `P`: none here.
    #[must_use]
    pub(crate) fn context_pool_bytes(shape: &DFlashShape) -> u64 {
        let (shape, _) = draft_contexts::layered_shape(shape);
        let shape = &shape;
        if shape.every_layer_slides() {
            return 0;
        }
        let kv = shape.kv_width();
        shape
            .windows
            .iter()
            .map(|window| {
                2 * Self::arena_slots(shape, window.is_some(), RINGS) as u64 * extent_bytes(kv)
            })
            .sum()
    }

    /// **The extents a layer's keys (or values) take backed whole**: the whole-backed pool's
    /// (`draft_contexts::GEMMA4_DRAFT_POSITIONS`) for a full layer, `rings` rings' for a sliding one
    /// (`DraftContexts::ring_windows`: the sliding layers keep only their window).
    fn arena_slots(shape: &DFlashShape, sliding: bool, rings: usize) -> usize {
        let kv = shape.kv_width();
        let bytes = if sliding {
            rings * ring_bytes(kv)
        } else {
            draft_contexts::context_arena_bytes(kv)
        };
        (bytes as u64).div_ceil(extent_bytes(kv)) as usize
    }

    /// **Cuts the drafter on `context`'s card** over `seats` seats of a served window of `window` positions, from
    /// its image (already on the card) laid out for `shape`, and the image's host `tables` (a selector's codebooks,
    /// empty without one), fed as [`Feed::of`] says for a target whose passes carry at most `rows` rows.
    pub(crate) fn new(
        context: &NativeContext,
        (shape, projections): (DFlashShape, DFlashEncoding),
        (image, tables): (std::rc::Rc<MemoryBuffer>, Vec<u8>),
        (seats, window, rows): (usize, usize, usize),
    ) -> io::Result<Self> {
        if !computes(&shape) {
            return Err(refused(
                "the drafter is neither a Gemma 4 DFlash geometry (the 31B's sixty-four heads of 128 over eight or the \
                 12B's thirty-two over eight, layers of radius 2047 or no mask, no convolution) nor the shared DFlash 2 geometry (every layer sliding, \
                 sixteen heads of 128 over two, its convolutions and a selector of sixteen) nor Muse Glimmer's (one radius \
                 of 2047, non-causal, thirty-two heads of 128 over eight, its convolutions and a selector of sixteen)",
            ));
        }
        // (the image is laid out by the shape its file names; the plan cuts Muse Glimmer's every layer as a ring)
        let layout = DFlashLayout::with_projections(&shape, projections)
            .map_err(|error| refused(error.to_string()))?;
        let muse = muse_attention(&shape);
        let published = (shape.clone(), projections);
        let rank_share = rank_share_of(&shape);
        let (shape, _) = draft_contexts::layered_shape(&shape);
        let feed = Feed::of(&shape, rows);
        // (a pair rank's share of Gemma 4's drafter runs the rank programs at its four key heads)
        let gemma = gemma4_attention(&shape).or(muse);
        let kv = shape.kv_width();
        let block = shape.block_size;
        let base = image.va();
        let mut layers = Vec::with_capacity(shape.layers);
        for (layer, window) in shape.windows.iter().enumerate() {
            let plane = |kind| drafter_plane(&layout, kind, layer);
            let vector = |kind| vector_va(base, &layout, kind, layer);
            layers.push(DraftLayer {
                input_norm: vector(DFlashVector::PreMixerNorm)?,
                post_norm: vector(DFlashVector::PreMlpNorm)?,
                query_norm: vector(DFlashVector::QueryNorm)?,
                key_norm: vector(DFlashVector::KeyNorm)?,
                query: plane(DFlashMatrix::Query)?,
                key: plane(DFlashMatrix::Key)?,
                value: plane(DFlashMatrix::Value)?,
                output: plane(DFlashMatrix::Output)?,
                gate: plane(DFlashMatrix::Gate)?,
                up: plane(DFlashMatrix::Up)?,
                down: plane(DFlashMatrix::Down)?,
                context_key: plane(DFlashMatrix::ContextKey)?,
                context_value: plane(DFlashMatrix::ContextValue)?,
                attention: match (feed, window, gemma) {
                    (Feed::Passes(_), ..) if stream_rank_geometry(&shape) => {
                        Program::AttentionFlashQwen4DflashRankSlidingSeats
                    }
                    (Feed::Passes(_), ..) => Program::AttentionFlashQwen4DflashSlidingSeats,
                    (Feed::Waves, Some(_), Some((sliding, ..))) => sliding,
                    (Feed::Waves, None, Some((_, full, _))) => full,
                    (Feed::Waves, _, None) => {
                        return Err(refused(
                            "a Gemma 4 drafter's waves name no attention program of its geometry",
                        ));
                    }
                },
                conv: if shape.has_convolutions() {
                    Some(ConvLayer {
                        mixer: plane(DFlashMatrix::MixerConv)?,
                        mixer_pre: vector(DFlashVector::MixerPreConv)?,
                        mixer_post: vector(DFlashVector::MixerPostConv)?,
                        mlp: plane(DFlashMatrix::MlpConv)?,
                        mlp_pre: vector(DFlashVector::MlpPreConv)?,
                        mlp_post: vector(DFlashVector::MlpPostConv)?,
                    })
                } else {
                    None
                },
            });
        }
        let context_planes = (0..shape.target_layers.len())
            .map(|index| drafter_plane(&layout, DFlashMatrix::Context, index))
            .collect::<io::Result<Vec<_>>>()?;
        // the `Q4_K` planes the attach lays out (each once: the context key and value planes may be a layer's own)
        let mut row_major: Vec<Plane> = Vec::new();
        for plane in layers
            .iter()
            .flat_map(|layer: &DraftLayer| {
                [
                    layer.query,
                    layer.key,
                    layer.value,
                    layer.output,
                    layer.gate,
                    layer.up,
                    layer.down,
                    layer.context_key,
                    layer.context_value,
                ]
            })
            .chain(context_planes.iter().copied())
            .filter(|plane| plane.kind == Kind::Q4)
        {
            if !row_major.iter().any(|laid| laid.offset == plane.offset) {
                row_major.push(plane);
            }
        }
        let context_norm = vector_va(base, &layout, DFlashVector::ContextNorm, 0)?;
        let output_norm = vector_va(base, &layout, DFlashVector::OutputNorm, 0)?;
        let mut contexts = DraftContexts::new(seats, window, kv)?;
        contexts.size_by_need()?;
        contexts.back_in_extents(extent_blocks(kv))?;
        // (the rings the shared plan sizes: `RINGS` beside a full layer, their pool's extents a granule of a layer's keys
        // each, as the table's; a seat's each where every layer slides, each ring a piece of its own over every layer)
        let rings = rings_of(&shape, seats, rank_share);
        contexts.ring_windows(rings);
        let piece = draft_contexts::shared_drafter_ring_extent_blocks(&shape, DEVICE_GRANULE);
        contexts.ring_extent_blocks(piece.unwrap_or(extent_blocks(kv)));
        contexts.ring_promise_floor(RING_PROMISE_FLOOR);
        let table_bytes = contexts.table_bytes();
        let mut table_buffer = device(context, table_bytes.len())?;
        table_buffer.write(0, &table_bytes)?;
        let buffers = DeviceBuffers::of(&shape, feed);
        let sizes = buffers.shared;
        let mut logits = device(context, buffers.logits)?;
        // the words a draft never proposes, in the room behind the head's rows (each row's mask reads the whole list)
        let never_proposed = if shape.never_proposed.is_empty() {
            None
        } else {
            if shape.never_proposed.len() > tenta_execution_artifact::MAX_NEVER_PROPOSED
                || feed != Feed::Waves
            {
                return Err(refused(
                    "the drafter names more words it never proposes than its room holds, or drafts in passes",
                ));
            }
            let bytes: Vec<u8> = shape
                .never_proposed
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            let at = proposal_logits_bytes(&shape);
            logits.write(at, &bytes)?;
            let count = u32::try_from(shape.never_proposed.len()).map_err(|_| {
                refused("the drafter names more words it never proposes than a count holds")
            })?;
            Some((at as u64, count))
        };
        let split = buffers.split;
        let draft_rows = DRAFT_REQUESTS * block;
        let selector = Selector::load(context, &layout, &shape, tables, draft_rows)?;
        let conv = if shape.has_convolutions() {
            Some((
                device(context, sizes.conv_kernels)?,
                device(context, sizes.convolved)?,
            ))
        } else {
            None
        };
        // (each arena reserved whole and backed by none: every extent is mapped when a context or a ring takes it)
        let windowed: Vec<bool> = shape.windows.iter().map(Option::is_some).collect();
        let mut keys = Vec::with_capacity(shape.layers);
        let mut values = Vec::with_capacity(shape.layers);
        // (where each ring is a piece over every sliding layer, the sliding layers' keys and values are slices of the
        // rings' one arena, a piece a slot)
        let ring_arena = match piece {
            Some(blocks) => Some(SlotArena::reserve(
                context,
                contexts.ring_pool_extents(),
                (blocks * BLOCK * kv * 2) as u64,
            )?),
            None => None,
        };
        for &sliding in &windowed {
            // the full layers address every seat's served window (`DraftContexts::size_by_need`), the sliding ones a ring
            let slots = if sliding {
                contexts.ring_pool_extents()
            } else {
                (contexts.arena_bytes(kv) as u64).div_ceil(extent_bytes(kv)) as usize
            };
            if sliding && ring_arena.is_some() {
                keys.push(None);
                values.push(None);
                continue;
            }
            keys.push(Some(SlotArena::reserve(context, slots, extent_bytes(kv))?));
            values.push(Some(SlotArena::reserve(context, slots, extent_bytes(kv))?));
        }
        let (seat_shift, split_region) = match feed {
            Feed::Waves => (
                gemma.map_or(0, |(.., shift)| shift),
                split_region(shape.heads),
            ),
            Feed::Passes(_) if stream_rank_geometry(&shape) => {
                (STREAM_RANK_SEAT_SHIFT, split_region(shape.heads))
            }
            Feed::Passes(_) => (STREAM_SEAT_SHIFT, split_region(shape.heads)),
        };
        Ok(Self {
            runner: DispatchRunner::open_on(context.clone())?,
            feed,
            kv,
            block,
            seat_shift,
            split_region,
            append_program: append_program(kv)?,
            conv,
            selector,
            ids: host(context, draft_rows * 4)?,
            row_major,
            muse: muse.is_some(),
            published,
            rank_share,
            capture: device(context, sizes.capture)?,
            second_capture: false,
            pass_appended: Vec::new(),
            parked: draft_contexts::ParkedLane::default(),
            context_generation: 0,
            in_flight: None,
            accumulated: device(context, sizes.accumulated)?,
            part: device(context, sizes.part)?,
            tile: device(context, sizes.tile)?,
            key: device(context, sizes.key)?,
            value: device(context, sizes.value)?,
            hidden: device(context, sizes.hidden)?,
            normed: device(context, sizes.normed)?,
            query: device(context, sizes.query)?,
            attended: device(context, sizes.attended)?,
            projected: device(context, sizes.projected)?,
            gate: device(context, sizes.gate)?,
            up: device(context, sizes.up)?,
            records: host(context, shape.layers * DRAFT_REQUESTS * SEAT_RECORD_BYTES)?,
            split: device(context, split)?,
            logits,
            words: host(context, DRAFT_REQUESTS * BLOCK * 4)?,
            picks: host(context, DRAFT_REQUESTS * BLOCK * SELECTION_RECORD_BYTES)?,
            never_proposed,
            contexts,
            run_seats: Vec::new(),
            captures: true,
            steps: 0,
            born: Vec::new(),
            fresh: None,
            stepped: std::collections::VecDeque::with_capacity(LIVE_STEPS),
            past_line: false,
            layers,
            context: context_planes,
            context_norm,
            output_norm,
            keys,
            values,
            ring_arena,
            windowed,
            card: context.clone(),
            told_short: false,
            table_buffer,
            shape,
            _image: image,
            made: (seats, window, rows),
        })
    }

    /// **The context pool draws on `ledger` from now on** (the target card's one byte budget, at the attach): the extent
    /// past the pool (its last block's) is mapped now and every other as a context takes it. Beside a target with no budget
    /// the whole pool is backed now.
    ///
    /// # Errors
    ///
    /// An extent the card refuses (the attach is then refused, nothing of the pool left mapped).
    pub(crate) fn draw_contexts_on(&mut self, ledger: Option<PoolLedger>) -> io::Result<()> {
        let ledgered = ledger.is_some();
        if let Some(ledger) = ledger {
            for arena in self.arenas_mut() {
                arena.draw_on(ledger.clone());
            }
        }
        // (the pool and the block past it, never the arena's reach past them)
        let pool_end = self
            .contexts
            .arena_extents(extent_blocks(self.kv))
            .min(self.group_slots(false));
        let whole = Self::arena_slots(&self.shape, false, 0).min(pool_end);
        for ring in [false, true] {
            let slots = self.group_slots(ring);
            // under a budget the table's extent past its pool is mapped now (a ring row names no block past its ring);
            // beside a target with no budget the table's first `GEMMA4_DRAFT_POSITIONS` are backed whole, and every ring
            let (first, last) = match (ledgered, ring) {
                (true, false) => (self.contexts.pool_extents(), pool_end),
                (true, true) => (slots, slots),
                (false, false) => (0, whole),
                (false, true) => (0, slots),
            };
            for extent in first..last {
                if let Err(error) = self.map_extent(extent, ring) {
                    self.unmap_extents(0..self.group_slots(false), false);
                    self.unmap_extents(0..self.group_slots(true), true);
                    return Err(error);
                }
            }
        }
        if !ledgered {
            self.contexts.grow_to(whole)?;
            let rings: Vec<usize> = (0..self.group_slots(true)).collect();
            self.contexts.ring_backed(&rings);
        }
        Ok(())
    }

    /// **The pool's memory given back at the detach**: every extent unmapped and the ledger drawn on no more.
    fn give_back_contexts(&mut self) {
        self.context_moved();
        self.parked = draft_contexts::ParkedLane::default();
        let _ = self.contexts.shrink_to(0);
        let rings: Vec<usize> = (0..self.group_slots(true)).collect();
        let _ = self.contexts.ring_given_back(&rings);
        self.unmap_extents(0..self.group_slots(false), false);
        self.unmap_extents(0..self.group_slots(true), true);
        for arena in self.arenas_mut() {
            arena.undraw();
        }
    }

    /// Whether layer `layer`'s keys and values are rings.
    fn ringed(&self, layer: usize) -> bool {
        self.contexts.rings() && self.windowed.get(layer).copied().unwrap_or(false)
    }

    /// Every arena, the rings' one among them.
    fn arenas_mut(&mut self) -> impl Iterator<Item = &mut SlotArena> {
        self.keys
            .iter_mut()
            .chain(self.values.iter_mut())
            .flatten()
            .chain(self.ring_arena.as_mut())
    }

    /// **Where block zero of layer `layer`'s keys (`values`: its values) lies**: its own arena's, or its slice of the
    /// rings' one arena (the sliding layers before it, keys and values each, a ring's slice apart).
    fn layer_va(&self, layer: usize, values: bool) -> u64 {
        let own = if values { &self.values } else { &self.keys };
        if let Some(arena) = own.get(layer).and_then(Option::as_ref) {
            return arena.va();
        }
        let before = (0..layer).filter(|&other| self.ringed(other)).count();
        self.ring_arena.as_ref().map_or(0, |arena| {
            arena.va() + ((2 * before + usize::from(values)) * ring_bytes(self.kv)) as u64
        })
    }

    /// The extents the arenas of one group (`ring`: the sliding layers' rings, else the table's layers) are reserved in.
    fn group_slots(&self, ring: bool) -> usize {
        if ring && let Some(arena) = self.ring_arena.as_ref() {
            return arena.slots();
        }
        (0..self.keys.len())
            .find(|&layer| self.ringed(layer) == ring)
            .and_then(|layer| self.keys[layer].as_ref())
            .map_or(0, SlotArena::slots)
    }

    /// The arenas of one group: each layer's keys and values.
    fn group_arenas(&self, ring: bool) -> usize {
        2 * (0..self.keys.len())
            .filter(|&layer| self.ringed(layer) == ring)
            .count()
    }

    /// Maps extent `extent` of every arena of one group, zeroed (a fresh piece is not promised zero, and a masked row's
    /// value must be finite); none where one refuses.
    fn map_extent(&mut self, extent: usize, ring: bool) -> io::Result<()> {
        let card = self.card.clone();
        if ring && let Some(arena) = self.ring_arena.as_mut() {
            return match arena.map(&card, extent).and_then(|_| arena.zero(extent)) {
                Ok(()) => Ok(()),
                Err(error) => {
                    let _ = arena.unmap(&card, extent);
                    Err(error)
                }
            };
        }
        for layer in 0..self.keys.len() {
            if self.ringed(layer) != ring {
                continue;
            }
            for values in [false, true] {
                let arena = if values {
                    &mut self.values[layer]
                } else {
                    &mut self.keys[layer]
                };
                let Some(arena) = arena.as_mut() else {
                    continue;
                };
                if let Err(error) = arena.map(&card, extent).and_then(|_| arena.zero(extent)) {
                    self.unmap_extents(extent..extent + 1, ring);
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// Unmaps `extents` of every arena of one group (a slot with no memory is passed over).
    fn unmap_extents(&mut self, extents: std::ops::Range<usize>, ring: bool) {
        if !extents.is_empty() {
            self.context_moved();
            self.parked = draft_contexts::ParkedLane::default();
        }
        let card = self.card.clone();
        if ring && let Some(arena) = self.ring_arena.as_mut() {
            for extent in extents {
                let _ = arena.unmap(&card, extent);
            }
            return;
        }
        for layer in 0..self.keys.len() {
            if self.ringed(layer) != ring {
                continue;
            }
            for extent in extents.clone() {
                for arena in [&mut self.keys[layer], &mut self.values[layer]]
                    .into_iter()
                    .flatten()
                {
                    let _ = arena.unmap(&card, extent);
                }
            }
        }
    }

    /// **Maps the table's extents `from..to`** as far as the budget maps them; the extents backed after.
    fn back_extents(&mut self, from: usize, to: usize, tell: bool) -> usize {
        let mut backed = from;
        for extent in from..to {
            match self.map_extent(extent, false) {
                Ok(()) => {
                    backed = extent + 1;
                    self.told_short = false;
                }
                Err(error) => {
                    if tell && !self.told_short {
                        eprintln!(
                            "tenta-backend-amd gemma4_drafter_extent_short ring=false backed={from} wanted={} {error}",
                            to - from
                        );
                        self.told_short = true;
                    }
                    break;
                }
            }
        }
        backed
    }

    /// **Maps the ring extents `extents`** in order, as far as the budget maps them (the first refused stops it); the
    /// extents mapped, told to the shared plan.
    fn back_ring_extents(&mut self, extents: &[usize], tell: bool) -> Vec<usize> {
        let mut backed = Vec::with_capacity(extents.len());
        for &extent in extents {
            match self.map_extent(extent, true) {
                Ok(()) => {
                    backed.push(extent);
                    self.told_short = false;
                }
                Err(error) => {
                    if tell && !self.told_short {
                        eprintln!(
                            "tenta-backend-amd gemma4_drafter_extent_short ring=true backed={} wanted={} {error}",
                            self.contexts.ring_backed_extents(),
                            extents.len() - backed.len()
                        );
                        self.told_short = true;
                    }
                    break;
                }
            }
        }
        self.contexts.ring_backed(&backed);
        backed
    }

    /// **Backs the extents `wanted` more blocks and `rings` more ring blocks take past the free ones** (the shared counts,
    /// `DraftContexts::extents_for` and `DraftContexts::ring_extents_for`), as far as the budget maps them: a refused
    /// extent leaves the pool where it stood, and a context that finds no block drafts nothing (the target's blocks come
    /// first).
    fn back_blocks(&mut self, wanted: usize, rings: usize) {
        let extents = self.contexts.extents_for(wanted);
        if extents > 0 {
            let from = self.contexts.backed_extents();
            let backed = self.back_extents(from, from + extents, true);
            let _ = self.contexts.grow_to(backed);
        }
        let extents = self.contexts.ring_extents_for(rings);
        if !extents.is_empty() {
            self.back_ring_extents(&extents, true);
        }
    }

    /// **Backs the extents the promised seats' contexts and rings take** (`promised`, each seat's promised positions; the
    /// shared `DraftContexts::promised_extents` and `DraftContexts::ring_promised_extents`), at the promise and not in a
    /// pass, so no round the gate prices maps memory. `false` where an extent the budget refuses stopped it (the extents
    /// mapped before it stay).
    pub(crate) fn back_promised(&mut self, promised: impl IntoIterator<Item = usize>) -> bool {
        let promised: Vec<usize> = promised.into_iter().collect();
        let wanted = self.contexts.promised_extents(promised.iter().copied());
        let from = self.contexts.backed_extents();
        let backed = self.back_extents(from, wanted.max(from), false);
        let _ = self.contexts.grow_to(backed);
        let mut whole = backed >= wanted;
        let wanted = self
            .contexts
            .ring_promised_extents(promised.iter().copied());
        let extents = self.contexts.ring_extents_to(wanted);
        let backed = self.back_ring_extents(&extents, false);
        whole &= backed.len() == extents.len();
        whole
    }

    /// **Gives back the backed extents past `keep` spare ones that no block or ring holds**, from the top of each group;
    /// the extents given.
    pub(crate) fn give_back_spare_extents(&mut self, keep: usize) -> usize {
        let mut given = 0;
        let spare = self.contexts.spare_extents(keep);
        let backed = self.contexts.backed_extents();
        if spare > 0 && self.contexts.shrink_to(backed - spare).is_ok() {
            self.unmap_extents(backed - spare..backed, false);
            given += spare;
        }
        let spare = self.contexts.ring_spare_extents(keep);
        if !spare.is_empty() && self.contexts.ring_given_back(&spare).is_ok() {
            for &extent in &spare {
                self.unmap_extents(extent..extent + 1, true);
            }
            given += spare.len();
        }
        given
    }

    /// The bytes of `P` one extent of every arena of one group takes (in the ledger's granules).
    fn extent_charge(&self, ring: bool) -> u64 {
        if ring && let Some(arena) = self.ring_arena.as_ref() {
            return arena.slot_charge();
        }
        self.group_arenas(ring) as u64
            * self
                .keys
                .iter()
                .flatten()
                .next()
                .map_or(0, SlotArena::slot_charge)
    }

    /// **The bytes of `P` the promised seats' contexts still want mapped** (`promised`, each seat's promised positions;
    /// the shared `DraftContexts::promised_extents` and `DraftContexts::ring_promised_extents`): the extents they need
    /// past those backed, in each group. Zero for a pool backed whole.
    pub(crate) fn record_bytes_wanted(&self, promised: impl IntoIterator<Item = usize>) -> u64 {
        let promised: Vec<usize> = promised.into_iter().collect();
        let table = self
            .contexts
            .promised_extents(promised.iter().copied())
            .saturating_sub(self.contexts.backed_extents());
        let rings = self
            .contexts
            .ring_promised_extents(promised.iter().copied())
            .saturating_sub(self.contexts.ring_backed_extents());
        table as u64 * self.extent_charge(false) + rings as u64 * self.extent_charge(true)
    }

    /// The bytes of `P` the backed extents no block or ring holds take (a room road's to give back).
    pub(crate) fn spare_context_bytes(&self) -> u64 {
        self.contexts.spare_extents(0) as u64 * self.extent_charge(false)
            + self.contexts.ring_spare_extents(0).len() as u64 * self.extent_charge(true)
    }

    /// **Where lane `lane`'s capture of tap `index` begins**, and the rows it holds.
    fn capture_slot(&self, index: usize, lane: usize) -> (u64, usize) {
        let row = self.shape.model_dim * 4;
        let taps = self.shape.target_layers.len();
        if let Feed::Passes(rows) = self.feed {
            // a pass's capture (lane zero) or a cut pass's (lane one), appended on the target's queue behind the pass
            return (
                self.capture.va() + ((lane * taps + index) * rows * row) as u64,
                rows,
            );
        }
        if lane == 0 {
            let second = if self.second_capture {
                taps * CAPTURE_ROWS * row
                    + (crate::kernels::whisper_runner::CHAIN_LANES - 1)
                        * taps
                        * CHAINED_CAPTURE_ROWS
                        * row
            } else {
                0
            };
            return (
                self.capture.va() + (second + index * CAPTURE_ROWS * row) as u64,
                CAPTURE_ROWS,
            );
        }
        let at =
            taps * CAPTURE_ROWS * row + ((lane - 1) * taps + index) * CHAINED_CAPTURE_ROWS * row;
        (self.capture.va() + at as u64, CHAINED_CAPTURE_ROWS)
    }

    /// **The capture slot of target layer `ordinal` on lane `lane`** (zero an ordinary step's, a chained pass's own
    /// lane otherwise), where the drafter reads that layer's output, and the rows it holds: `None` a layer it does not
    /// read.
    pub(super) fn tap(&self, ordinal: usize, lane: usize) -> Option<(u64, usize)> {
        let index = draft_contexts::tap_index(&self.shape, ordinal)?;
        Some(self.capture_slot(index, lane))
    }

    /// **Where the mixed engine's pass copies target layer `ordinal`'s tap** (the rows layer `ordinal + 1`'s attention
    /// reads), a cut pass's in its own capture, and the rows it holds: `None` for a layer the drafter does not read, or a
    /// drafter Gemma's waves feed.
    pub(crate) fn pass_tap(&self, ordinal: usize, cut: bool) -> Option<(u64, usize)> {
        if !matches!(self.feed, Feed::Passes(_)) {
            return None;
        }
        let index = draft_contexts::tap_index(&self.shape, ordinal)?;
        Some(self.capture_slot(index, usize::from(cut)))
    }

    /// **Whether the drafter captures passes of `rows` rows**: a drafter fed by passes as wide as them.
    pub(crate) fn captures_pass(&self, rows: usize) -> bool {
        matches!(self.feed, Feed::Passes(wide) if rows <= wide)
    }

    /// The drafter's shape.
    /// The card this drafter lies on.
    pub(crate) fn card(&self) -> &NativeContext {
        &self.card
    }

    /// The seats, the served window and the capture rows this drafter was made for.
    pub(crate) fn made_for(&self) -> (usize, usize, usize) {
        self.made
    }

    /// **A rank's image cut out of this drafter's image on its card** (the drafter split by key heads,
    /// `tenta_execution_artifact::DFlashLayout::rank_copies`): every copy's range read through a host window on this
    /// drafter's own queue and placed at its destination in an image of `bytes`, zero wherever no copy lands. A copy
    /// from past the card's part (a selector's codebooks, host tables the load keeps) is read from those tables.
    ///
    /// # Errors
    ///
    /// A copy past either image, a host window the card refuses, or a copy that faulted.
    pub(crate) fn cut_rank_image(
        &mut self,
        copies: &[tenta_execution_artifact::DFlashCopy],
        bytes: usize,
    ) -> io::Result<Vec<u8>> {
        // (the layout the image was laid by: the shape its file names in its own encoding, never the layered shape read
        // as `Q8_0`, whose card part is wider than a `Q4_K` image's)
        let (published, projections) = &self.published;
        let device =
            tenta_execution_artifact::DFlashLayout::with_projections(published, *projections)
                .map_err(|error| refused(error.to_string()))?
                .device_bytes();
        let (on_card, on_host): (Vec<_>, Vec<_>) =
            copies.iter().partition(|copy| copy.source < device);
        let mut cut = self.cut_card_copies(&on_card, bytes)?;
        if !on_host.is_empty() {
            let tables = self
                .selector
                .as_ref()
                .map(Selector::host_tables)
                .ok_or_else(|| {
                    refused("a copy past the card's part of a drafter with no host tables")
                })?;
            for copy in on_host {
                let from = copy.source - device;
                let source = tables
                    .get(from..from + copy.length)
                    .ok_or_else(|| refused("a copy past the drafter's host tables"))?;
                cut.get_mut(copy.destination..copy.destination + copy.length)
                    .ok_or_else(|| refused("a copy past the rank's drafter image"))?
                    .copy_from_slice(source);
            }
        }
        Ok(cut)
    }

    /// The copies of [`Self::cut_rank_image`] that read the card's part of the image.
    fn cut_card_copies(
        &mut self,
        copies: &[&tenta_execution_artifact::DFlashCopy],
        bytes: usize,
    ) -> io::Result<Vec<u8>> {
        const STREAM_BYTES: usize = 64 << 20;
        let quad = crate::kernels::chunk::COPY_QUAD_BYTES;
        let widest = copies
            .iter()
            .map(|copy| copy.length.next_multiple_of(quad))
            .max()
            .unwrap_or(0);
        let window = STREAM_BYTES.max(widest);
        let staging = host(&self.card, window)?;
        let image = self._image.va();
        let mut cut = Vec::new();
        cut.try_reserve_exact(bytes)
            .map_err(|error| io::Error::other(format!("a rank's drafter image: {error}")))?;
        cut.resize(bytes, 0);
        let mut next = 0;
        while next < copies.len() {
            let first = next;
            let (mut list, mut at) = (Vec::new(), 0);
            while let Some(copy) = copies.get(next) {
                let padded = copy.length.next_multiple_of(quad);
                if at + padded > window {
                    break;
                }
                list.push((
                    staging.va() + at as u64,
                    image + copy.source as u64,
                    copy.length,
                ));
                at += padded;
                next += 1;
            }
            self.runner
                .submit(&crate::kernels::stage::copy_list(&list))?;
            let mut offset = 0;
            for copy in &copies[first..next] {
                let into = cut
                    .get_mut(copy.destination..copy.destination + copy.length)
                    .ok_or_else(|| refused("a copy past the rank's drafter image"))?;
                staging.read(offset, into)?;
                offset += copy.length.next_multiple_of(quad);
            }
        }
        Ok(cut)
    }

    pub(crate) fn shape(&self) -> &DFlashShape {
        &self.shape
    }

    /// **The shape its file names and its projections' encoding**: the layout a rank's image is cut by.
    pub(crate) fn published(&self) -> &(DFlashShape, DFlashEncoding) {
        &self.published
    }

    /// **Whether a rank's image may be cut out of this drafter's**: a pair rank's share is cut no further, and a `Q4_K`
    /// image whose planes the attach laid out in groups of 32 rows is no longer the file's row-major layout.
    pub(crate) fn cuts_into_ranks(&self) -> bool {
        !self.rank_share && (self.published.1 == DFlashEncoding::Q8_0 || !self.row_major.is_empty())
    }

    /// Whether this is a pair rank's share of a drafter split by key heads.
    pub(crate) fn rank_share(&self) -> bool {
        self.rank_share
    }

    /// **One draft call on the mixed engine** over `requests` (`(seat, position, anchor)`): up to `want` proposals each
    /// (at most a block less its anchor), the empty answer for a seat whose context does not stand at `position`; the
    /// seats drafted run in passes of [`DRAFT_REQUESTS`], each through `pass` (the target's gather, the layers, its head
    /// and the selector on the target's queue, answering each request's proposals).
    ///
    /// # Errors
    /// A pass that failed.
    pub(crate) fn draft_with(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
        mut pass: impl FnMut(&mut Self, &[(usize, usize, u32)], usize) -> io::Result<Vec<Vec<u32>>>,
    ) -> io::Result<Vec<Vec<u32>>> {
        let want = want.clamp(1, self.block - 1);
        let wanted = self.contexts.blocks_for_drafts();
        let rings = self.contexts.ring_blocks_for_drafts();
        self.back_blocks(wanted, rings);
        let mut plan = {
            let Self {
                contexts,
                table_buffer,
                ..
            } = self;
            contexts.plan_draft(requests, want, &mut |at, row| table_buffer.write(at, row))
        };
        let drafting = std::mem::take(&mut plan.drafting);
        for chunk in drafting.chunks(DRAFT_REQUESTS) {
            let picked = pass(self, chunk, want)?;
            self.contexts
                .drafted(requests, chunk, picked, &mut plan.answers);
        }
        Ok(plan.answers)
    }

    /// **A draft call's plan on the mixed engine** over `requests` (`(seat, position, anchor)`): [`Self::draft_with`]'s
    /// first half, the answers kept drafts give and the passes to run, each drafted seat's block mapped. A rank of a
    /// drafter split over a tensor group plans on its drafter card (rank zero) and every other rank adopts it
    /// ([`Self::adopt_draft_plan`]), so the group's passes are one list.
    pub(crate) fn plan_draft(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
    ) -> draft_contexts::DraftPlan {
        let want = want.clamp(1, self.block - 1);
        let wanted = self.contexts.blocks_for_drafts();
        let rings = self.contexts.ring_blocks_for_drafts();
        self.back_blocks(wanted, rings);
        let Self {
            contexts,
            table_buffer,
            ..
        } = self;
        contexts.plan_draft(requests, want, &mut |at, row| table_buffer.write(at, row))
    }

    /// **A rank of a split drafter takes the group's plan** (the drafter split by key heads): its own plan for
    /// `requests` (its asks noted and its kept drafts taken as the drafter's card took them), its passes replaced by
    /// `drafting`, the drafter's card's, each seat's block mapped here too. Answers the plan and whether every seat of
    /// `drafting` stands mapped on this card: where one does not, no rank drafts.
    pub(crate) fn adopt_draft_plan(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
        drafting: &[(usize, usize, u32)],
    ) -> (draft_contexts::DraftPlan, bool) {
        let mut plan = self.plan_draft(requests, want);
        let Self {
            contexts,
            table_buffer,
            ..
        } = self;
        let mut mapped = true;
        for &(seat, position, _) in drafting {
            if !plan.drafting.iter().any(|(held, ..)| *held == seat) {
                mapped &= contexts
                    .can_draft_ahead(seat, position, &mut |at, row| table_buffer.write(at, row));
            }
        }
        plan.drafting = drafting.to_vec();
        (plan, mapped)
    }

    /// **A pass's proposals noted in the plan's answers** (`picked` the pass's over `chunk`, `requests` the call's).
    pub(crate) fn note_drafted(
        &mut self,
        requests: &[(usize, usize, u32)],
        chunk: &[(usize, usize, u32)],
        picked: Vec<Vec<u32>>,
        answers: &mut [Vec<u32>],
    ) {
        self.contexts.drafted(requests, chunk, picked, answers);
    }

    /// **The rows a draft pass of `requests` seats runs**: a power of two of whole tiles of the blocks
    /// ([`Self::draft_layers_plan`]'s `pass`), the width a tensor group's frame of the pass is met at.
    #[must_use]
    pub(crate) fn draft_pass_rows(&self, requests: usize) -> usize {
        (requests * self.block).next_power_of_two().max(BLOCK)
    }

    /// Where a draft pass's projected rows lie: a rank's sum lands there at each reduce point.
    #[must_use]
    pub(crate) fn projected_rows(&self) -> u64 {
        self.projected.va()
    }

    /// **The draft block's word ids written** (each request's anchor, then the mask token to the block's end), answered
    /// with where they lie and the rows the gather writes, `(ids, hidden, rows)`.
    ///
    /// # Errors
    /// A token past the vocabulary, or a write refused.
    pub(crate) fn write_block_ids(
        &mut self,
        anchors: impl IntoIterator<Item = u32>,
    ) -> io::Result<(u64, u64, usize)> {
        let mask = self.shape.mask_token;
        let mut tokens = Vec::with_capacity(DRAFT_REQUESTS * self.block);
        for anchor in anchors {
            tokens.push(anchor);
            tokens.extend(std::iter::repeat_n(mask, self.block - 1));
        }
        if tokens.iter().any(|token| *token >= self.shape.vocabulary)
            || tokens.len() > DRAFT_REQUESTS * self.block
        {
            return Err(refused(
                "a draft token past the word table, or too many requests",
            ));
        }
        let bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        self.ids.write(0, &bytes)?;
        Ok((self.ids.va(), self.hidden.va(), tokens.len()))
    }

    /// **A verify's commit**: `seat` keeps `positions` of its context (the shared bookkeeping's).
    pub(crate) fn keep(&mut self, seat: usize, positions: usize) {
        if self
            .contexts
            .held(seat)
            .is_some_and(|held| held > positions)
        {
            self.context_moved();
            self.parked.release(seat);
        }
        self.contexts.keep(seat, positions);
    }

    /// **The positions `seat`'s context holds**, `None` a seat that drafts nothing until it starts again (the shared
    /// bookkeeping's).
    pub(crate) fn held(&self, seat: usize) -> Option<usize> {
        self.contexts.held(seat)
    }

    /// **A seat let go** (its release, or an image imported into it): the shared bookkeeping's.
    pub(crate) fn release(&mut self, seat: usize) {
        self.context_moved();
        self.parked.release(seat);
        self.contexts.release(seat);
    }

    /// **Where the parked lane's tap `index` begins** (a pass-fed drafter's capture past its two lanes).
    fn parked_slot(&self, index: usize) -> Option<u64> {
        let Feed::Passes(rows) = self.feed else {
            return None;
        };
        let row = self.shape.model_dim * 4;
        let taps = self.shape.target_layers.len();
        Some(
            self.capture.va()
                + ((2 * taps * rows + index * draft_contexts::PARKED_ROWS) * row) as u64,
        )
    }

    /// **The parked lane's row a pass of `seat`'s one row at `position` writes** (`lone`: the pass carries that row
    /// alone), `None` where it does not park (`draft_contexts::ParkedLane::row_of`; a drafter Gemma's waves feed parks
    /// nothing).
    pub(crate) fn parked_row_of(&self, seat: usize, position: usize, lone: bool) -> Option<usize> {
        matches!(self.feed, Feed::Passes(_))
            .then(|| self.parked.row_of(seat, position, self.held(seat), lone))
            .flatten()
    }

    /// **`seat` parks its row at `position`** ([`Self::parked_row_of`] answered a row).
    pub(crate) fn park(&mut self, seat: usize, position: usize) {
        self.parked.park(seat, position);
    }

    /// **Whether `seat` parks**.
    pub(crate) fn parks(&self, seat: usize) -> bool {
        self.parked.holds(seat)
    }

    /// **The copies that park row `row` of lane `lane`'s capture into the lane's row `parked`**: `(to, from, bytes)` a
    /// tap.
    pub(crate) fn park_copies(
        &self,
        lane: usize,
        row: usize,
        parked: usize,
    ) -> Vec<(u64, u64, usize)> {
        let bytes = self.shape.model_dim * 4;
        (0..self.shape.target_layers.len())
            .filter_map(|index| {
                let to = self.parked_slot(index)?;
                Some((
                    to + (parked * bytes) as u64,
                    self.capture_slot(index, lane).0 + (row * bytes) as u64,
                    bytes,
                ))
            })
            .collect()
    }

    /// **A parked seat's catch-up before a draft at `position`** (`draft_contexts::ParkedLane::catch_up`): the copies
    /// that bring its parked rows into lane zero's capture (`(to, from, bytes)` a tap), then one append of them, the
    /// append a pass of those rows would have queued, and the plan's runs to settle once it ran. `None` where the seat
    /// does not park or nothing was parked; the lane is free after it.
    #[allow(clippy::type_complexity)]
    pub(crate) fn catch_up_plan(
        &mut self,
        seat: usize,
        position: usize,
    ) -> io::Result<
        Option<(
            Vec<(u64, u64, usize)>,
            Vec<Dispatch>,
            Vec<draft_contexts::ContextAppend>,
        )>,
    > {
        let parked = self.parked.holds(seat);
        let Some((first, rows)) = self.parked.catch_up(seat, position) else {
            // (its rows do not reach the draft's position: the context stands behind it and goes)
            if parked {
                self.release(seat);
            }
            return Ok(None);
        };
        if rows == 0 {
            return Ok(None);
        }
        let bytes = rows * self.shape.model_dim * 4;
        let copies: Vec<(u64, u64, usize)> = (0..self.shape.target_layers.len())
            .filter_map(|index| {
                Some((
                    self.capture_slot(index, 0).0,
                    self.parked_slot(index)?,
                    bytes,
                ))
            })
            .collect();
        Ok(self
            .append_plan(&[(seat, first, rows, 0)], 0)?
            .map(|(plan, planned)| (copies, plan, planned)))
    }

    /// **The proposal rows' logits of the last draft**, `rows` rows of the vocabulary's `f32` each, as the head wrote
    /// them (a card test compares a parked seat's with a fed seat's, bit for bit).
    #[cfg(test)]
    pub(crate) fn proposal_logits(&self, rows: usize) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0; rows * self.shape.vocabulary as usize * 4];
        self.logits.read(0, &mut bytes)?;
        Ok(bytes)
    }

    /// **The count of moves of a seat's context other than an append** (`context_generation`): a kept plan carrying an
    /// append is stamped with it and submitted only where it still answers the same.
    pub(crate) const fn context_generation(&self) -> u64 {
        self.context_generation
    }

    /// A seat's context moved other than by an append: every kept plan's append is stale.
    ///
    /// The parked lane is cleared by the seat whose context moved alone (`draft_contexts::ParkedLane::release`, at
    /// [`Self::release`], [`Self::keep`], [`Self::attach`], [`Self::adopt_image`], a context let go past the line and a run
    /// from position zero), or whole where every context goes (the extents given back): another seat's release never
    /// takes the parked seat's taps (the review of 1f6c40054, its Medium 1).
    fn context_moved(&mut self) {
        self.context_generation = self.context_generation.wrapping_add(1);
    }

    /// **Why a chained step of `seat` at `position` is refused** (the shared rule,
    /// `tenta_pool_runtime::draft_contexts::DraftContexts::chain_refusal`).
    pub(crate) fn chain_refusal(
        &self,
        seat: usize,
        position: usize,
        in_flight: usize,
    ) -> Option<&'static str> {
        self.contexts.chain_refusal(seat, position, in_flight)
    }

    /// **`seats` took a step**, chained or not (the shared bookkeeping's). **Past the drafter's line** (it proposes nothing
    /// now, `Gemma4Engine::past_draft_line`) every seat of the step lets its context go (`DraftContexts::let_go`): it
    /// appends nothing more and breaks no chain; the extents no block holds are spares a room road gives back.
    pub(super) fn note_steps(&mut self, seats: &[usize], chained: bool) {
        self.contexts.note_steps(seats, chained);
        if self.past_line {
            let old: Vec<usize> = seats
                .iter()
                .copied()
                .filter(|seat| !self.young(*seat))
                .collect();
            if !old.is_empty() {
                self.context_moved();
            }
            for &seat in &old {
                self.parked.release(seat);
            }
            self.contexts.let_go(&old);
        }
    }

    /// **The host's gate let `seat`'s request go** (ABI 86's `let_go_drafting`, the shared
    /// `DraftContexts::let_go_for_good`): its parked lane and its context go now, so no capture appends its rows and no
    /// chained step of it is held back for a draft; a seat a copy in flight pins goes at the next pass that carries it.
    /// The append in flight is settled first.
    pub(crate) fn let_go_for_good(&mut self, seat: usize) {
        // the append left in flight lands first, as an attach settles it: the release never drops the bookkeeping of
        // rows still being written (the review of 736e5e318)
        self.settle();
        self.parked.release(seat);
        if self.contexts.let_go_for_good(seat) {
            self.context_moved();
        }
        // (left out to its request's end, so a word before its prompt keeps the prompt's run from zero from opening a
        // context or capturing for it; taken in when its promise is given back, [`Self::take_in`])
        self.contexts.leave_out(seat);
    }

    /// **`seat`'s promise was given back** (its request is over): a seat the host's gate let go
    /// ([`Self::let_go_for_good`]) may draft again in its next request (`DraftContexts::take_in`).
    pub(crate) fn take_in(&mut self, seat: usize) {
        self.contexts.take_in(seat);
    }

    /// Whether `seat`'s context started within the last [`LIVE_STEPS`] steps (past the line it is kept).
    fn young(&self, seat: usize) -> bool {
        self.born
            .get(seat)
            .is_some_and(|born| self.steps.saturating_sub(*born) < LIVE_STEPS)
    }

    /// **A step carried `runs`** (`(seat, rows)`): a seat the host's gate held plain for the shared idle passes lets its
    /// context go (`DraftContexts::note_pass`), so it appends nothing more and its blocks go back.
    pub(super) fn note_pass(&mut self, runs: &[(usize, usize)]) {
        self.contexts.note_pass(runs, false);
    }

    /// **Each seat's prompt end in the call under way** (ABI 48; the shared bookkeeping's `LongVerdict` reads it).
    pub(crate) fn set_prompt_ends(&mut self, ends: &[(usize, usize)]) {
        self.contexts.set_prompt_ends(ends);
    }

    /// **A prefix published from `seat`'s first `positions`** (`publish_prefix`; the shared bookkeeping's), and the
    /// window behind its end copied from the seat's ring into the handle's (`DraftContexts::publish`), once the append in
    /// flight wrote it: a copy that fails leaves the handle its full layers alone.
    pub(crate) fn publish(&mut self, seat: usize, handle: u64, positions: usize) {
        // (a publication that keeps no window waits for nothing: past the drafter's line, 32 clients publish a prefix
        // each and hold no context)
        let Some(copy) = self.contexts.publish(seat, handle, positions) else {
            return;
        };
        self.settle();
        if let Err(error) = self.copy_ring(copy) {
            eprintln!("tenta-backend-amd gemma4_drafter_window_publish_failed {error}");
            self.contexts.forget_window(handle);
        }
    }

    /// **Backs the ring blocks a window published from `seat` at `positions` takes** (the seat's ring's slots through
    /// them, at most a whole ring), past the free backed ones, as far as the budget maps them: a window is copied only
    /// into free backed blocks (`DraftContexts::publish`), and a pool backed for its seats' reach alone has none for it
    /// (Qwen4-35B-A3B served on one R9700, 2026-12-11: a 2,304-position handle kept no window, and the request that
    /// attached it drafted nothing for its whole answer). The extents a window lands in are spare ones the room roads
    /// give back from the top, the window forgotten with them.
    pub(crate) fn back_window(&mut self, seat: usize, positions: usize) {
        self.settle();
        if self.contexts.held(seat).is_none_or(|held| held < positions) {
            return;
        }
        let blocks = (positions.div_ceil(BLOCK) + 2).min(draft_contexts::RING_BLOCKS);
        self.back_blocks(0, blocks);
    }

    /// **Runs a [`RingCopy`]**: every sliding layer's keys and values of one ring's blocks into the other's, a copy a run
    /// of blocks that lie in order in both rings, waited for (the drafter's queue runs in order, so the seat's next append
    /// writes after it).
    fn copy_ring(&mut self, ring: RingCopy) -> io::Result<()> {
        let block = ring_bytes(self.kv) / draft_contexts::RING_BLOCKS;
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for (from, to) in ring.blocks {
            match runs.last_mut() {
                Some((first, onto, count)) if *first + *count == from && *onto + *count == to => {
                    *count += 1;
                }
                _ => runs.push((from, to, 1)),
            }
        }
        let mut plan = Vec::new();
        for layer in 0..self.windowed.len() {
            if !self.ringed(layer) {
                continue;
            }
            for va in [self.layer_va(layer, false), self.layer_va(layer, true)] {
                for &(from, to, count) in &runs {
                    plan.push(copy(
                        va + (to * block) as u64,
                        va + (from * block) as u64,
                        count * block,
                    ));
                }
            }
        }
        if plan.is_empty() {
            return Ok(());
        }
        self.runner.submit(&plan)?;
        Ok(())
    }

    /// **Waits for the append left in flight**, if any: a failed one leaves its seats drafting nothing (the target's
    /// picks never read the drafter).
    pub(crate) fn settle(&mut self) {
        let Some((submitted, plan, seats)) = self.in_flight.take() else {
            return;
        };
        if let Err(error) = self.runner.wait_deferred(&submitted, &plan) {
            eprintln!("tenta-backend-amd gemma4_drafter_append_failed {error}");
            for seat in seats {
                self.contexts.release(seat);
            }
        }
    }

    /// **A prefix attached to the empty `seat`** (`attach_prefix`; the shared bookkeeping's, its row written here).
    ///
    /// **Where the handle keeps its window** the seat's ring is backed first and the handle's ring copied into it, so the
    /// seat drafts from its first row; a copy that fails leaves the seat drafting nothing until it starts again.
    pub(crate) fn attach(&mut self, seat: usize, handle: u64, positions: usize) {
        self.settle();
        self.context_moved();
        self.parked.release(seat);
        if self.contexts.keeps_window(handle) {
            self.back_blocks(0, self.contexts.window_blocks(handle));
        }
        let Self {
            contexts,
            table_buffer,
            ..
        } = self;
        let copy = contexts.attach(seat, handle, positions, &mut |at, row| {
            table_buffer.write(at, row)
        });
        if let Some(copy) = copy
            && let Err(error) = self.copy_ring(copy)
        {
            eprintln!("tenta-backend-amd gemma4_drafter_window_attach_failed {error}");
            self.contexts.forget(seat);
        }
    }

    // ---- the drafter's part of a prefix image (ADR-0054 amendment of 2026-12-11) ------------------------------------

    /// **Every arena an image's drafter part lies in, as the transfer resolve reads them** (`(va, block bytes)` each):
    /// the table's layers' keys, then their values, then the sliding layers' keys, then their values (the sliding group
    /// empty without rings). A block `b` of an arena lies at `va + b * block bytes`, the table's blocks in the table's
    /// layers and the rings' pool's in the sliding ones.
    pub(crate) fn image_arenas(&self) -> Vec<(u64, u64)> {
        let block = (BLOCK * self.kv * 2) as u64;
        let mut arenas = Vec::with_capacity(2 * self.keys.len());
        for ring in [false, true] {
            for values in [false, true] {
                for layer in 0..self.keys.len() {
                    if self.ringed(layer) == ring {
                        arenas.push((self.layer_va(layer, values), block));
                    }
                }
            }
        }
        arenas
    }

    /// The table's layers and the sliding layers an image's drafter part carries (`(full, sliding)`).
    pub(crate) fn image_layers(&self) -> (usize, usize) {
        let sliding = (0..self.keys.len())
            .filter(|&layer| self.ringed(layer))
            .count();
        (self.keys.len() - sliding, sliding)
    }

    /// **The bytes of an image's drafter part of `positions` positions** (the shared `drafter_image_bytes`).
    pub(crate) fn image_bytes(&self, positions: usize) -> usize {
        drafter_image_bytes(positions, self.image_layers(), self.kv)
    }

    /// **The drafter's part of the prefix image of `handle`**, `None` for a handle that holds no context of it: the append
    /// in flight settled first, so the blocks hold what it wrote.
    pub(crate) fn image_of(&mut self, handle: u64) -> Option<DraftContextImage> {
        self.settle();
        self.contexts.image_of(handle)
    }

    /// **The drafter's part of `seat`'s own image** (a seat image or a parked seat), `None` for a seat whose context is not
    /// whole from zero with its window: the append in flight settled first, so the blocks hold what it wrote.
    pub(crate) fn seat_image(&mut self, seat: usize) -> Option<DraftContextImage> {
        self.settle();
        self.contexts.seat_image(seat)
    }

    /// **An image's drafter part adopted by the empty `seat`** (the import of a prefix the tier below kept, or of a seat's
    /// own image at any position): the extents
    /// its blocks and a whole ring take backed first, then the shared adoption, its table rows written. `None`, the seat
    /// drafting nothing until it starts again, where the pool cannot hold it.
    pub(crate) fn adopt_image(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> Option<DraftContextImage> {
        self.settle();
        self.context_moved();
        self.parked.release(seat);
        let wanted = self.contexts.blocks_for([(seat, positions + BLOCK, false)]);
        self.back_blocks(wanted, RING_BLOCKS);
        let Self {
            contexts,
            table_buffer,
            ..
        } = self;
        contexts.adopt_image(seat, positions, &mut |at, row| table_buffer.write(at, row))
    }

    /// Whether `seat`'s context stands at `positions` (an adopted image's seat keeps it through the import's end).
    pub(crate) fn holds_context_at(&self, seat: usize, positions: usize) -> bool {
        self.contexts.held(seat) == Some(positions)
    }

    /// **`seat`'s context pinned while a copy in flight reads or writes it** (the shared bookkeeping's `pin_seat`).
    pub(crate) fn pin_seat(&mut self, seat: usize, pinned: bool) {
        self.contexts.pin_seat(seat, pinned);
    }

    /// **A published prefix pinned while its image's export reads it** (the shared bookkeeping's `pin_prefix`): a drop
    /// asked meanwhile is done once its last pin goes.
    pub(crate) fn pin_prefix(&mut self, handle: u64, pinned: bool) {
        self.contexts.pin_prefix(handle, pinned);
    }

    /// **A prefix handle dropped** (`drop_prefix`).
    pub(crate) fn drop_prefix(&mut self, handle: u64) {
        self.contexts.drop_prefix(handle);
    }

    /// **The row of `seat`'s table mapped through `positions`**, sent to the card where it moved.
    fn row(&mut self, seat: usize, positions: usize) -> io::Result<RowVa> {
        self.settle();
        let wanted = self.contexts.blocks_for([(seat, positions + BLOCK, false)]);
        self.back_blocks(wanted, 0);
        let Self {
            contexts,
            table_buffer,
            ..
        } = self;
        let mapped = contexts.row(seat, positions, &mut |at, row| table_buffer.write(at, row))?;
        Ok(RowVa::mapped(table_buffer.va(), &mapped))
    }

    /// **Appends the rows lane `lane` captured** to their seats' contexts (zero an ordinary step's wave, a chained
    /// pass's own lane at its collect): `runs` are `(seat, first position, rows, row of the wave)`, every run's rows
    /// one after another in the wave. A run that does not continue its seat's context (a gap past what it holds, or a
    /// write below a published prefix) leaves that seat drafting nothing; a run from position zero starts it.
    ///
    /// **An ordinary step's append (lane zero) is left in flight** on the drafter's own queue (NVIDIA's lesson of
    /// 47543d92a, AMD's form): the step answers its picks, and a prompt's next wave runs, while it runs; the wave behind
    /// it captures into lane zero's other capture, and anything that next writes the drafter's tables or submits waits
    /// for it first ([`Self::settle`]). A chained lane's append waits as before.
    pub(super) fn append(
        &mut self,
        runs: &[(usize, usize, usize, usize)],
        lane: usize,
    ) -> io::Result<()> {
        self.settle();
        let Some((plan, planned)) = self.append_plan(runs, lane)? else {
            return Ok(());
        };
        if lane == 0 {
            let submitted = self.runner.submit_deferred(&plan)?;
            let seats = planned.iter().map(|run| run.seat).collect();
            self.in_flight = Some((submitted, plan, seats));
            self.second_capture = !self.second_capture;
        } else {
            self.runner.submit(&plan)?;
        }
        self.contexts.appended(&planned);
        Ok(())
    }

    /// **The append of the rows a pass of the mixed engine captured** ([`Feed::Passes`]): `runs` as [`Self::append`]'s,
    /// its dispatches answered for the target to queue behind the pass, its seats' contexts moved once the pass ran
    /// ([`Self::settle_pass_append`]; the queue runs them in order, before any draft that reads them). Nothing for runs
    /// that continue no context. An append planned before and never settled is dropped.
    ///
    /// # Errors
    /// A product the image's planes refuse (the seats' contexts left where they stood).
    pub(crate) fn pass_append(
        &mut self,
        runs: &[(usize, usize, usize, usize)],
        cut: bool,
    ) -> io::Result<Vec<Dispatch>> {
        self.pass_appended.clear();
        let Some((plan, planned)) = self.append_plan(runs, usize::from(cut))? else {
            return Ok(Vec::new());
        };
        self.pass_appended = planned;
        Ok(plan)
    }

    /// **The pass the last [`Self::pass_append`] rode ran, or did not**: its seats' contexts move where it `ran`, and
    /// stand where they stood where the pass was refused after its plan or its submission failed.
    pub(crate) fn settle_pass_append(&mut self, ran: bool) {
        let planned = self.take_pass_append();
        self.settle_appends(&planned, ran);
    }

    /// **The last [`Self::pass_append`]'s planned appends, taken out unsettled**: a chained step planned ahead keeps
    /// them beside its plan (`ScheduleEngine::prebuild_chained`), so a pass planned before its submission does not drop
    /// them, and settles them at its submission ([`Self::settle_appends`]).
    pub(crate) fn take_pass_append(&mut self) -> Vec<draft_contexts::ContextAppend> {
        std::mem::take(&mut self.pass_appended)
    }

    /// **Appends planned by a pass that ran, or did not**: `planned`'s seats' contexts move where it `ran`.
    pub(crate) fn settle_appends(&mut self, planned: &[draft_contexts::ContextAppend], ran: bool) {
        if ran {
            self.contexts.appended(planned);
        }
    }

    /// **The dispatches of an append of `runs` captured on lane `lane`**, and the shared plan's runs it carries: `None`
    /// where nothing is appended (no row, a pass past the capture, every run past the line or continuing no context).
    #[allow(clippy::type_complexity)]
    fn append_plan(
        &mut self,
        runs: &[(usize, usize, usize, usize)],
        lane: usize,
    ) -> io::Result<Option<(Vec<Dispatch>, Vec<draft_contexts::ContextAppend>)>> {
        let count = runs.iter().map(|run| run.3 + run.2).max().unwrap_or(0);
        if count == 0 || count > self.capture_slot(0, lane).1 {
            return Ok(None);
        }
        // a run from position zero starts its seat's context at this step
        for &(seat, first, ..) in runs {
            if first == 0 {
                self.parked.release(seat);
                if self.born.len() <= seat {
                    self.born.resize(seat + 1, 0);
                }
                self.born[seat] = self.steps;
            }
        }
        // past the drafter's line a seat starts a context only as a young one (the line may be the old load's), and a
        // seat let go starts none
        let kept_runs: Vec<(usize, usize, usize, usize)>;
        let runs = if self.past_line {
            kept_runs = runs
                .iter()
                .copied()
                .filter(|&(seat, first, ..)| first == 0 || self.contexts.held(seat).is_some())
                .collect();
            if kept_runs.is_empty() {
                return Ok(None);
            }
            &kept_runs[..]
        } else {
            runs
        };
        // the extents the runs may take, backed first
        let wanted = self.contexts.blocks_for(
            runs.iter()
                .map(|&(seat, first, rows, _)| (seat, first + rows + BLOCK, first == 0)),
        );
        let rings = self.contexts.ring_blocks_for(
            runs.iter()
                .map(|&(seat, first, rows, _)| (seat, first, first + rows)),
        );
        self.back_blocks(wanted, rings);
        // the runs whose rows continue their seats, each mapped through its end (the shared plan)
        let planned = {
            let Self {
                contexts,
                table_buffer,
                ..
            } = self;
            contexts.plan_append(runs, &mut |at, row| table_buffer.write(at, row))
        };
        if planned.is_empty() {
            return Ok(None);
        }
        let table = self.table_buffer.va();
        let kept: Vec<(usize, usize, usize, usize, RowVa)> = planned
            .iter()
            .map(|run| {
                (
                    run.seat,
                    run.first,
                    run.rows,
                    run.row,
                    RowVa::mapped(table, &run.mapped),
                )
            })
            .collect();
        // a sliding layer's rows go to the seat's ring: a run's last rows only, through its ring row
        let ringed: Vec<Option<(usize, usize, usize, RowVa)>> = planned
            .iter()
            .map(|run| {
                run.window.map(|window| {
                    (
                        run.first + run.window_skip,
                        run.rows - run.window_skip,
                        run.row + run.window_skip,
                        RowVa::window(table, window),
                    )
                })
            })
            .collect();
        let d = self.shape.model_dim;
        let image = self._image.va();
        // the products run a power of two of whole tiles: the rows past the wave's are rows no one appends
        let pass = count.next_power_of_two().max(BLOCK);
        let mut plan = Vec::new();
        for (index, plane) in self.context.iter().enumerate() {
            let tap = self.capture_slot(index, lane).0;
            plan.push(half(self.tile.va(), tap, d, pass));
            let out = if index == 0 {
                self.accumulated.va()
            } else {
                self.part.va()
            };
            plan.push(gemm(plane, out, self.tile.va(), image, pass)?);
            if index > 0 {
                plan.push(add(self.accumulated.va(), self.part.va(), pass * d));
            }
        }
        plan.push(rms(
            self.part.va(),
            self.accumulated.va(),
            self.context_norm,
            d,
            self.shape.epsilon,
            pass,
        ));
        plan.push(half(self.tile.va(), self.part.va(), d, pass));
        for (layer_index, layer) in self.layers.iter().enumerate() {
            plan.push(gemm(
                &layer.context_key,
                self.key.va(),
                self.tile.va(),
                image,
                pass,
            )?);
            let mut value = gemm(
                &layer.context_value,
                self.value.va(),
                self.tile.va(),
                image,
                pass,
            )?;
            value.barrier = false;
            plan.push(value);
            for (index, (_, first, length, row, _)) in kept.iter().enumerate() {
                let mut turn = head_norm_rotary(
                    self.key.va() + (row * self.kv * 4) as u64,
                    layer.key_norm,
                    self.shape.kv_heads,
                    *first,
                    *length,
                    &self.shape,
                );
                turn.barrier = index == 0;
                plan.push(turn);
            }
            let ring = self.ringed(layer_index);
            for (index, (_, first, length, row, table_row)) in kept.iter().enumerate() {
                let (first, length, row, table_row) = match ringed[index] {
                    Some(window) if ring => window,
                    _ => (*first, *length, *row, *table_row),
                };
                plan.push(Dispatch {
                    program: self.append_program,
                    barrier: index == 0,
                    workgroups: (length * self.kv / usize::from(self.append_program.threads()))
                        as u32,
                    arguments: kv_append_arguments(
                        self.layer_va(layer_index, false),
                        self.layer_va(layer_index, true),
                        self.key.va() + (row * self.kv * 4) as u64,
                        self.value.va() + (row * self.kv * 4) as u64,
                        first,
                        0,
                        table_row,
                    ),
                });
            }
        }
        Ok(Some((plan, planned)))
    }

    /// **The draft pass's five layers** over `requests` (`(seat, position)`, each block's rows at `position` on),
    /// the raw word rows of every block already in [`Self::hidden`]; leaves each block's normalized rows in
    /// [`Self::normed`] and copies rows `1..=want` of each into [`Self::hidden`] (compacted), for the head.
    pub(super) fn layers_pass(
        &mut self,
        requests: &[(usize, usize)],
        want: usize,
    ) -> io::Result<()> {
        let (plan, _) = self.draft_layers_plan(requests, want, None)?;
        self.runner.submit(&plan)?;
        Ok(())
    }

    /// **One draft pass of a rank's share of the drafter over a tensor group** (ADR-0049, the drafter split by key
    /// heads, as vLLM's DFlash attention is cut): [`Self::layers_pass`]'s plan with each layer's attention output and
    /// feed-forward output written as this card's partial into `frame`'s partial and all-reduced into the projected rows
    /// (exchanges `2l` and `2l + 1`) before the residual addition reads them, every rank's pass in one frame on the
    /// drafter's own queue; every rank then holds the same residual bits, so its head answers the same picks.
    ///
    /// # Errors
    ///
    /// As [`Self::layers_pass`], or the frame's refusal (the frame discards the queue's step).
    pub(crate) fn layers_pass_in_group(
        &mut self,
        requests: &[(usize, usize)],
        want: usize,
        frame: &mut crate::kernels::group::frame::GroupFrame,
    ) -> io::Result<()> {
        let pass = (requests.len() * self.block).next_power_of_two().max(BLOCK);
        let (plan, points) = self.draft_layers_plan(requests, want, Some(frame.partial))?;
        let projected = self.projected.va();
        let mut segment = Vec::with_capacity(plan.len());
        let mut at = 0;
        for (cut, exchange) in points {
            segment.extend_from_slice(&plan[at..cut]);
            at = cut;
            let parity = frame.next_parity();
            frame.all_reduce(
                &mut self.runner,
                &mut segment,
                (exchange, parity),
                projected,
                pass,
            )?;
        }
        segment.extend_from_slice(&plan[at..]);
        frame.finish(&mut self.runner, &segment)
    }

    /// **The dispatches of [`Self::layers_pass`]**, for the queue that runs them: the drafter's own (Gemma 4's), or the
    /// target's (the mixed engine's, behind the appends it queued). A DFlash 2 drafter wraps each mixer and MLP in its
    /// two convolutions over the block's rows, as NVIDIA's `queue_draft_layers` does.
    pub(crate) fn draft_layers_plan(
        &mut self,
        requests: &[(usize, usize)],
        want: usize,
        partial: Option<u64>,
    ) -> io::Result<(Vec<Dispatch>, Vec<ReducePoint>)> {
        let block = self.block;
        let kv = self.kv;
        let rows = requests.len() * block;
        // the products run a power of two of whole tiles (the blocks past the requests' are rows no one reads)
        let pass = rows.next_power_of_two().max(BLOCK);
        let d = self.shape.model_dim;
        let qw = self.shape.query_width();
        let image = self._image.va();
        let mut placed = Vec::with_capacity(requests.len());
        let table = self.table_buffer.va();
        for &(seat, position) in requests {
            let row = self.row(seat, position + 2 * block)?;
            // a sliding layer reads the seat's ring (a seat drafts only where it holds one, `DraftContexts::can_draft`)
            let window = self
                .contexts
                .window_row(seat)
                .map_or(row, |window| RowVa::window(table, window));
            placed.push((position, row, window));
        }
        // the attention's seat records, a layer's after another's
        let mut records = vec![0_u8; self.layers.len() * requests.len() * SEAT_RECORD_BYTES];
        for layer in 0..self.layers.len() {
            let first = layer * requests.len() * SEAT_RECORD_BYTES;
            let ring = self.ringed(layer);
            for (slot, (position, row, window)) in placed.iter().enumerate() {
                let row = if ring { window } else { row };
                let mut arguments = attention_flash_wide_arguments(
                    self.attended.va() + (slot * block * qw * 4) as u64,
                    self.query.va() + (slot * block * qw * 4) as u64,
                    self.layer_va(layer, false),
                    self.layer_va(layer, true),
                    *position,
                    0,
                    block,
                    *row,
                );
                arguments.push((
                    SPLIT_ARGUMENT,
                    self.split.va() + (slot * self.split_region) as u64,
                ));
                let record = &mut records[first + slot * SEAT_RECORD_BYTES..][..SEAT_RECORD_BYTES];
                for (offset, value) in arguments {
                    record
                        .get_mut(offset..offset + 8)
                        .ok_or_else(|| refused("an attention argument past its seat record"))?
                        .copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        self.records.write(0, &records)?;
        let mut plan = Vec::new();
        // **a rank's share** writes its output and down products as its partial, and the group's sum lands in the
        // projected rows at each point (`(plan index, exchange)`) before the residual reads them
        let mut points = Vec::new();
        let product_out = partial.unwrap_or(self.projected.va());
        for (index, layer) in self.layers.iter().enumerate() {
            plan.push(rms(
                self.normed.va(),
                self.hidden.va(),
                layer.input_norm,
                d,
                self.shape.epsilon,
                pass,
            ));
            let mixer_input = self.conv_pre(&mut plan, layer, true, pass)?;
            plan.push(half(self.tile.va(), mixer_input, d, pass));
            for (at, (plane, output)) in [
                (&layer.query, self.query.va()),
                (&layer.key, self.key.va()),
                (&layer.value, self.value.va()),
            ]
            .into_iter()
            .enumerate()
            {
                let mut product = gemm(plane, output, self.tile.va(), image, pass)?;
                product.barrier = at == 0;
                plan.push(product);
            }
            for (slot, (position, ..)) in placed.iter().enumerate() {
                let mut query = head_norm_rotary(
                    self.query.va() + (slot * block * qw * 4) as u64,
                    layer.query_norm,
                    self.shape.heads,
                    *position,
                    block,
                    &self.shape,
                );
                query.barrier = slot == 0;
                plan.push(query);
                let mut key = head_norm_rotary(
                    self.key.va() + (slot * block * kv * 4) as u64,
                    layer.key_norm,
                    self.shape.kv_heads,
                    *position,
                    block,
                    &self.shape,
                );
                key.barrier = false;
                plan.push(key);
            }
            let ring = self.ringed(index);
            for (slot, (position, row, window)) in placed.iter().enumerate() {
                let row = if ring { window } else { row };
                plan.push(Dispatch {
                    program: self.append_program,
                    barrier: slot == 0,
                    workgroups: (block * kv / usize::from(self.append_program.threads())) as u32,
                    arguments: kv_append_arguments(
                        self.layer_va(index, false),
                        self.layer_va(index, true),
                        self.key.va() + (slot * block * kv * 4) as u64,
                        self.value.va() + (slot * block * kv * 4) as u64,
                        *position,
                        0,
                        *row,
                    ),
                });
            }
            plan.push(Dispatch {
                program: layer.attention,
                barrier: true,
                workgroups: (requests.len() << self.seat_shift) as u32,
                arguments: vec![(
                    0,
                    self.records.va() + (index * requests.len() * SEAT_RECORD_BYTES) as u64,
                )],
            });
            plan.push(half(self.tile.va(), self.attended.va(), qw, pass));
            plan.push(gemm(
                &layer.output,
                product_out,
                self.tile.va(),
                image,
                pass,
            )?);
            if partial.is_some() {
                points.push((plan.len(), 2 * index));
            }
            let mixed = self.conv_post(&mut plan, layer, true, pass);
            plan.push(add(self.hidden.va(), mixed, pass * d));
            plan.push(rms(
                self.normed.va(),
                self.hidden.va(),
                layer.post_norm,
                d,
                self.shape.epsilon,
                pass,
            ));
            let mlp_input = self.conv_pre(&mut plan, layer, false, pass)?;
            plan.push(half(self.tile.va(), mlp_input, d, pass));
            plan.push(gemm(
                &layer.gate,
                self.gate.va(),
                self.tile.va(),
                image,
                pass,
            )?);
            let mut up = gemm(&layer.up, self.up.va(), self.tile.va(), image, pass)?;
            up.barrier = false;
            plan.push(up);
            plan.push(silu(
                self.tile.va(),
                self.gate.va(),
                self.up.va(),
                self.shape.hidden_dim,
                pass,
            ));
            plan.push(gemm(&layer.down, product_out, self.tile.va(), image, pass)?);
            if partial.is_some() {
                points.push((plan.len(), 2 * index + 1));
            }
            let fed = self.conv_post(&mut plan, layer, false, pass);
            plan.push(add(self.hidden.va(), fed, pass * d));
        }
        plan.push(rms(
            self.normed.va(),
            self.hidden.va(),
            self.output_norm,
            d,
            self.shape.epsilon,
            pass,
        ));
        // the proposal rows each block's reader reads, side by side, into the hidden rows (free once read)
        let row_bytes = d * 4;
        for slot in 0..requests.len() {
            let mut moved = copy(
                self.hidden.va() + (slot * want * row_bytes) as u64,
                self.normed.va() + ((slot * block + 1) * row_bytes) as u64,
                want * row_bytes,
            );
            moved.barrier = slot == 0;
            plan.push(moved);
        }
        Ok((plan, points))
    }

    /// **The convolution before a mixer (`mixer`) or an MLP**, over the normed rows: its coefficients from the normed
    /// rows' tile, then the side-0 taps into the convolved rows, which it answers; the normed rows themselves for a
    /// drafter without convolutions.
    fn conv_pre(
        &self,
        plan: &mut Vec<Dispatch>,
        layer: &DraftLayer,
        mixer: bool,
        rows: usize,
    ) -> io::Result<u64> {
        let (Some(conv_layer), Some((coefficients, convolved))) = (&layer.conv, &self.conv) else {
            return Ok(self.normed.va());
        };
        let d = self.shape.model_dim;
        let (plane, taps) = if mixer {
            (&conv_layer.mixer, conv_layer.mixer_pre)
        } else {
            (&conv_layer.mlp, conv_layer.mlp_pre)
        };
        plan.push(half(self.tile.va(), self.normed.va(), d, rows));
        plan.push(gemm(
            plane,
            coefficients.va(),
            self.tile.va(),
            self._image.va(),
            rows,
        )?);
        plan.push(conv(
            convolved.va(),
            self.normed.va(),
            taps,
            coefficients.va(),
            &self.shape,
            rows,
            0,
        ));
        Ok(convolved.va())
    }

    /// **The convolution after a mixer or an MLP** over its projected rows (side 1, the coefficients
    /// [`Self::conv_pre`] left), answering the rows the residual adds: the projected rows themselves without one.
    fn conv_post(
        &self,
        plan: &mut Vec<Dispatch>,
        layer: &DraftLayer,
        mixer: bool,
        rows: usize,
    ) -> u64 {
        let (Some(conv_layer), Some((coefficients, convolved))) = (&layer.conv, &self.conv) else {
            return self.projected.va();
        };
        let taps = if mixer {
            conv_layer.mixer_post
        } else {
            conv_layer.mlp_post
        };
        plan.push(conv(
            convolved.va(),
            self.projected.va(),
            taps,
            coefficients.va(),
            &self.shape,
            rows,
            1,
        ));
        convolved.va()
    }

    /// **The proposals' dispatches over `scanned` compacted rows** (each request's `want` rows side by side in
    /// [`Self::hidden`], [`Self::draft_layers_plan`] left them there): their tile, the target's head over it
    /// (`head`: a product of the tile into the logits, `vocabulary` columns a row), then the selector's projection and
    /// each row's top sixteen. The candidates are read and walked by [`Self::walk_proposals`] once the queue ran them.
    ///
    /// # Errors
    /// A drafter with no selector, or a product refused.
    pub(crate) fn proposals_plan(
        &self,
        scanned: usize,
        head: impl FnOnce(u64, u64, usize) -> io::Result<Dispatch>,
    ) -> io::Result<Vec<Dispatch>> {
        let selector = self
            .selector
            .as_ref()
            .ok_or_else(|| refused("a drafter with no selector proposes by its target's pick"))?;
        let compact = compact_rows(scanned);
        let d = self.shape.model_dim;
        let mut plan = vec![half(self.tile.va(), self.hidden.va(), d, compact)];
        plan.push(head(self.logits.va(), self.tile.va(), compact)?);
        let mut projected = selector.projection_plan(self.tile.va(), self._image.va(), compact)?;
        projected.barrier = false;
        plan.push(projected);
        plan.push(selector.top_plan(self.logits.va(), scanned, self.shape.vocabulary as usize));
        Ok(plan)
    }

    /// **Each request's `want` proposals**, the selector's walk over the candidates the queue left
    /// ([`Self::proposals_plan`], run and waited for).
    pub(crate) fn walk_proposals(
        &self,
        requests: &[DraftRequest],
        want: usize,
    ) -> io::Result<Vec<Vec<u32>>> {
        let selector = self
            .selector
            .as_ref()
            .ok_or_else(|| refused("a drafter with no selector proposes by its target's pick"))?;
        selector.walk(requests, want, self.shape.vocabulary)
    }
}

impl Gemma4Engine {
    /// **Attaches the drafter** to this program: every later wave captures its layers and appends its rows. On a rank of
    /// a tensor group (the group's last, the drafter's card) the residual a captured layer leaves is whole (its sums
    /// queued before the capture, on the rank's own queue) and the word table and the tied head are replicated, so the
    /// drafter captures, appends and drafts there as on a whole card.
    pub(crate) fn attach_dflash(&mut self, drafter: Box<Gemma4Drafter>) -> io::Result<()> {
        if self.skip_from.is_some() {
            return Err(refused(
                "Gemma 4's drafter drafts beside a model with no shared-key layers",
            ));
        }
        if drafter.shape.model_dim != self.figures.hidden
            || drafter.shape.vocabulary as usize != self.figures.vocabulary
            || drafter
                .shape
                .target_layers
                .iter()
                .any(|layer| *layer as usize >= self.layers.len())
        {
            return Err(refused(
                "the drafter's width, vocabulary or captured layers are not this model's",
            ));
        }
        let mut drafter = drafter;
        if drafter.muse != self.muse.is_some() {
            return Err(refused(
                "Muse Glimmer's drafter drafts only beside Muse Glimmer's program, and no other beside it",
            ));
        }
        // **a GGUF drafter's `Q4_K` planes laid out in groups of 32 rows**, as the target's own are at its load, once
        let row_major = std::mem::take(&mut drafter.row_major);
        if !row_major.is_empty() {
            let planes: Vec<super::Plane> = row_major
                .iter()
                .map(|plane| super::Plane {
                    offset: plane.offset,
                    rows: plane.rows,
                    columns: plane.columns,
                    kind: Kind::Q4,
                    head: false,
                    resident: false,
                })
                .collect();
            let began = std::time::Instant::now();
            let (laid, bytes) = super::interleave_planes(
                &mut self.runner,
                drafter._image.va(),
                &planes,
                &self.scratch.gate,
            )?;
            eprintln!(
                "tenta-backend-amd gemma4_drafter_interleaved planes={laid} bytes={bytes} seconds={:.3}",
                began.elapsed().as_secs_f64()
            );
        }
        self.dflash = Some(drafter);
        Ok(())
    }

    /// **Names the seats of the step about to run**, run by run, for the drafter's append of its waves (taken by the
    /// step, so a step whose seats were not named appends nothing).
    pub(crate) fn name_run_seats(&mut self, seats: Vec<usize>) {
        if let Some(drafter) = self.dflash.as_mut() {
            let mut distinct = seats.clone();
            distinct.sort_unstable();
            distinct.dedup();
            if drafter.stepped.len() == LIVE_STEPS {
                drafter.stepped.pop_front();
            }
            drafter.stepped.push_back(distinct.len());
            drafter.steps = drafter.steps.wrapping_add(1);
            drafter.fresh = (!distinct.is_empty()
                && distinct.iter().all(|seat| drafter.young(*seat)))
            .then_some(distinct.len());
            drafter.run_seats = seats;
        }
        let past_line = self.past_draft_line();
        let live = self.live_seats();
        if let Some(drafter) = self.dflash.as_mut() {
            if drafter.past_line != past_line {
                eprintln!(
                    "tenta-backend-amd gemma4_drafter_line past={past_line} live={live} seats={:?}",
                    drafter.run_seats
                );
            }
            drafter.past_line = past_line;
        }
    }

    /// **The live seats**: the most any of the last [`LIVE_STEPS`] steps ran (a seat kept warm between requests runs in
    /// none, NVIDIA's lesson of `DRAFT_SEAT_LIMIT`), or the step's own seats where every one of them is young (a load
    /// of new requests alone is not judged by the steps of the load before it).
    pub(crate) fn live_seats(&self) -> usize {
        self.dflash
            .as_ref()
            .and_then(|drafter| {
                drafter
                    .fresh
                    .or_else(|| drafter.stepped.iter().max().copied())
            })
            .unwrap_or(0)
    }

    /// **Decides whether the step about to run captures for the drafter** (`seats` its runs' seats, `firsts` its runs'
    /// first positions): where a seat feeds the drafter (`DraftContexts::feeds`) or a run starts at position zero (a context
    /// may start there, but for a seat the host's gate let go before its prompt, `DraftContexts::left_out`), or where the
    /// seats do not name every run.
    pub(super) fn capture_for(&mut self, seats: &[usize], firsts: &[usize]) {
        if let Some(drafter) = self.dflash.as_mut() {
            drafter.captures = seats.len() != firsts.len()
                || seats.iter().zip(firsts).any(|(seat, first)| {
                    (*first == 0 && !drafter.contexts.left_out(*seat))
                        || drafter.contexts.feeds(*seat)
                });
        }
    }

    /// The seats the step about to run named, taken.
    pub(super) fn take_run_seats(&mut self) -> Vec<usize> {
        self.dflash
            .as_mut()
            .map(|drafter| std::mem::take(&mut drafter.run_seats))
            .unwrap_or_default()
    }

    /// **The rows a collected chained pass on `lane` captured, appended** at their seats (`(seat, position)` a row, in
    /// the pass's order); the seats expect no draft (a chained round is a round no seat drafted in).
    pub(super) fn append_chained(
        &mut self,
        rows: &[(usize, usize)],
        lane: usize,
    ) -> io::Result<()> {
        let Some(drafter) = self.dflash.as_mut() else {
            return Ok(());
        };
        for (seat, _) in rows {
            drafter.contexts.expect(*seat, None);
        }
        let runs: Vec<(usize, usize, usize, usize)> = rows
            .iter()
            .enumerate()
            .map(|(row, (seat, position))| (*seat, *position, 1, row))
            .collect();
        drafter.append(&runs, lane)
    }

    /// The drafter, taken back.
    pub(crate) fn detach_dflash(&mut self) -> Option<Box<Gemma4Drafter>> {
        if let Some(drafter) = self.dflash.as_mut() {
            drafter.settle();
            drafter.give_back_contexts();
        }
        self.dflash.take()
    }

    pub(crate) fn dflash(&self) -> Option<&Gemma4Drafter> {
        self.dflash.as_deref()
    }

    pub(crate) fn dflash_mut(&mut self) -> Option<&mut Gemma4Drafter> {
        self.dflash.as_deref_mut()
    }

    /// **The capture of target layer `ordinal`'s output**, queued in the wave behind it: the wave's `rows` rows of
    /// the residual, copied to the drafter's slot of the layer. Nothing where no drafter reads the layer.
    pub(super) fn capture_layer(
        &mut self,
        ordinal: usize,
        state: u64,
        rows: usize,
    ) -> io::Result<()> {
        let lane = self.lane;
        let Some((slot, holds)) = self
            .dflash
            .as_ref()
            .filter(|drafter| drafter.captures)
            .and_then(|drafter| drafter.tap(ordinal, lane))
        else {
            return Ok(());
        };
        if rows > holds {
            return Ok(());
        }
        self.dense(&copy(slot, state, rows * self.figures.hidden * 4))
    }

    /// **The drafter's append of the wave that just ran on lane `lane`**: each run's rows of `wave` (`(run, position,
    /// token)`) at their seat, `seats` naming each run's. A step whose seats the dense engine did not name appends
    /// nothing.
    pub(super) fn append_wave(
        &mut self,
        wave: &[(usize, usize, u32)],
        seats: &[usize],
        lane: usize,
    ) -> io::Result<()> {
        let Some(drafter) = self.dflash.as_mut() else {
            return Ok(());
        };
        let mut runs: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (row, (run, position, _)) in wave.iter().enumerate() {
            let Some(seat) = seats.get(*run).copied() else {
                return Ok(());
            };
            match runs.last_mut() {
                Some((held, first, length, _))
                    if *held == seat && *first + *length == *position =>
                {
                    *length += 1
                }
                _ => runs.push((seat, *position, 1, row)),
            }
        }
        drafter.append(&runs, lane)
    }

    /// **What a step's picks say each seat drafts next** (the host's acceptance, made on the card): a run of
    /// `[anchor, proposals…]` at `first` whose rows were all picked on the card, greedily, by a draw or by the judge of its
    /// proposals, keeps the proposals its picks name, and its next draft is at the position past them after the pick that
    /// ends them. A kept proposal's pick is the proposal, and a refused one's never is. Every other run's seat expects
    /// nothing, and its next ask drafts in a pass of its own. `draws` are the step's, one a row it reads; `picked` its picks.
    pub(super) fn expect_drafts(
        &mut self,
        runs: &[super::Gemma4Run<'_>],
        seats: &[usize],
        draws: &[super::RowDraw],
        picked: &[super::Picked],
    ) {
        let Some(drafter) = self.dflash.as_mut() else {
            return;
        };
        let (mut drawn, mut pick) = (0, 0);
        for (index, run) in runs.iter().enumerate() {
            let read = match run.logits {
                super::RowsRead::Every => run.tokens.len(),
                super::RowsRead::Last => 1,
                super::RowsRead::None => 0,
            };
            let run_draws = draws.get(drawn..drawn + read).unwrap_or_default();
            drawn += read;
            let picks = pick_tokens(run_draws, picked.get(pick..).unwrap_or_default());
            pick += picks.len();
            let Some(seat) = seats.get(index).copied() else {
                continue;
            };
            let every = read > 0 && read == run.tokens.len() && picks.len() == read;
            drafter.contexts.expect_run(
                seat,
                run.first,
                run.tokens,
                every.then_some(picks.as_slice()),
            );
        }
    }

    /// **One draft call** over `requests` (`(seat, position, anchor)`): up to `want` proposals each, the empty answer
    /// for a seat whose context does not stand at `position` (or that the pool cannot map). A request a draft run
    /// before it asked already answers is answered from it; the others run in passes of [`DRAFT_REQUESTS`] that also
    /// carry every other seat whose next draft its last verify named, kept for its own ask.
    pub(crate) fn draft(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
    ) -> io::Result<Vec<Vec<u32>>> {
        let plan = self.plan_draft(requests, want)?;
        self.run_draft(requests, want, plan)
    }

    /// **[`Self::draft`]'s plan**: the answers kept drafts give and the passes to run (`drafting`), each drafted seat's
    /// block mapped. Nothing is drafted while a chained pass is on the card.
    ///
    /// # Errors
    ///
    /// No drafter attached.
    pub(crate) fn plan_draft(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
    ) -> io::Result<draft_contexts::DraftPlan> {
        let want = want.clamp(1, BLOCK - 1);
        let Some(drafter) = self.dflash.as_mut() else {
            return Err(refused("no drafter is attached to this Gemma 4 program"));
        };
        // a chained pass on the card has not appended its rows yet: no seat drafts beside it
        if !self.chained.is_empty() {
            return Ok(draft_contexts::DraftPlan {
                answers: vec![Vec::new(); requests.len()],
                drafting: Vec::new(),
            });
        }
        drafter.settle();
        let wanted = drafter.contexts.blocks_for_drafts();
        let rings = drafter.contexts.ring_blocks_for_drafts();
        drafter.back_blocks(wanted, rings);
        let Gemma4Drafter {
            contexts,
            table_buffer,
            ..
        } = &mut **drafter;
        Ok(contexts.plan_draft(requests, want, &mut |at, row| table_buffer.write(at, row)))
    }

    /// **A rank of a split drafter takes the group's plan** (the drafter split by key heads, every rank drafting the
    /// same passes in one frame): its own plan for `requests` (its asks noted and its kept drafts taken as the drafter's
    /// card took them), its passes replaced by `drafting`, the drafter's card's, each seat's block mapped here too.
    /// Answers the plan and whether every seat of `drafting` stands mapped on this card: where one does not, no rank
    /// drafts (the group's passes must be one list).
    ///
    /// # Errors
    ///
    /// No drafter attached.
    pub(crate) fn adopt_draft(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
        drafting: &[(usize, usize, u32)],
    ) -> io::Result<(draft_contexts::DraftPlan, bool)> {
        let mut plan = self.plan_draft(requests, want)?;
        let drafter = self
            .dflash
            .as_mut()
            .ok_or_else(|| refused("no drafter is attached to this Gemma 4 program"))?;
        let Gemma4Drafter {
            contexts,
            table_buffer,
            ..
        } = &mut **drafter;
        let mut mapped = self.chained.is_empty() || drafting.is_empty();
        for &(seat, position, _) in drafting {
            if !plan.drafting.iter().any(|(held, ..)| *held == seat) {
                mapped &= contexts
                    .can_draft_ahead(seat, position, &mut |at, row| table_buffer.write(at, row));
            }
        }
        plan.drafting = drafting.to_vec();
        Ok((plan, mapped))
    }

    /// **Runs [`Self::plan_draft`]'s passes** and answers every request: its kept draft, its pass's proposals or none.
    ///
    /// # Errors
    ///
    /// A pass that failed.
    pub(crate) fn run_draft(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
        mut plan: draft_contexts::DraftPlan,
    ) -> io::Result<Vec<Vec<u32>>> {
        let want = want.clamp(1, BLOCK - 1);
        let drafting = std::mem::take(&mut plan.drafting);
        for pass in drafting.chunks(DRAFT_REQUESTS) {
            let picked = self.draft_pass(pass, want)?;
            self.dflash
                .as_mut()
                .ok_or_else(|| refused("the drafter left its program"))?
                .contexts
                .drafted(requests, pass, picked, &mut plan.answers);
        }
        Ok(plan.answers)
    }

    /// **One draft pass** over `drafting` (`(seat, position, anchor)`, at most [`DRAFT_REQUESTS`], each seat's context
    /// standing at its position and its block mapped): `want` proposals each, in order.
    fn draft_pass(
        &mut self,
        drafting: &[(usize, usize, u32)],
        want: usize,
    ) -> io::Result<Vec<Vec<u32>>> {
        let drafter = self
            .dflash
            .as_ref()
            .ok_or_else(|| refused("no drafter is attached to this Gemma 4 program"))?;
        let mask = drafter.shape.mask_token;
        let never_proposed = drafter
            .never_proposed
            .as_ref()
            .map(|(at, count)| (drafter.logits.va() + *at, *count));
        let hidden_rows = drafter.hidden.va();
        let (logits, words, picks) = (drafter.logits.va(), drafter.words.va(), drafter.picks.va());
        let hidden = self.figures.hidden;
        let vocabulary = self.figures.vocabulary;
        // the block's raw word rows, through the target's gather with no scale
        let mut tokens = Vec::with_capacity(drafting.len() * BLOCK);
        for (_, _, anchor) in drafting {
            tokens.push(*anchor);
            tokens.extend(std::iter::repeat_n(mask, BLOCK - 1));
        }
        if tokens.iter().any(|token| *token as usize >= vocabulary) {
            return Err(refused("a draft token past the word table"));
        }
        self.scratch
            .tokens
            .write(0, &super::words(&tokens, u32::to_le_bytes))?;
        let ids = self.scratch.tokens.va();
        let muse_head = self.muse.as_ref().map(|muse| muse.head);
        if muse_head.is_some() {
            // Muse Glimmer's `Q4_K` word table through the dense engine's gather, its rows raw (the target's own `rms`
            // of them is no part of the drafter's input)
            self.dense(&Dispatch {
                program: Program::EmbedGatherQ4,
                barrier: true,
                workgroups: tokens.len() as u32,
                arguments: crate::kernels::qwen::embed_arguments(
                    hidden_rows,
                    self.weights.card + self.embedding.offset,
                    ids,
                    hidden,
                    self.embedding.row_bytes() as usize,
                ),
            })?;
        } else if self.embedding.kind == Kind::Bf16 {
            self.dense(&Dispatch {
                program: Program::EmbedGatherBf16,
                barrier: true,
                workgroups: tokens.len() as u32,
                arguments: crate::kernels::qwen::embed_arguments(
                    hidden_rows,
                    self.weights.card + self.embedding.offset,
                    ids,
                    hidden,
                    self.embedding.row_bytes() as usize,
                ),
            })?;
        } else if let Kind::Affine(layout) = self.embedding.kind {
            // an MLX release's affine table, through the dense engine's affine gather (ADR-0012 amendment of
            // 2026-12-11)
            self.dense(&Dispatch {
                program: Program::MlxAffineGather,
                barrier: true,
                workgroups: tokens.len() as u32,
                arguments: crate::kernels::affine::affine_gather_arguments(
                    hidden_rows,
                    self.weights.card + self.embedding.offset,
                    ids,
                    hidden,
                    layout,
                ),
            })?;
        } else {
            let args = super::GatherArguments::new(
                hidden_rows,
                self.weights.card + self.embedding.offset,
                ids,
                &tokens,
                vocabulary as u64,
                hidden as u64,
                1.0,
            )
            .and_then(|args| {
                if self.embedding.interleaves() {
                    args.interleaved()
                } else {
                    Ok(args)
                }
            })
            .map_err(super::argument)?;
            self.push(
                super::Gemma4Kernel::Gather,
                args.workgroups(),
                &args.kernarg(),
            )?;
        }
        self.flush(None)?;
        let placed: Vec<(usize, usize)> = drafting
            .iter()
            .map(|(seat, position, _)| (*seat, *position))
            .collect();
        // **a rank's share drafts in a frame of its group** (the drafter split by key heads): every rank meets for the
        // pass's width, sums its two partials a layer with the others and holds the same residual, so every rank's head
        // below answers the same picks
        // (by where the drafter lies, not by the group: a drafter a group could not split drafts whole on its last rank,
        // alone, and meets no other rank)
        let shared = self
            .dflash
            .as_ref()
            .is_some_and(|drafter| drafter.rank_share());
        if self.ranks > 1 && shared {
            let width = (placed.len() * BLOCK).next_power_of_two().max(BLOCK);
            let mut frame = self
                .group
                .as_mut()
                .ok_or_else(|| refused(super::RANK_ALONE_REFUSED))?
                .frame(width, None)?;
            self.dflash
                .as_mut()
                .ok_or_else(|| refused("the drafter left its program"))?
                .layers_pass_in_group(&placed, want, &mut frame)?;
        } else {
            self.dflash
                .as_mut()
                .ok_or_else(|| refused("the drafter left its program"))?
                .layers_pass(&placed, want)?;
        }
        // **Muse Glimmer's proposals**: the target's untied head `W h` before the logit scale (Meta's assistant was trained
        // on it, never capped), the exact `Q4_K` step product over the drafter's tile, then the selector's projection, each
        // row's top sixteen and the walk, all on the drafter's queue
        if let Some(head) = muse_head {
            let weights = self.plane_address(head.offset);
            let head = head.dense();
            let read = drafting.len() * want;
            let drafter = self
                .dflash
                .as_mut()
                .ok_or_else(|| refused("the drafter left its program"))?;
            let plan = drafter.proposals_plan(read, |logits, tile, rows| {
                crate::kernels::product::q4k_step_product(head, weights, logits, tile, rows)
            })?;
            drafter.runner.submit(&plan)?;
            let requests: Vec<DraftRequest> = drafting
                .iter()
                .map(|&(seat, position, anchor)| DraftRequest {
                    seat,
                    position,
                    anchor,
                })
                .collect();
            return drafter.walk_proposals(&requests, want);
        }
        // the proposal rows through the tied head, an argmax a row
        let read = drafting.len() * want;
        self.tile(hidden_rows, read, hidden)?;
        let embedding = self.embedding;
        self.product(embedding, logits, read)?;
        // the words a draft never proposes out of every row before its pick (ADR-0016 amendment of 2026-12-16): the
        // pick's row is the head's with those elements at negative infinity, NVIDIA's mask over a window from zero
        if let Some((list, count)) = never_proposed {
            if (read * vocabulary * 4) as u64 > u64::from(u32::MAX) {
                return Err(refused("the drafter's rows pass what the mask addresses"));
            }
            let (kernel, block) = super::dense_entry(&Dispatch {
                program: Program::F32MaskWords,
                workgroups: read as u32,
                barrier: true,
                arguments: vec![
                    (0, logits),
                    (8, list),
                    (16, u64::from(count) | ((vocabulary as u64) << 32)),
                ],
            })?;
            self.push(kernel, read as u32, &block)?;
        }
        for row in 0..read {
            let (kernel, block) = super::dense_entry(&Dispatch {
                program: Program::F32ArgmaxPick,
                workgroups: 1,
                barrier: true,
                arguments: crate::kernels::qwen::argmax_pick_arguments(
                    words + (row * 4) as u64,
                    logits + (row * vocabulary * 4) as u64,
                    vocabulary,
                    picks + (row * SELECTION_RECORD_BYTES) as u64,
                ),
            })?;
            if row == 0 {
                self.push(kernel, 1, &block)?;
            } else {
                self.runner.push_beside(kernel, 1, &block)?;
            }
        }
        self.flush(None)?;
        let mut bytes = vec![0_u8; read * SELECTION_RECORD_BYTES];
        self.dflash
            .as_ref()
            .ok_or_else(|| refused("the drafter left its program"))?
            .picks
            .read(0, &mut bytes)?;
        let records: Vec<[u32; 4]> = bytes
            .as_chunks::<SELECTION_RECORD_BYTES>()
            .0
            .iter()
            .map(|record| {
                let word = |at: usize| {
                    u32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
                };
                [word(0), word(4), word(8), word(12)]
            })
            .collect();
        Ok((0..drafting.len())
            .map(|slot| proposals_of(&records[slot * want..(slot + 1) * want], vocabulary))
            .collect())
    }
}

/// **The tokens a run's rows were picked as**, one a row of `draws` that was picked on the card, `picked` beginning at the
/// run's first pick. A record with no candidate is the no-token word: the shared walk stops at it and anchors nothing.
fn pick_tokens(draws: &[super::RowDraw], picked: &[super::Picked]) -> Vec<u32> {
    let rows = draws.iter().filter(|draw| **draw != super::RowDraw::Row);
    rows.zip(picked)
        .map(|(_, pick)| match pick {
            super::Picked::Greedy(record) => record
                .chosen()
                .unwrap_or(tenta_device::plugin::repr::GreedyPickRepr::NONE_TOKEN),
            super::Picked::Sampled(record) => record.token,
            super::Picked::Judged(record) => record.token,
        })
        .collect()
}

#[cfg(test)]
mod rank_share_tests {
    use super::*;

    /// **Meta's DFlash 2 drafter for Muse Glimmer as its GGUF reads**: five layers of 6,656, one radius of 2,047 and no
    /// window of its own, its convolutions and a selector.
    fn muse_glimmer() -> DFlashShape {
        DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 6_656,
            hidden_dim: 19_968,
            block_size: 16,
            mask_token: 201_818,
            target_layers: vec![1, 13, 25, 37, 49],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e6,
            epsilon: 1e-5,
            conv_group: 16,
            radius: 2047,
            vocabulary: 202_048,
            selector: Some(tenta_execution_artifact::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
            windows: Vec::new(),
        }
    }

    /// The difference between window prices is solely the table. Read its bytes independently
    /// from a loader table, with all seat rows present and only the rank's ring rows capped.
    #[test]
    fn only_a_muse_pair_caps_the_sliding_drafter_table_at_the_backed_rings() {
        let muse = muse_glimmer();
        let rank = rank_shape_of(&muse, 2, DFlashEncoding::Q4K).expect("Muse pair");
        let gemma = gemma4_31b();
        let gemma_rank =
            tenta_execution_artifact::dflash_rank_shape(&gemma, 2).expect("Gemma pair");
        let stream = DFlashShape {
            model_dim: 2048,
            hidden_dim: 6144,
            heads: 16,
            kv_heads: 2,
            block_size: 8,
            windows: vec![Some(draft_contexts::DRAFT_RADIUS); 5],
            ..muse.clone()
        };
        let stream_rank =
            tenta_execution_artifact::dflash_rank_shape(&stream, 2).expect("stream pair");
        assert!(stream_geometry(&stream) && stream_rank_geometry(&stream_rank));
        for (original, capped) in [
            (&muse, false),
            (&rank, true),
            (&gemma, false),
            (&gemma_rank, false),
            (&stream, false),
            (&stream_rank, false),
        ] {
            let (shape, _) = draft_contexts::layered_shape(original);
            for seats in [RINGS - 1, RINGS, RINGS + 1, 128] {
                let rings = if capped {
                    seats.min(RINGS)
                } else {
                    draft_contexts::ring_count(&shape, seats)
                };
                let mut fixed = None;
                for window in [65_536, 1_048_576] {
                    let mut contexts =
                        DraftContexts::new(seats, window, shape.kv_width()).expect("table");
                    contexts.ring_windows(rings);
                    let table = contexts.table_bytes().len();
                    assert_eq!(table, (seats + rings) * (window / 16 + 3) * 4);
                    let price = Gemma4Drafter::device_bytes(
                        original,
                        (seats, window),
                        Feed::of(original, 256),
                    )
                    .expect("device price");
                    let rest = price - granule_bytes(table as u64);
                    assert_eq!(*fixed.get_or_insert(rest), rest);
                }
            }
        }
    }

    /// **A pair cuts Muse Glimmer's `Q4_K` drafter into the rank program's geometry, each rank its half of every plane
    /// as the file stores it** (the drafter split by key heads): the rank shape is the rank program's sixteen heads over
    /// four, computed with its own attention (`attention_flash_muse_dflash_rank_seats`, eight workgroups fewer a seat);
    /// no group but a pair splits it; each rank's feed-forward of 39 blocks is laid out as 40, the step product's whole
    /// pairs; every byte of the rank's `Q4_K` image is copied from the whole image once, the output and down planes by
    /// whole 256-column blocks; a rank's share is priced in `Q4_K`, smaller than the whole
    /// drafter, with its rings backed whole at half the whole drafter's, and the drafter's card holds a load-time peak.
    ///
    /// **Mutation caught:** a Muse rank shape that no program computes, a group of four split, a rank feed-forward of an
    /// odd count of blocks (the step product refuses it at the first draft), a rank image cut as `Q8_0`, a share priced
    /// at `Q8_0` or without its rings.
    #[test]
    fn a_pair_cuts_muse_glimmers_q4k_drafter_into_the_rank_program() {
        use tenta_execution_artifact::{DFlashEncoding, DFlashLayout, dflash_rank_shares};
        let shape = muse_glimmer();
        assert!(muse_geometry(&shape) && !muse_rank_geometry(&shape));
        let rank = tenta_execution_artifact::dflash_rank_shape(&shape, 2).expect("a pair");
        assert!(muse_rank_geometry(&rank) && computes(&rank) && !gemma4_rank_geometry(&rank));
        let (whole_program, _, whole_shift) = muse_attention(&shape).expect("the whole program");
        let (rank_program, _, rank_shift) = muse_attention(&rank).expect("the rank program");
        assert_eq!(whole_program, Program::AttentionFlashMuseDflashSeats);
        assert_eq!(rank_program, Program::AttentionFlashMuseDflashRankSeats);
        assert_eq!((whole_shift, rank_shift), (8, 7));
        let splits = |ranks| crate::plugin::capability::muse_dflash_splits(&shape, ranks);
        assert!(splits(2) && !splits(1) && !splits(4));
        assert!(crate::plugin::capability::dflash_splits_by_key_heads(
            &shape, 2
        ));
        // (each rank's 39 blocks of the feed-forward laid out as 40, the step product's whole pairs)
        let padded = rank_shape_of(&shape, 2, DFlashEncoding::Q4K).expect("the padded rank shape");
        assert_eq!((rank.hidden_dim, padded.hidden_dim), (9_984, 10_240));
        assert!(muse_rank_geometry(&padded));
        let whole = DFlashLayout::with_projections(&shape, DFlashEncoding::Q4K).expect("whole");
        let cut = DFlashLayout::with_projections(&padded, DFlashEncoding::Q4K).expect("rank");
        let mut covered = vec![0_u8; whole.total_bytes()];
        for share in dflash_rank_shares(&shape, 2).expect("shares") {
            let copies = whole.rank_copies(&cut, &share).expect("copies");
            let mut landed = vec![false; cut.total_bytes()];
            for copy in copies {
                for byte in landed.iter_mut().skip(copy.destination).take(copy.length) {
                    assert!(!*byte, "a rank byte copied twice");
                    *byte = true;
                }
                for count in covered.iter_mut().skip(copy.source).take(copy.length) {
                    *count = count.saturating_add(1);
                }
            }
        }
        // (every projection byte of the whole image lands on exactly one rank, every replicated byte on both)
        for (kind, layer) in [
            (DFlashMatrix::Query, 0),
            (DFlashMatrix::Output, 4),
            (DFlashMatrix::Down, 2),
        ] {
            let plane = whole.placed_matrix(kind, layer).expect("plane");
            assert_eq!(plane.encoding, DFlashEncoding::Q4K);
            assert!(
                covered[plane.offset..plane.offset + plane.bytes()]
                    .iter()
                    .all(|count| *count == 1),
                "{kind:?} {layer}"
            );
        }
        let context = whole
            .placed_matrix(DFlashMatrix::Context, 0)
            .expect("context");
        assert!(
            covered[context.offset..context.offset + context.bytes()]
                .iter()
                .all(|count| *count == 2)
        );
        let (seats, window) = (8, 262_144);
        let price = |projections| {
            crate::plugin::capability::dflash_group_device_bytes(
                &shape,
                projections,
                seats,
                256,
                2,
                window,
            )
            .expect("the shares")
        };
        let (q4k, q8) = (price(DFlashEncoding::Q4K), price(DFlashEncoding::Q8_0));
        assert_eq!(q4k.len(), 2);
        assert!(q4k[0] == q4k[1] && q4k[0] < q8[0]);
        let rings = |shape: &DFlashShape| {
            Gemma4Drafter::rings_backed_whole_bytes(shape, seats, window).expect("the rings")
        };
        let (rank_rings, whole_rings) = (rings(&padded), rings(&shape));
        assert!(rank_rings > 0 && 2 * rank_rings >= whole_rings);
        assert!(2 * rank_rings - whole_rings <= 2 * DEVICE_GRANULE as u64 * shape.layers as u64);
        // (the rings beside the rank's image and buffers: the share less them is the `Q4_K` image's and the buffers')
        assert!(q4k[0] > rank_rings + cut.device_bytes() as u64);
        let peak = crate::plugin::capability::dflash_key_head_split_peak(
            (&shape, DFlashEncoding::Q4K),
            seats,
            256,
            2,
            window,
        )
        .expect("the peak");
        assert!(peak > 0);
    }

    /// z-lab's Gemma 4 31B drafter's published shape.
    fn gemma4_31b() -> DFlashShape {
        DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5376,
            hidden_dim: 21_504,
            block_size: 16,
            mask_token: 4,
            target_layers: vec![1, 12, 23, 35, 46, 57],
            layers: 5,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e6,
            epsilon: 1e-6,
            conv_group: 0,
            radius: 2047,
            vocabulary: 262_144,
            selector: None,
            windows: vec![Some(2047), Some(2047), Some(2047), Some(2047), None],
        }
    }

    /// **A pair cuts Gemma 4's drafter into the rank programs' geometry, and each rank holds half its contexts** (the
    /// drafter split by key heads): the pair's rank shape is the rank programs' thirty-two heads over four, computed by
    /// this module; no other group splits it (four cards would need sixteen heads over two, which no program runs); each
    /// rank's context pool is half the whole drafter's, to the extents' rounding; the drafter's card's load-time peak is the whole fixed part over
    /// its share.
    ///
    /// **Mutation caught:** a group of four split onto programs it has none of, a rank shape the attention programs do
    /// not run, a rank's contexts priced whole, or no load-time peak for the whole drafter its card holds until the
    /// attach.
    #[test]
    fn a_pair_splits_gemma4s_drafter_by_key_heads() {
        let shape = gemma4_31b();
        let rank = tenta_execution_artifact::dflash_rank_shape(&shape, 2).expect("a pair");
        assert!(gemma4_rank_geometry(&rank) && computes(&rank));
        assert!(!gemma4_rank_geometry(&shape) && computes(&shape));
        let splits = |ranks| crate::plugin::capability::gemma4_dflash_splits(&shape, ranks);
        assert!(splits(2));
        assert!(!splits(1) && !splits(4) && !splits(8) && !splits(16));
        // (half, to the extents' rounding: at most an extent a layer's keys and values)
        let (halves, whole) = (
            2 * Gemma4Drafter::context_pool_bytes(&rank),
            Gemma4Drafter::context_pool_bytes(&shape),
        );
        assert!(
            halves >= whole && halves - whole <= 2 * shape.layers as u64 * DEVICE_GRANULE as u64
        );
        let peak = crate::plugin::capability::dflash_key_head_split_peak(
            (&shape, tenta_execution_artifact::DFlashEncoding::Q8_0),
            8,
            256,
            2,
            262_144,
        )
        .expect("the peak");
        assert!(peak > 0);
    }
    /// z-lab's Gemma 4 12B drafter's published shape, the 12B QAT file's fifteen words a draft never proposes beside it.
    fn gemma4_12b() -> DFlashShape {
        DFlashShape {
            never_proposed: vec![
                0, 2, 3, 4, 46, 47, 98, 105, 255_999, 256_000, 258_880, 258_881, 258_882, 258_883,
                258_884,
            ],
            model_dim: 3840,
            hidden_dim: 7680,
            target_layers: vec![1, 10, 19, 27, 36, 45],
            heads: 32,
            ..gemma4_31b()
        }
    }

    /// **The 12B drafter and its pair share run programs of their own, and its list costs the plan nothing it did not
    /// price** (the review of 2e765b554, its High 2 and a Medium): the plan prices the shape before the target's words
    /// are read, so a list in the room behind the head's rows prices the drafter, whole and a rank's share, as an empty
    /// list does; the head's rows are whole tiles over eight seats of fifteen proposals (128 rows, its High 1).
    ///
    /// **Mutation caught:** a list allocated by its length (a granule more at the load than the plan), logits of 120
    /// rows where the head writes 128, the 12B refused or run on the 31B's programs.
    #[test]
    fn the_12b_drafter_and_its_list_price_as_the_plan_did() {
        let shape = gemma4_12b();
        let plain = DFlashShape {
            never_proposed: Vec::new(),
            ..shape.clone()
        };
        assert_eq!(
            gemma4_attention(&shape),
            Some((
                Program::AttentionFlashGemma4Dflash12bSlidingSeats,
                Program::AttentionFlashGemma4Dflash12bFullSeats,
                8
            ))
        );
        let rank = tenta_execution_artifact::dflash_rank_shape(&shape, 2).expect("a pair");
        assert_eq!(rank.never_proposed, shape.never_proposed);
        assert!(gemma4_rank_geometry(&rank));
        assert_eq!(
            gemma4_attention(&rank),
            Some((
                Program::AttentionFlashGemma4Dflash12bRankSlidingSeats,
                Program::AttentionFlashGemma4Dflash12bRankFullSeats,
                7
            ))
        );
        assert!(crate::plugin::capability::gemma4_dflash_splits(&shape, 2));
        let price = |shape: &DFlashShape| {
            Gemma4Drafter::device_bytes(shape, (128, 262_144), Feed::Waves).expect("priced")
        };
        assert_eq!(price(&shape), price(&plain));
        let plain_rank = tenta_execution_artifact::dflash_rank_shape(&plain, 2).expect("a pair");
        assert_eq!(price(&rank), price(&plain_rank));
        let buffers = DeviceBuffers::of(&shape, Feed::Waves);
        assert_eq!(buffers.logits, 128 * 262_144 * 4 + LIST_ROOM);
        assert!(proposal_logits_bytes(&shape) + shape.never_proposed.len() * 4 <= buffers.logits);
    }

    /// **A seat's proposals end at the first row whose pick is no proposal** (the review of 2e765b554, its High 3): a
    /// row with no candidate (every element negative infinity or masked, the pick's token zero, a masked word), a
    /// row with no number (the no-token pick), a `NaN` or negative infinite value, a token past the vocabulary.
    ///
    /// **Mutation caught:** the picks' words read without their records, a masked zero proposed.
    #[test]
    fn a_draft_ends_at_its_first_row_that_picked_nothing() {
        let pick = |token: u32, value: f32| [token, 1, value.to_bits(), 0];
        let nothing = [0, 0, f32::NEG_INFINITY.to_bits(), 0];
        let none = [u32::MAX, 0, f32::NEG_INFINITY.to_bits(), 0];
        let vocabulary = 262_144;
        assert_eq!(
            proposals_of(&[pick(7, 1.0), pick(9, 0.5)], vocabulary),
            vec![7, 9]
        );
        assert_eq!(
            proposals_of(&[pick(7, 1.0), nothing, pick(9, 0.5)], vocabulary),
            vec![7]
        );
        assert_eq!(
            proposals_of(&[none, pick(9, 0.5)], vocabulary),
            Vec::<u32>::new()
        );
        assert_eq!(
            proposals_of(&[pick(7, f32::NAN)], vocabulary),
            Vec::<u32>::new()
        );
        assert_eq!(
            proposals_of(&[pick(7, f32::NEG_INFINITY)], vocabulary),
            Vec::<u32>::new()
        );
        assert_eq!(
            proposals_of(&[pick(262_144, 1.0)], vocabulary),
            Vec::<u32>::new()
        );
        assert_eq!(proposals_of(&[pick(0, -3.0)], vocabulary), vec![0]);
    }
    /// **A run judged on the card names its seat's next draft as a greedy one does**: behind the proposals it kept, after the
    /// token that took the refused one's place, or after the last row's draw. A row answered whole has no pick, and a run
    /// beside it reads its own.
    ///
    /// **Mutation caught:** judged or drawn rows named nothing, and every seat drafted in a pass of its own at a temperature
    /// above zero (eight seats 28.6 ms where one pass takes 5.4).
    #[test]
    fn a_judged_run_names_its_seats_next_draft() {
        use super::super::{Picked, RowDraw};
        use tenta_device::plugin::repr::{
            SPECULATIVE_DRAWN, SPECULATIVE_KEPT, SPECULATIVE_RESIDUAL, SampledPickRepr,
            SamplingParamsRepr, SpeculativePickRepr,
        };
        let judged = |token: u32, verdict: u32| {
            Picked::Judged(SpeculativePickRepr {
                token,
                verdict,
                candidates: 3,
                reserved: 0,
            })
        };
        let drawn = |token: u32| {
            Picked::Sampled(SampledPickRepr {
                token,
                candidates: 3,
                ..SampledPickRepr::default()
            })
        };
        let draws = [RowDraw::Sampled(SamplingParamsRepr::default()); 3];
        let next = |picked: &[Picked]| {
            let tokens = pick_tokens(&draws, picked);
            tenta_pool_runtime::draft_contexts::next_draft(20, &[7, 1, 2], &tokens)
        };
        let kept = |token| judged(token, SPECULATIVE_KEPT);
        assert_eq!(
            next(&[kept(1), judged(9, SPECULATIVE_RESIDUAL), drawn(5)]),
            Some((22, 9))
        );
        assert_eq!(
            next(&[kept(1), kept(2), judged(5, SPECULATIVE_DRAWN)]),
            Some((23, 5))
        );
        assert_eq!(
            next(&[judged(8, SPECULATIVE_RESIDUAL), kept(2), drawn(5)]),
            Some((21, 8))
        );
        assert_eq!(
            next(&[kept(1), kept(2), drawn(SampledPickRepr::NONE_TOKEN)]),
            None
        );
        assert_eq!(
            pick_tokens(&[RowDraw::Row, draws[0]], &[drawn(4), drawn(6)]),
            vec![4]
        );
    }
}
