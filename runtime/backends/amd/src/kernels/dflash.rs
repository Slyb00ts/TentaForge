// =============================================================================
// File: dflash.rs
// Description: The DFlash block-diffusion drafter on the card (TF-P02-021): its resident image,
//              each seat's drafter context (the keys and values of the target's captured residual
//              features), the dispatches that capture and append those features inside a target
//              pass, and the draft pass that proposes a block of tokens in one forward.
// Example: let plan = drafter.draft_plan(&requests, embed, head)?;
// =============================================================================

//! **What the drafter computes** (the publisher's DFlash speculator, read from its own definition):
//!
//! 1. *Context.* For every position the target folds, the residual stream after each of the
//!    target layers the drafter names is captured, the five side by side are projected to one row
//!    (`context`), RMS-normalized (`context_norm`), and projected once more into each drafter
//!    layer's key and value; the key takes the layer's key norm and the rotary at the position.
//!    They are appended to the seat's drafter cache at that position.
//! 2. *Draft.* A block of `block_size` rows at positions `P .. P + block_size`: the last committed
//!    token (not yet fed) then mask tokens, embedded by the target's own table. Each of the
//!    drafter's layers is a pre-norm transformer layer whose mixer and MLP are each wrapped in a
//!    two-tap convolution with per-token taps ([`Program::DflashConv`]); its attention is
//!    non-causal: every block row sees every context key and every block key within the window.
//!    The output norm and the **target's** vocabulary head give one row of logits per block row;
//!    rows `1 ..` are the proposals, read greedily.
//!
//! **How a seat's drafter context follows the target.** Every pass that writes target keys writes
//! drafter keys for the same rows at the same positions, so a verify pass's rows are appended
//! tentatively exactly as its target keys are, and a commit or a truncation only moves the length
//! [`DFlashDrafter::held`] records. A pass that writes a seat's positions out of order — a prefix
//! restored from a tier, which carries no features — leaves the seat's context unknown, and that
//! seat does not draft again until it is cut back to zero.
//!
//! **Many seats at once.** One draft pass carries every requesting seat's block, so the weights are
//! read once for all of them; the per-seat stages (rotary, append, attention) are one dispatch a
//! seat.
//!
//! **A seat's drafter cache is a window, not the whole context.** The drafter's attention reaches a
//! key at most [`DFlashShape::radius`] positions from its query, so each seat holds
//! [`RING_POSITIONS`] positions: logical position `p` lives at physical `p - base`, and when a write
//! would pass the end the newest [`KEPT_POSITIONS`] are copied to the front and `base` moves. Keys
//! are turned at their logical position before they are stored, and every mask the attention
//! applies is a distance, which the shift preserves; so a seat of any context costs the same few
//! tens of megabytes.
//!
//! **A DFlash 2 drafter** (TF-P02-095) computes the same backbone with a block of eight and
//! proposes through its candidate selector instead of each row's argmax: the head's sixteen largest
//! logits of each proposal row ([`Program::F32Top16`]) and the row's hidden state projected to the
//! selector's rank cross the bus, and the host walks the path from the anchor — each step the
//! candidate maximising `logit + Σ_r pred[previous][r] · h[r] · succ[candidate][r]` — over the
//! selector's two codebooks, which the drafter holds in host memory. The walk is sixteen dot
//! products of 256 a proposal; the codebooks never need the card.
//!
//! **Beyond one card** (noted, not implemented): the captured features are five residual rows a
//! position, so a pipeline split of the target gathers each stage's rows to the stage that holds
//! the drafter (a few kilobytes a token), and a seat's drafter context is a cache like the
//! target's — a handoff that moves the target's keys moves these with them.

use std::io;

use tenta_cache::{BlockTable, CacheGeometry};
use tenta_execution_artifact::{
    DFLASH_Q8_STEP_BYTES, DFlashLayout, DFlashMatrix, DFlashShape, DFlashTable, DFlashVector,
};

// Positions one cache block holds: the target's, so the append and attention programs agree.
use crate::kernels::append_room::{AppendRoom, AppendSizes, TargetRows};
use crate::kernels::chunk::{KV_BLOCK_POSITIONS as BLOCK_POSITIONS, RowVa};
use crate::kernels::product::{Product, covering_tokens, matrix_product};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{
    ElementwiseOp, argmax_arguments, attention_flash_wide_arguments, elementwise_flat,
    half_arguments, head_norm_rotary_arguments, kv_append_arguments, norm_arguments,
    silu_half_arguments, sliced_workgroups,
};
use crate::kernels::resident::{Kind, Plane};
use crate::kernels::ring_cache::{RingCache, RingMode};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;

/// Elements one cache position of a drafter layer holds: the key heads side by side. The append
/// and attention programs are compiled for this row. Public for the host, which sizes a recurrent snapshot's drafter
/// section by the row this backend stores, whatever the drafter's own key width.
pub const CACHE_ROW: usize = 1024;

/// **Workgroups the drafter's attention cuts each head's key walk into** (TF-P02-095 S18), the
/// scratch region a seat slot's dispatch folds them through, the heads the program is written for
/// and where its argument block carries the region. Bound to `kernel-forge`'s
/// `attention_flash_wide` constants.
pub const DFLASH_KEY_SPLITS: usize = 8;
pub const DFLASH_SPLIT_REGION: usize = 2_166_784;
const DFLASH_SPLIT_HEADS: usize = 32;
const DFLASH_SPLIT_ARGUMENT: usize = 40;

/// **Workgroups the DSpine drafter's attention cuts each head's key walk into** (TF-P02-104 S3), and
/// the scratch region a seat slot's dispatch folds them through: [`DFLASH_KEY_SPLITS`] and
/// [`DFLASH_SPLIT_REGION`] for its window, four times DFlash's. Bound to `kernel-forge`'s
/// `attention_flash_wide` constants.
pub const DSPINE_KEY_SPLITS: usize = 16;
pub const DSPINE_SPLIT_REGION: usize = 4_329_472;

/// Positions one seat's drafter cache holds. See the module note.
pub const RING_POSITIONS: usize = 4096;
/// Positions a slide of the window keeps: past the attention's reach and one block of slack.
pub const KEPT_POSITIONS: usize = 2560;

/// **The positions of a seat's context a recurrent snapshot carries** (ADR-0053 amendment of
/// 2026-10-25): every position a draft at the snapshot or later can reach, the attention's
/// inclusive radius of 2047 and the query's own. A seat restored from one drafts over the same
/// keys a cold run's window holds there.
pub const RING_SNAPSHOT_POSITIONS: usize = 2048;

/// **The rings of the drafter's on-demand pool** (owner decision of 2026-11-07), a per-backend constant as the
/// NVIDIA pool's (`dflash_pool_rings`, eight): a ring is taken at the seat's first followed pass (its first append
/// run) and given back with its sequence, so the drafter is charged this many rings however many seats exist.
///
/// **Sixteen, measured** (the AMD pair, Qwen3.8 27B + DFlash 2, K7, 512-token prompts, 256 outputs; evidence
/// `amd-vs-vllm-radiance-20261106.md`, windows 10 and 11 on `52ff5ec57`; [`DFLASH_POOL_MEASURED`]): the drafter is
/// worth +79 % at 8 clients, +38 % at 16 and nothing at 32, where the round gate already declines. The width is also
/// the draft call's ([`crate::kernels::schedule::DRAFT_SEATS`]), so every ringed seat can ride one draft. NVIDIA keeps
/// eight because 16 clients lose there (94 against 105 tok/s, `DRAFT_SEAT_LIMIT`).
pub const DFLASH_POOL_RINGS: usize = 16;
const _: () = assert!(DFLASH_POOL_RINGS == crate::kernels::schedule::DRAFT_SEATS);

/// The measured cells behind [`DFLASH_POOL_RINGS`]: clients, tok/s with the drafter, tok/s with speculation off.
pub const DFLASH_POOL_MEASURED: [(usize, f64, f64); 3] =
    [(8, 526.7, 293.5), (16, 626.3, 452.6), (32, 620.8, 619.2)];

/// **The verify rows a DFlash 2 request's run carries beside `n` live requests**, entry `n - 1`, on
/// this backend's card over a group of `ranks` cards (TF-P02-104, the 2026-11-11 depth sweep against
/// vLLM's dynamic draft schedule): its anchor and `rows - 1` proposals, drafted whole and verified
/// whole (the round gate and the adaptive length do not cut a run the table gives); zero leaves
/// the request's share to the serving policy (`DRAFTER_PASS_ROWS` shaped over the live requests,
/// the round gate, the adaptive length).
pub const DFLASH_VERIFY_ROWS: [usize; tenta_execution_artifact::DSPINE_VERIFY_SEATS] =
    [0, 0, 0, 0, 0, 0, 0, 8];

/// [`DFLASH_VERIFY_ROWS`] for a group of `ranks` cards: the pair's row serves one card too until one
/// card is measured.
#[must_use]
pub const fn dflash_verify_rows(
    ranks: usize,
) -> [usize; tenta_execution_artifact::DSPINE_VERIFY_SEATS] {
    let _ = ranks;
    DFLASH_VERIFY_ROWS
}

/// **How many rings a drafter beside `seats` seats holds**: the pool's width, at least one, at most the seats.
#[must_use]
pub const fn dflash_pool_rings(seats: usize) -> usize {
    let rings = if seats < DFLASH_POOL_RINGS {
        seats
    } else {
        DFLASH_POOL_RINGS
    };
    if rings == 0 { 1 } else { rings }
}

/// **The positions one seat's ring holds for appends of up to `append_rows`** (TF-P02-095 S17):
/// [`RING_POSITIONS`], or the kept history plus one whole append when a prompt pass is wider than
/// what the ring leaves past the kept positions — a 2,048-row pass after 2,560 kept positions
/// would otherwise be refused and the drafter given back.
#[must_use]
pub const fn ring_positions(append_rows: usize) -> usize {
    let needed = (KEPT_POSITIONS + append_rows).next_multiple_of(BLOCK_POSITIONS);
    if needed > RING_POSITIONS {
        needed
    } else {
        RING_POSITIONS
    }
}

fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// The most cards a split draft hands its tile to: every card of the widest group but the
/// drafter's.
pub(crate) const SPLIT_HELPERS: usize = crate::kernels::group::MAX_GROUP_CARDS - 1;

/// **Where a draft split over a tensor-parallel group sends its tile and reads its logits**
/// ([`DFlashDrafter::draft_plan_cut`]; a pair since TF-P02-095 S12, any group since ADR-0049
/// slice S24-10).
#[derive(Clone, Copy, Debug)]
pub(crate) struct DraftSplit {
    /// Every helper's buffer the proposal rows' activation tile is copied into, in rank order
    /// (the first `helpers`; the pair's one is its first card's).
    pub tiles: [u64; SPLIT_HELPERS],
    pub helpers: usize,
    /// This card's buffer of whole rows of logits, which both halves of the head fill.
    pub logits: u64,
    /// Where the feed-forward of every layer is split, when the first card holds its halves.
    pub mlp: Option<MlpSplit>,
}

/// **The buffers a draft whose feed-forwards are split over the pair moves its rows through**
/// (TF-P02-095 S12): each card computes half of the gate and up rows, the gated activation over
/// that half and half of the down projection's rows, so every value is the one the second card
/// alone computes — a row of a product depends on its own weights alone, and the activation is
/// elementwise.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MlpSplit {
    /// The first card's buffer the layer's input tile is copied into.
    pub input: u64,
    /// This card's whole tile of the gated activation, and the first card's.
    pub silu: u64,
    pub peer_silu: u64,
    /// This card's whole rows of the down projection, half of each written by the first card.
    pub projected: u64,
}

/// **The signals a draft split over a tensor-parallel pair raises**, by index (TF-P02-095 S12):
/// the second card's tile for the head, the first card's half of the head, and four a layer when
/// the feed-forwards are split as well (see [`split_mlp_signal`]).
pub(crate) const SPLIT_SIGNAL_TILE: usize = 0;
pub(crate) const SPLIT_SIGNAL_HEAD: usize = 1;
/// The drafter layers a split draft can share the feed-forwards of.
pub(crate) const SPLIT_MLP_LAYERS: usize = 5;
pub(crate) const SPLIT_SIGNALS: usize = 2 + 4 * SPLIT_MLP_LAYERS;
/// The layer's input tile has landed on the first card (raised by the second).
pub(crate) const MLP_INPUT: usize = 0;
/// The first card's half of the gated activation has landed on the second.
pub(crate) const MLP_SILU_FIRST: usize = 1;
/// The second card's half of the gated activation has landed on the first.
pub(crate) const MLP_SILU_SECOND: usize = 2;
/// The first card's half of the down projection's rows has landed on the second.
pub(crate) const MLP_DOWN_FIRST: usize = 3;

/// **The signals a DSpine drafter split over the group raises** (TF-P02-104 S4): two a layer, past
/// the DFlash split's, one at each of a layer's two residual sums (the output projection's, then
/// down's); every card raises its own and waits on every other's ([`split_signal_kind`]).
pub(crate) const DSPINE_EXCHANGE_SIGNALS: usize = 2 * SPLIT_MLP_LAYERS;

/// The signal of a split DSpine drafter's `part` (0 the attention's sum, 1 the feed-forward's) of
/// `layer`.
#[must_use]
pub(crate) const fn dspine_exchange_signal(layer: usize, part: usize) -> usize {
    SPLIT_SIGNALS + 2 * layer + part
}

/// The signal of a split feed-forward's `part` of `layer`.
#[must_use]
pub(crate) const fn split_mlp_signal(layer: usize, part: usize) -> usize {
    2 + 4 * layer + part
}

/// **Which kind of handoff a split draft's signal is** (ADR-0049 slice S24-10): the shared rule
/// `tenta_tensor_parallel::drafter` names who raises and who waits on each kind — the drafter the
/// tile, every helper its share of the head, and of a split feed-forward's four a layer the
/// drafter the input and its half of the activation, rank zero its half of the activation and of
/// the down rows.
#[must_use]
pub(crate) const fn split_signal_kind(
    signal: usize,
) -> tenta_tensor_parallel::drafter::DraftSignal {
    use tenta_tensor_parallel::drafter::DraftSignal;
    if signal >= SPLIT_SIGNALS {
        DraftSignal::Exchange
    } else if signal == SPLIT_SIGNAL_HEAD {
        DraftSignal::Head
    } else if signal == SPLIT_SIGNAL_TILE {
        DraftSignal::Tile
    } else {
        match (signal - 2) % 4 {
            MLP_SILU_FIRST | MLP_DOWN_FIRST => DraftSignal::FeedForward { by_drafter: false },
            _ => DraftSignal::FeedForward { by_drafter: true },
        }
    }
}

/// **The drafter's cuts of a split draft, in order** (ADR-0049 slice S24-10, review L1): `(raise,
/// wait)` of each [`DraftCut`] — with a split feed-forward, per layer the input tile handed to rank
/// zero, then rank zero's half of the activation awaited and the drafter's raised, then rank zero's
/// down rows awaited; then the tile handed to every helper and every helper's share of the head
/// awaited. [`DFlashDrafter::draft_plan_cut`] refuses a split plan whose cuts differ.
pub(crate) fn drafter_cut_signals(
    layers: usize,
    mlp: bool,
) -> impl Iterator<Item = (Option<usize>, Option<usize>)> {
    let feed_forward = (0..if mlp { layers } else { 0 }).flat_map(|layer| {
        [
            (Some(split_mlp_signal(layer, MLP_INPUT)), None),
            (
                Some(split_mlp_signal(layer, MLP_SILU_SECOND)),
                Some(split_mlp_signal(layer, MLP_SILU_FIRST)),
            ),
            (None, Some(split_mlp_signal(layer, MLP_DOWN_FIRST))),
        ]
    });
    feed_forward.chain([
        (Some(SPLIT_SIGNAL_TILE), None),
        (None, Some(SPLIT_SIGNAL_HEAD)),
    ])
}

/// **A helper's segments of a split draft, in order** (review L1): `(wait, raise)` of each — with
/// a split feed-forward (rank zero), per layer the drafter's input tile awaited and its own half
/// of the activation raised, then the drafter's half awaited and its down rows raised; then the
/// drafter's tile awaited and its share of the head raised. `draft_assist_on` builds its segments
/// in this order.
pub(crate) fn helper_segment_signals(
    layers: usize,
    mlp: bool,
) -> impl Iterator<Item = (Option<usize>, Option<usize>)> {
    let feed_forward = (0..if mlp { layers } else { 0 }).flat_map(|layer| {
        [
            (
                Some(split_mlp_signal(layer, MLP_INPUT)),
                Some(split_mlp_signal(layer, MLP_SILU_FIRST)),
            ),
            (
                Some(split_mlp_signal(layer, MLP_SILU_SECOND)),
                Some(split_mlp_signal(layer, MLP_DOWN_FIRST)),
            ),
        ]
    });
    feed_forward.chain([(Some(SPLIT_SIGNAL_TILE), Some(SPLIT_SIGNAL_HEAD))])
}

/// **Where a split draft's plan is cut**: the segment that ends at `at` raises `raise` when it has
/// run, and the segment that starts there waits for `wait`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DraftCut {
    pub at: usize,
    pub raise: Option<usize>,
    pub wait: Option<usize>,
}

/// **The rows `first .. first + rows` of an interleaved plane, as a plane of their own** over the
/// same bytes.
pub(crate) fn plane_rows(plane: &Plane, first: usize, rows: usize) -> io::Result<Plane> {
    let (start, length) =
        crate::kernels::split::row_run(plane.rows, plane.columns, plane.block_bytes, first, rows)?;
    Ok(Plane {
        offset: plane.offset + start as u64,
        rows,
        groups: rows / 32,
        bytes: length,
        ..*plane
    })
}

/// **The row runs an early context product is cut into** (TF-P02-095 S28): about a third of its
/// rows each, so each runs beside one delta rule within the walk's own time.
pub(crate) const EARLY_PROJECTION_RUNS: usize = 3;

/// **`rows` cut into [`EARLY_PROJECTION_RUNS`] runs of whole 128-row tiles**, the first the longest:
/// `(first, rows)` of each, covering every row once; one run when the plane has fewer tiles.
fn early_runs(rows: usize) -> Vec<(usize, usize)> {
    let tiles = rows / 128;
    if tiles < EARLY_PROJECTION_RUNS || !rows.is_multiple_of(128) {
        return vec![(0, rows)];
    }
    let mut runs = Vec::with_capacity(EARLY_PROJECTION_RUNS);
    let mut first = 0;
    for run in 0..EARLY_PROJECTION_RUNS {
        let count =
            tiles / EARLY_PROJECTION_RUNS + usize::from(run < tiles % EARLY_PROJECTION_RUNS);
        runs.push((first, count * 128));
        first += count * 128;
    }
    runs
}

/// A product written at `stride` floats a token instead of its own rows' count: a half of a plane's
/// rows into a buffer of whole rows.
fn with_stride(mut dispatch: Dispatch, stride: usize) -> Dispatch {
    for (offset, value) in &mut dispatch.arguments {
        if *offset == 28 {
            *value = stride as u64;
        }
    }
    dispatch
}

/// The gated activation over `width` columns of `rows`, into the tile at `output`.
pub(crate) fn silu(output: u64, gate: u64, up: u64, width: usize, rows: usize) -> Dispatch {
    Dispatch {
        barrier: true,
        program: Program::SiluHalf,
        workgroups: sliced_workgroups(width, rows),
        arguments: silu_half_arguments(output, gate, up, width),
    }
}

/// **The gated activation over `width` columns of `rows`, into a tile `tile_width` columns wide**
/// (TF-P02-095 S20): half of a split feed-forward's activation, written at its columns of the
/// whole tile. The tile is lane-major by groups of sixteen tokens, so a half's columns of each
/// group lie at the whole tile's group stride, which the program reads at argument 40.
pub(crate) fn silu_into_tile(
    output: u64,
    gate: u64,
    up: u64,
    width: usize,
    rows: usize,
    tile_width: usize,
) -> Dispatch {
    let mut dispatch = silu(output, gate, up, width, rows);
    for (offset, value) in &mut dispatch.arguments {
        if *offset == 40 {
            *value = crate::kernels::qwen::tile_group_bytes(tile_width) as u64;
        }
    }
    dispatch
}

/// **Where the second half of a split feed-forward's columns starts in each group of sixteen
/// tokens of the activation tile**: `half` columns of sixteen tokens at two bytes.
pub(crate) const fn second_half_offset(half: usize) -> u64 {
    (half / 16 * 512) as u64
}

impl DrafterMlpShard {
    /// **Cuts the first card's buffer for the halves** `plan` packs, which the second card then
    /// streams in range by range ([`DrafterMlpShard::write`]).
    pub(crate) fn allocate(native: &NativeContext, plan: &MlpShardPlan) -> io::Result<Self> {
        Ok(Self {
            // the shard is the drafter's weights on the card's ledger (ADR-0069 step 2a)
            weights: device(native, plan.bytes)?.held_as(crate::memory::ChargedAs::Weights),
            layers: plan.layers.clone(),
            half: plan.half,
        })
    }

    /// Writes `bytes` at `at` of the halves.
    pub(crate) fn write(&mut self, at: usize, bytes: &[u8]) -> io::Result<()> {
        self.weights.write(at, bytes)
    }

    /// The bytes the halves take on the card.
    pub(crate) fn bytes(&self) -> u64 {
        self.weights.size() as u64
    }
}

/// **Where the first card's halves of a drafter's feed-forwards come from and go** (TF-P02-095
/// S12): the byte ranges of the drafter's image, each layer's gate, up and down planes once packed
/// one after another from offset zero, the bytes that packing takes and the gate and up rows of a
/// half (`DFlashDrafter::mlp_shard_layout`).
#[derive(Clone, Debug)]
pub(crate) struct MlpShardPlan {
    pub(crate) ranges: Vec<(u64, usize)>,
    pub(crate) layers: Vec<[Plane; 3]>,
    /// The bytes the halves take once packed.
    pub(crate) bytes: u64,
    pub(crate) half: usize,
}

/// **The first card's halves of a drafter's feed-forwards** (TF-P02-095 S12): the gate and up
/// planes' first half of rows and the down projection's first half of rows, every layer's, copied
/// out of the second card's image into one buffer of the first card.
pub(crate) struct DrafterMlpShard {
    weights: MemoryBuffer,
    /// Each layer's gate, up and down halves, their offsets into `weights`.
    layers: Vec<[Plane; 3]>,
    /// The gate and up rows a half holds.
    pub(crate) half: usize,
}

impl DrafterMlpShard {
    /// The shard's base address and each layer's three planes.
    pub(crate) fn planes(&self) -> (u64, &[[Plane; 3]]) {
        (self.weights.va(), &self.layers)
    }
}

/// One drafter layer's planes and vectors.
#[derive(Clone, Copy, Debug)]
struct DrafterLayer {
    pre_mixer_norm: u64,
    mixer_conv: Plane,
    mixer_pre: u64,
    mixer_post: u64,
    query: Plane,
    key: Plane,
    value: Plane,
    query_norm: u64,
    key_norm: u64,
    output: Plane,
    pre_mlp_norm: u64,
    mlp_conv: Plane,
    mlp_pre: u64,
    mlp_post: u64,
    gate: Plane,
    up: Plane,
    down: Plane,
}

/// The buffers one pass of the drafter writes, cut for `rows` rows.
struct DraftBuffers {
    rows: usize,
    ids: MemoryBuffer,
    hidden: MemoryBuffer,
    normed: MemoryBuffer,
    tile: MemoryBuffer,
    conv: MemoryBuffer,
    coefficients: MemoryBuffer,
    query: MemoryBuffer,
    key: MemoryBuffer,
    value: MemoryBuffer,
    attended: MemoryBuffer,
    projected: MemoryBuffer,
    gate: MemoryBuffer,
    up: MemoryBuffer,
    logits: MemoryBuffer,
    selection: MemoryBuffer,
    /// Where the attention's key splits publish and fold (TF-P02-095 S18), a region a seat.
    split: MemoryBuffer,
}

/// The buffers the context append writes inside a target pass, cut for `rows` rows: the
/// accumulated projection, the drafter's own, and the tile, part, key and value rows and the stash
/// (`f32 [target layers, rows, model_dim]`: each captured target layer's rows, kept from where the
/// pass leaves them until the context projection reads them after the pass's head), housed where
/// the target lends them or in buffers of the drafter's own ([`AppendRoom`]).
struct AppendBuffers {
    rows: usize,
    accumulated: MemoryBuffer,
    room: AppendRoom,
}

/// One draft pass's selector rows, as [`DFlashDrafter::selector_rows`] answers them: the candidate
/// indices, their logits and the projected hidden states.
pub type SelectorRows = (Vec<u32>, Vec<f32>, Vec<f32>);

/// The candidates the selector's top-k program answers a row: its compiled width.
pub const SELECTOR_TOP_K: usize = 16;

/// **A DFlash 2 drafter's candidate selector**: its hidden projection on the card, its codebooks
/// in host memory, and the host-visible buffers a draft pass leaves its candidates in. Shared by this
/// drafter and the shared drafter of `kernels::gemma4::dflash` (Qwen4-35B-A3B's DFlash 2 drafter).
pub(crate) struct Selector {
    projection: Plane,
    rank: usize,
    /// **The image's host tables, as the load wrote them**: both `BF16 [vocabulary, rank]`
    /// codebooks as published, little-endian, read in place at [`Self::predecessor`] and
    /// [`Self::successor`]. The bytes the load reserved are the bytes the walk reads, so the
    /// codebooks are held once ([`DFlashDrafter::host_bytes`]).
    tables: Vec<u8>,
    predecessor: std::ops::Range<usize>,
    successor: std::ops::Range<usize>,
    /// `f32 [rows, rank]`: each compacted proposal row's projected hidden state.
    hidden: MemoryBuffer,
    /// `u32 [rows, 16]` and `f32 [rows, 16]`: each compacted proposal row's candidates, as
    /// positions among its slices' candidates when the row is cut into slices.
    indices: MemoryBuffer,
    values: MemoryBuffer,
    /// **The slices a vocabulary row is cut into** for the top sixteen: each slice's own sixteen
    /// first (`u32`/`f32 [rows, slices, 16]`), then the sixteen of those. One slice means the row
    /// is scanned whole, streamed.
    slices: usize,
    partial_indices: MemoryBuffer,
    partial_values: MemoryBuffer,
}

/// **The fewest slices a vocabulary row is cut into** so the top-sixteen program holds each in
/// registers: equal slices of a whole number of four elements, at most its resident row. One when
/// the vocabulary has no such cut, and the row is streamed.
fn selector_slices(vocabulary: usize) -> usize {
    let resident = RESIDENT_TOP_ELEMENTS;
    (vocabulary.div_ceil(resident).max(1)..=vocabulary / 4)
        .find(|slices| {
            vocabulary.is_multiple_of(*slices) && (vocabulary / slices).is_multiple_of(4)
        })
        .filter(|slices| slices * SELECTOR_TOP_K <= resident)
        .unwrap_or(1)
}

/// The longest row [`Program::F32Top16`] holds in registers (its kernel-forge source's
/// `RESIDENT_ELEMENTS`).
pub const RESIDENT_TOP_ELEMENTS: usize = 8192;

/// **What a traced draft pass leaves for a numerical oracle** (TF-P02-095): host copies of the
/// drafter's inputs and every intermediate the reference names. Development only — no production
/// path enables it; see `examples/dflash-drafter.rs`.
pub struct DraftTrace {
    /// `f32 [target layers, rows, model_dim]`: the captured target residuals of the last pass.
    pub features: MemoryBuffer,
    /// `f32 [rows, model_dim]`: the normalized context projection of the last pass.
    pub context: MemoryBuffer,
    /// `f32 [layers, rows, kv_width]` each: the context keys (normed and turned) and values.
    pub keys: MemoryBuffer,
    pub values: MemoryBuffer,
    /// `f32 [1 + 2 · layers + 1, draft rows, model_dim]`: the embedded block, the residual after
    /// each layer's mixer and MLP, and the output norm.
    pub block: MemoryBuffer,
    /// `f32 [compacted rows, vocabulary]`: the head over the proposal rows.
    pub logits: MemoryBuffer,
    /// Rows the last traced append and draft wrote.
    pub append_rows: usize,
    pub draft_rows: usize,
    /// The rows each buffer's slots are cut for: an append's and a draft pass's widest.
    pub append_capacity: usize,
    pub draft_capacity: usize,
}

/// One seat's draft request: the seat, the position its block starts at (what the target seat
/// holds) and the committed token there, not yet fed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftRequest {
    pub seat: usize,
    pub position: usize,
    pub anchor: u32,
}

/// A run of consecutive positions of one seat inside a target pass: what the context append writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppendRun {
    pub seat: usize,
    pub first: usize,
    pub row: usize,
    pub length: usize,
}

/// **The runs of a pass's real rows**: consecutive rows of one seat at consecutive positions.
#[must_use]
pub fn append_runs(rows: &[(usize, usize)]) -> Vec<AppendRun> {
    let mut runs: Vec<AppendRun> = Vec::new();
    for (row, &(seat, position)) in rows.iter().enumerate() {
        match runs.last_mut() {
            Some(run) if run.seat == seat && run.first + run.length == position => {
                run.length += 1;
            }
            _ => runs.push(AppendRun {
                seat,
                first: position,
                row,
                length: 1,
            }),
        }
    }
    runs
}

/// **The span of every seat's runs**, `(seat, first, end)` in the order the seats first appear: the
/// write each seat's window is placed for once.
pub(crate) fn run_spans(runs: &[AppendRun]) -> Vec<(usize, usize, usize)> {
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    for run in runs {
        let end = run.first + run.length;
        match spans.iter_mut().find(|(seat, _, _)| *seat == run.seat) {
            Some((_, first, last)) => {
                *first = (*first).min(run.first);
                *last = (*last).max(end);
            }
            None => spans.push((run.seat, run.first, end)),
        }
    }
    spans
}

/// **How many positions before `positions` a seat's drafter context carries into a snapshot**:
/// the newest [`RING_SNAPSHOT_POSITIONS`] its window (from logical `base`) holds, when the context
/// stands exactly at `positions`; none otherwise — an unknown context, or one behind or ahead of
/// the target.
pub(crate) const fn carried_positions(held: Option<usize>, base: usize, positions: usize) -> usize {
    match held {
        Some(held) if held == positions && positions >= base => {
            let span = positions - base;
            if span < RING_SNAPSHOT_POSITIONS {
                span
            } else {
                RING_SNAPSHOT_POSITIONS
            }
        }
        _ => 0,
    }
}

/// **Where a seat's window starts after a write of logical positions `first .. end`** (the one
/// rule both drafters' `place` keep): the same `base` while the write fits `capacity` positions
/// from it, else the newest `kept` positions before `first` move to the front and the window
/// starts there (never behind `base`). `Err` names a write before the window or wider than it.
pub(crate) const fn window_base(
    base: usize,
    first: usize,
    end: usize,
    capacity: usize,
    kept: usize,
) -> Result<usize, WindowRefusal> {
    if first < base {
        return Err(WindowRefusal::Before);
    }
    if end - base <= capacity {
        return Ok(base);
    }
    let moved = first.saturating_sub(kept);
    let moved = if moved > base { moved } else { base };
    if end - moved > capacity {
        return Err(WindowRefusal::Wider);
    }
    Ok(moved)
}

/// Why [`window_base`] refuses a write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowRefusal {
    /// The write starts before the seat's window.
    Before,
    /// The write is wider than a seat's window.
    Wider,
}

/// **Whether a prompt run of `first .. first + length` may be passed over** (ABI 48): it ends at
/// least `capacity` positions before `prompt_end`. A window of `capacity` positions holds at most
/// the `capacity` positions before the end of the last write ([`window_base`]), and the prompt's
/// last write ends at `prompt_end`, so the window there starts at or past `prompt_end - capacity`
/// whatever the chunks were and nothing of such a run is in it.
#[must_use]
pub const fn passes_over(first: usize, length: usize, prompt_end: usize, capacity: usize) -> bool {
    match first.checked_add(length) {
        Some(end) => match end.checked_add(capacity) {
            Some(reach) => reach <= prompt_end,
            None => false,
        },
        None => false,
    }
}

/// **Where a seat's drafter rows are copied from or to**: the bytes a seat's region spans in each
/// cache, the seat, the physical position of the first row, and how many rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RingWindow {
    pub(crate) seat_bytes: u64,
    pub(crate) seat: usize,
    pub(crate) first: usize,
    pub(crate) carried: usize,
}

/// **The copies between a page's drafter section and a seat's window**, as `(destination, source,
/// bytes)`: for every layer (`caches` its keys' and values' buffer addresses, in layer order) one of
/// its keys and one of its values, each between its own [`RING_SNAPSHOT_POSITIONS`]-position slot of
/// the section (layer-major, keys before values, the rows at the slot's start) and the seat's
/// rows from physical `first`. Out of the window into the section when `out`, else back in.
pub(crate) fn ring_section_copies(
    caches: &[(u64, u64)],
    window: RingWindow,
    section: u64,
    out: bool,
) -> Vec<(u64, u64, usize)> {
    let row = CACHE_ROW * 2;
    let slot_bytes = (RING_SNAPSHOT_POSITIONS * row) as u64;
    let mut copies = Vec::with_capacity(2 * caches.len());
    for (layer, (keys, values)) in caches.iter().enumerate() {
        for (part, buffer) in [*keys, *values].into_iter().enumerate() {
            let slot = section + (2 * layer + part) as u64 * slot_bytes;
            let rows =
                buffer + window.seat as u64 * window.seat_bytes + (window.first * row) as u64;
            let bytes = window.carried * row;
            copies.push(if out {
                (slot, rows, bytes)
            } else {
                (rows, slot, bytes)
            });
        }
    }
    copies
}

#[cfg(test)]
pub(crate) use tenta_pool_runtime::RING_RECLAIM_PASSES;

/// **The drafter's on-demand ring pool**: which cache region (ring) each seat holds and which are free. A
/// ring is taken from the front of the free list and given back to its end, so the longest-idle ring is reused
/// last. A dry pool hands a seat that needs a ring the ring of the least recently followed seat that holds no
/// promise (its request is over: it keeps its target context, only its drafter context goes cold), and failing
/// one the ring of a promised seat that has appended in none of the last [`tenta_pool_runtime::RING_RECLAIM_PASSES`] target passes
/// ([`Self::reclaim`]). Pure
/// bookkeeping, tested without a card; every rank of a drafter split over a tensor group keeps its own and
/// makes the same calls, so every rank's pool names the same seats.
///
/// **The table, the pass clock, the pins, the promises, the rides and the two-tier reclaim are the
/// shared Ring kind's** ([`tenta_pool_runtime::PoolRecords`], ADR-0069 step 4, AMD's adoption): a
/// counted road of `rings` rings (the drafter's [`RingCache`] reserves that many records on every
/// road), the free order the one free longest, every seat's promise unsaid until the target says it.
/// Which rings hold memory stays the housing's, read through the `prefer` of a take. A take whose map
/// the housing refuses gives the ring back as before ([`DFlashDrafter`]'s `acquire_ring`), so the
/// ring goes to the end of the free list, its seat counted followed and its ride ended.
///
/// **While the drafter is attached its rings are the target's table** (ADR-0069 step 4, the shared
/// demand): the attach lends the pool's rings to the target engine's one table
/// ([`Self::lend_to`], `PoolRecords::swap_rings`) and every word of the pool is made on that table
/// from then; the detach takes them back into a table of the pool's own ([`Self::take_back`]). The
/// drafter notes each seat's known context into it ([`Self::note_context`]), so the target's demand
/// reads the drafter's `held` from the table.
#[derive(Debug)]
pub(crate) struct RingPool {
    records: crate::kernels::schedule::SharedRecords,
}

/// A ring of the shared table as the drafter names it.
fn ring_of(slot: u32) -> usize {
    usize::try_from(slot).unwrap_or(usize::MAX)
}

impl RingPool {
    pub(crate) fn new(seats: usize, rings: usize) -> Self {
        Self {
            records: std::rc::Rc::new(std::cell::RefCell::new(Self::own_table(seats, rings))),
        }
    }

    /// A table of the pool's own: `rings` rings over `seats` ids, no other record.
    fn own_table(seats: usize, rings: usize) -> tenta_pool_runtime::PoolRecords {
        tenta_pool_runtime::PoolRecords::new(
            seats,
            tenta_pool_runtime::RecordCaps::counted(0, 0, 0, rings),
            tenta_pool_runtime::RecordRule::default(),
        )
    }

    /// **Lends the pool's rings to `records`** (the target engine's one table, at the attach): the
    /// rings, which seat holds which, the clock, the pins, the rides, the known contexts and the dry
    /// count move into it, and every word of the pool is made on it from now. `false`, and nothing
    /// moves, where its id bound is not the pool's.
    pub(crate) fn lend_to(&mut self, records: &crate::kernels::schedule::SharedRecords) -> bool {
        if std::rc::Rc::ptr_eq(&self.records, records) {
            return true;
        }
        let lent = records
            .borrow_mut()
            .swap_rings(&mut self.records.borrow_mut());
        if lent {
            self.records = std::rc::Rc::clone(records);
        }
        lent
    }

    /// **Takes the rings back from the table they were lent to** (the detach): they move into a
    /// table of the pool's own, and the target's table holds no ring again.
    pub(crate) fn take_back(&mut self) {
        let seats = self.records.borrow().seats();
        let mut own = Self::own_table(seats, 0);
        if own.swap_rings(&mut self.records.borrow_mut()) {
            self.records = std::rc::Rc::new(std::cell::RefCell::new(own));
        }
        // the target keeps its table; the drafter holds no share of it from here (the engine's and
        // the loaded drafter's `Send` arguments rest on no table being shared past the attach)
        debug_assert_eq!(std::rc::Rc::strong_count(&self.records), 1);
    }

    /// **Notes whether the drafter knows `seat`'s context** (its `held` is `Some`): the target's
    /// demand reads it from the table; a context forgotten ends the ring's ride.
    pub(crate) fn note_context(&mut self, seat: usize, known: bool) {
        self.records.borrow_mut().note_context(seat, known);
    }

    /// **Notes whether `seat` holds a promise** (its target's request is granted, or over): a dry
    /// pool hands over the ring of a seat that holds none first ([`Self::reclaim`]). A promise given
    /// back takes the ring's hold with it ([`Self::hold_ahead`]).
    #[cfg(test)]
    pub(crate) fn promise(&mut self, seat: usize, promised: bool) {
        self.records.borrow_mut().promise(seat, promised);
    }

    /// **Notes whether `seat`'s ring rides its promise** (the ring rule of 2026-11-19): `true` where
    /// the target held a ring's bytes ahead beside the seat's promise, `false` where it could not (the
    /// seat's ring stays optional) or the hold ended.
    pub(crate) fn hold_ahead(&mut self, seat: usize, held: bool) {
        self.records.borrow_mut().hold_ahead(seat, held);
    }

    /// Whether `seat`'s ring rides its promise ([`Self::hold_ahead`]), its context is known and it
    /// holds no ring yet.
    pub(crate) fn held_ahead(&self, seat: usize) -> bool {
        self.records.borrow().held_ahead(seat)
    }

    /// **Pins or unpins `seat`'s ring**: a pinned seat's ring is never handed to another seat by
    /// [`Self::reclaim`] or [`Self::reclaim_unbacked`], however long it has not appended (an import's
    /// copies write it while its seat takes no word).
    pub(crate) fn pin(&mut self, seat: usize, pinned: bool) {
        self.records.borrow_mut().pin(seat, pinned);
    }

    /// Every ring back in the pool, no seat holding one.
    pub(crate) fn reset(&mut self) {
        self.records.borrow_mut().reset_rings();
    }

    /// `seat`'s ring, taking one if it holds none; `None` when the pool is dry or the seat is outside it.
    #[cfg(test)]
    pub(crate) fn take(&mut self, seat: usize) -> Option<usize> {
        self.take_preferring(seat, |_| false)
    }

    /// **[`Self::take`], a free ring for which `prefer` holds first** (the one byte budget's rings,
    /// [`crate::kernels::ring_cache`]: a ring given back stays mapped, and the next take reuses it
    /// before it maps another). Among the preferred, and among the others, the front of the free list
    /// first, as [`Self::take`].
    pub(crate) fn take_preferring(
        &mut self,
        seat: usize,
        prefer: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        let taken = self.records.borrow_mut().take_preferring(
            tenta_pool_runtime::RecordKind::Ring,
            seat,
            |slot| prefer(ring_of(slot)),
        );
        match taken {
            tenta_pool_runtime::TakeOutcome::Taken { slot, .. } => Some(ring_of(slot)),
            tenta_pool_runtime::TakeOutcome::NoSlot
            | tenta_pool_runtime::TakeOutcome::Dry { .. } => None,
        }
    }

    /// The rings no seat holds, in free-list order.
    pub(crate) fn free_list(&self) -> Vec<usize> {
        self.records
            .borrow()
            .free_slots(tenta_pool_runtime::RecordTable::Rings)
            .into_iter()
            .map(ring_of)
            .collect()
    }

    /// **A target pass ran and appended to `seats`** (none for a pass that fed no drafter): the pass is
    /// counted, and each of them that holds a ring appended at it.
    pub(crate) fn appended(&mut self, seats: impl IntoIterator<Item = usize>) {
        self.records.borrow_mut().appended(seats);
    }

    /// **Hands `seat` the ring of an idle seat when the pool is dry**: among the seats that hold one, are
    /// not `busy` (this pass's seats) and are not pinned, first those that hold no promise (the
    /// 3090's finding: the idle-pass bound cannot fire for a request arriving right after a burst, so a
    /// newcomer found the pool dry and drafted nothing), then the promised ones that appended in none of
    /// the last [`tenta_pool_runtime::RING_RECLAIM_PASSES`] passes; within each, the seat that appended longest ago (the
    /// lower seat first). Answers that seat, which holds no ring now and whose drafter context the
    /// caller forgets (its target context stays); `None`, and nothing moves, when no seat qualifies or
    /// `seat` already holds a ring or is outside the pool. The shared
    /// [`tenta_pool_runtime::PoolRecords::reclaim_ring`].
    pub(crate) fn reclaim(&mut self, seat: usize, busy: &[usize]) -> Option<usize> {
        self.records.borrow_mut().reclaim_ring(seat, busy)
    }

    /// **[`Self::reclaim`] beside free rings the device cannot back** (the one byte budget's rings: a
    /// free ring has no memory behind it and the budget holds none for it), so an idle seat's ring,
    /// whose memory is mapped, is handed over under the same rule: the victim's very ring, the free
    /// list as it was.
    pub(crate) fn reclaim_unbacked(&mut self, seat: usize, busy: &[usize]) -> Option<usize> {
        self.records
            .borrow_mut()
            .reclaim_ring_beside_unbacked(seat, busy)
    }

    /// Gives `seat`'s ring back, if it holds one.
    pub(crate) fn give(&mut self, seat: usize) {
        let _ = self
            .records
            .borrow_mut()
            .give(tenta_pool_runtime::RecordKind::Ring, seat);
    }

    pub(crate) fn region(&self, seat: usize) -> Option<usize> {
        self.records
            .borrow()
            .slot(tenta_pool_runtime::RecordKind::Ring, seat)
            .map(ring_of)
    }

    pub(crate) fn rings(&self) -> usize {
        self.records.borrow().caps().ring.unwrap_or(0)
    }

    /// The free rings: on a counted road what a take can still reach by count.
    pub(crate) fn free(&self) -> usize {
        self.records
            .borrow()
            .takeable(tenta_pool_runtime::RecordKind::Ring)
    }

    pub(crate) fn dry(&self) -> u64 {
        self.records.borrow().dry()
    }

    pub(crate) fn count_dry(&mut self) {
        self.records.borrow_mut().count_dry();
    }
}

/// **The drafter resident beside a target**, with a ring from the pool for each seat that drafts.
pub struct DFlashDrafter {
    shape: DFlashShape,
    /// The resident image: the drafter model's own weights, shared with the model record that
    /// loaded them, so a target that drafts with it keeps it alive.
    weights: std::rc::Rc<MemoryBuffer>,
    context: Vec<Plane>,
    context_key: Vec<Plane>,
    context_value: Vec<Plane>,
    context_norm: u64,
    output_norm: u64,
    layers: Vec<DrafterLayer>,
    /// **Every layer's ring keys and values** ([`RingCache`]): buffers backed at the load, or ring
    /// records of the one byte budget mapped when a seat takes its ring.
    rings: RingCache,
    block_table: MemoryBuffer,
    block_map: BlockTable,
    /// Positions a seat's drafter cache can hold, the block included.
    capacity: usize,
    /// **How many positions of each seat hold drafter keys**, or `None` when a pass wrote the seat
    /// out of order and its context is unknown.
    held: Vec<Option<usize>>,
    /// **The ring (cache region) each seat holds**, taken at the seat's first append and given back with
    /// its sequence. A ring implies a known context (`held` is `Some`).
    pool: RingPool,
    /// **The logical position each seat's physical position zero holds**: the window's start.
    base: Vec<usize>,
    /// **The first position of each seat's window a followed pass wrote** (ABI 48): the positions
    /// before it were passed over ([`Self::pass_over`]) and the ring holds no keys for them, so a
    /// snapshot carries none of them and a cut below it leaves the context unknown.
    real: Vec<usize>,
    /// Where a sliding window's kept rows wait between their two copies.
    stage: MemoryBuffer,
    append: AppendBuffers,
    draft: DraftBuffers,
    /// The seats one draft pass carries.
    draft_seats: usize,
    selector: Option<Selector>,
    trace: Option<DraftTrace>,
    /// Rows of `-0.0` ([`fold_drafter_norms`]).
    negative_zero: MemoryBuffer,
}

pub(crate) fn q8_plane(
    layout: &DFlashLayout,
    kind: DFlashMatrix,
    index: usize,
) -> io::Result<Plane> {
    let placed = layout
        .placed_matrix(kind, index)
        .map_err(|error| refused(error.to_string()))?;
    Ok(Plane {
        offset: placed.offset as u64,
        scales: 0,
        rows: placed.rows,
        groups: placed.rows / 32,
        columns: placed.columns,
        kind: Kind::Q8,
        bytes: placed.bytes(),
        block_bytes: DFLASH_Q8_STEP_BYTES,
        group_shift: 5,
        tensor_scale: 1.0,
    })
}

pub(crate) fn vector_va(
    base: u64,
    layout: &DFlashLayout,
    kind: DFlashVector,
    index: usize,
) -> io::Result<u64> {
    layout
        .placed_vector(kind, index)
        .map(|placed| base + placed.offset as u64)
        .map_err(|error| refused(error.to_string()))
}

/// A tile of `rows` half-precision rows `columns` wide: whole groups of sixteen.
pub(crate) fn tile_bytes(rows: usize, columns: usize) -> u64 {
    (rows.next_multiple_of(16) * columns * 2) as u64
}

/// **Every device allocation a drafter makes besides its image, by size** — the one source of the
/// sizes [`DFlashDrafter::new`] allocates and of [`DFlashDrafter::device_bytes`], which placement
/// counts before anything is loaded, so the two cannot disagree.
struct DrafterBuffers {
    /// Each of the `2 × layers` key and value caches: none where the rings are records of the one
    /// byte budget ([`RingMode::Records`]), which maps a ring when a seat takes it.
    cache: u64,
    /// The positions a ring holds and the bytes from one ring's region to the next.
    ring: usize,
    stride: u64,
    /// The identity block table.
    table: u64,
    /// The ring's slide stage.
    stage: u64,
    /// The append's accumulated projection, which the drafter allocates at its load.
    accumulated: u64,
    /// The append's other buffers, housed at attach ([`AppendRoom`]): only their load stash is
    /// allocated with the drafter.
    append: AppendSizes,
    draft_rows: usize,
    /// The draft's hidden, normed, tile, conv, coefficients, query, key, value, attended,
    /// projected, gate, up and logits buffers, and the attention's split scratch.
    draft: [u64; 14],
    /// The rows of `-0.0` the folded normalizations add as their second partial (TF-P02-095 S22,
    /// [`fold_drafter_norms`]): as many as the wider of a draft and the widest verify pass, so a
    /// prompt's append, which is wider, keeps its addition rather than holding tens of megabytes
    /// the card's other buffers need at long contexts.
    negative_zero: u64,
}

impl DrafterBuffers {
    fn of(
        shape: &DFlashShape,
        rings: usize,
        append_rows: usize,
        draft_seats: usize,
        mode: RingMode,
    ) -> io::Result<(Self, BlockTable)> {
        let append_rows = append_rows.max(16).next_multiple_of(16);
        let ring = ring_positions(append_rows);
        // **A region of the table spans one ring's stride**: a ring's own positions under every pool
        // kind on the wire, a whole ring record (every layer and a tail block) under the one budget
        let row = (CACHE_ROW * 2) as u64;
        let stride = match mode {
            RingMode::Buffers => ring as u64 * row,
            RingMode::Records => crate::kernels::ring_cache::record_stride(
                shape.layers,
                ring as u64 * row,
                BLOCK_POSITIONS as u64 * row,
            ),
        };
        let region_positions =
            usize::try_from(stride / row).map_err(|_| refused("a ring past usize"))?;
        let geometry = CacheGeometry::new(region_positions, rings, CACHE_ROW, BLOCK_POSITIONS)
            .map_err(io::Error::other)?;
        let block_map = BlockTable::identity(geometry).map_err(io::Error::other)?;
        let d = shape.model_dim;
        let f32_rows = |rows: usize, width: usize| (rows * width * 4) as u64;
        // At least one tile of sixteen: the products cover a narrower pass to sixteen rows.
        let rows = (draft_seats.max(1).next_power_of_two() * shape.block_size).max(16);
        let widest = d.max(shape.hidden_dim).max(shape.query_width());
        Ok((
            Self {
                // One block past the last a region names: the flash attention reads one tile past
                // its last, and the identity table's slack entry repeats the region's last block.
                cache: match mode {
                    RingMode::Buffers => ((rings * ring + BLOCK_POSITIONS) * CACHE_ROW * 2) as u64,
                    RingMode::Records => 0,
                },
                ring,
                stride,
                table: block_map.to_le_bytes().len() as u64,
                stage: (KEPT_POSITIONS * CACHE_ROW * 2) as u64,
                accumulated: f32_rows(append_rows, d),
                append: AppendSizes {
                    rows: append_rows,
                    tile: tile_bytes(append_rows, d),
                    part: f32_rows(append_rows, d),
                    key: f32_rows(append_rows, CACHE_ROW),
                    value: f32_rows(append_rows, CACHE_ROW),
                    stash_row: f32_rows(1, d) * shape.target_layers.len() as u64,
                },
                draft_rows: rows,
                draft: [
                    f32_rows(rows, d),
                    f32_rows(rows, d),
                    tile_bytes(rows, widest),
                    f32_rows(rows, d),
                    f32_rows(rows, shape.conv_rows()),
                    f32_rows(rows, shape.query_width()),
                    f32_rows(rows, CACHE_ROW),
                    f32_rows(rows, CACHE_ROW),
                    f32_rows(rows, shape.query_width()),
                    f32_rows(rows, d),
                    f32_rows(rows, shape.hidden_dim),
                    f32_rows(rows, shape.hidden_dim),
                    f32_rows(rows, shape.vocabulary as usize),
                    (draft_seats.max(1) * DFLASH_SPLIT_REGION) as u64,
                ],
                negative_zero: f32_rows(rows.max(FOLDED_APPEND_ROWS), d),
            },
            block_map,
        ))
    }

    /// **The device bytes these buffers take at the drafter's load**, each rounded to the card's allocation
    /// granule ([`granule_bytes`]): every buffer but the append's housed rows, whose load stash alone is here
    /// ([`AppendSizes::own_bytes`] is what an attach beside a target that lends none adds).
    fn device_bytes(&self, layers: usize) -> u64 {
        let rounded = granule_bytes;
        // rings of records hold their zero seed beside them (`RingCache::records`); a zero cache is
        // exactly `RingMode::Records`, since housed rings always cut a nonzero cache buffer
        let (cache, seed) = if self.cache == 0 {
            (0, crate::kernels::ring_cache::records_device_bytes())
        } else {
            (rounded(self.cache), 0)
        };
        (2 * layers as u64) * cache
            + seed
            + rounded(self.table)
            + rounded(self.stage)
            + rounded(self.accumulated)
            + rounded(self.append.stash(self.append.load_stash_rows()))
            + self.draft.iter().map(|&bytes| rounded(bytes)).sum::<u64>()
            + rounded(self.negative_zero)
    }
}

/// **What one device allocation of `bytes` can take of the card**: whole allocation granules
/// ([`crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES`]), as the target's working set is
/// charged, at least a page.
const fn granule_bytes(bytes: u64) -> u64 {
    let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
    crate::kernels::qwen::allocation_bytes(bytes).div_ceil(granule) * granule
}

impl DFlashDrafter {
    /// **The device bytes a drafter for `shape` takes with `seats` seats** appending prompt passes
    /// of `append_rows`: its image and every buffer [`Self::new`] allocates, rounded as the
    /// allocator rounds them — what placement counts before the drafter or its target is loaded
    /// (TF-P02-021). The `append_rows` and `draft_seats` the plugin's seal passes are the load's
    /// plan's prompt pass (ABI 22) and `seats.min(`[`crate::kernels::schedule::DRAFT_SEATS`]`)`.
    /// **The append's rows are not among them** (owner decision of 2026-11-13): one whole card lends
    /// them from its target's feed-forward rows, and an attach beside any other target allocates
    /// [`Self::unlent_bytes`].
    ///
    /// **Every ring is a record backed at the attach** beside a target cut at its size (a drafter's
    /// rings are reserved as records at its load whatever pool kind it names, 2026-11-15): the
    /// fixed part and every ring's record, each a whole number of granules.
    pub fn device_bytes(shape: &DFlashShape, seats: usize, append_rows: usize) -> io::Result<u64> {
        let fixed = Self::device_bytes_in(shape, seats, append_rows, RingMode::Records)?;
        let record = Self::ring_record_bytes(shape, append_rows)?;
        Ok(fixed + dflash_pool_rings(seats) as u64 * record)
    }

    /// **[`Self::device_bytes`] for rings housed as `mode` says**: under the one byte budget
    /// ([`RingMode::Records`]) no ring is among them, every ring a record of the budget
    /// ([`Self::ring_record_bytes`]) mapped when a seat takes it.
    pub fn device_bytes_in(
        shape: &DFlashShape,
        seats: usize,
        append_rows: usize,
        mode: RingMode,
    ) -> io::Result<u64> {
        let layout = DFlashLayout::of(shape).map_err(|error| refused(error.to_string()))?;
        let (buffers, _) = DrafterBuffers::of(
            shape,
            dflash_pool_rings(seats),
            append_rows,
            seats.min(crate::kernels::schedule::DRAFT_SEATS),
            mode,
        )?;
        Ok(granule_bytes(layout.device_bytes() as u64) + buffers.device_bytes(shape.layers))
    }

    /// **One ring record of the one byte budget** for appends of `append_rows`
    /// ([`RingMode::Records`]): every layer's keys and values of a ring and a tail block, in whole
    /// granules.
    pub fn ring_record_bytes(shape: &DFlashShape, append_rows: usize) -> io::Result<u64> {
        DrafterBuffers::of(shape, 1, append_rows, 1, RingMode::Records).map(|(b, _)| b.stride)
    }

    /// **The device bytes an attach beside a target that lends no rows adds** ([`Self::house_own`]):
    /// the append's tile, part, key and value rows and a stash of every row of an `append_rows` pass.
    pub fn unlent_bytes(shape: &DFlashShape, append_rows: usize) -> io::Result<u64> {
        let (buffers, _) = DrafterBuffers::of(shape, 1, append_rows, 1, RingMode::Buffers)?;
        Ok(buffers.append.own_bytes())
    }

    /// **The bytes rank zero of a tensor group holds of the halves of this drafter's feed-forwards**
    /// (TF-P02-095 S12): [`Self::mlp_shard_layout`]'s packing, one allocation in whole granules; zero
    /// where the drafter does not halve them ([`Self::splits_mlp`], the split's fit over the
    /// exchange at the drafter's own width).
    pub fn mlp_shard_device_bytes(shape: &DFlashShape) -> io::Result<u64> {
        let half = shape.hidden_dim / 2;
        let down_rows = shape.model_dim / 2;
        let splits = shape.layers <= SPLIT_MLP_LAYERS
            && shape.hidden_dim.is_multiple_of(256)
            && half.is_multiple_of(128)
            && down_rows.is_multiple_of(128)
            && crate::kernels::schedule::draft_split_fits(
                shape.model_dim,
                shape.model_dim,
                shape.hidden_dim,
                0,
                Some(16),
            );
        if !splits {
            return Ok(0);
        }
        let layout = DFlashLayout::of(shape).map_err(|error| refused(error.to_string()))?;
        let mut at = 0_u64;
        for layer in 0..shape.layers {
            for (kind, rows) in [
                (DFlashMatrix::Gate, half),
                (DFlashMatrix::Up, half),
                (DFlashMatrix::Down, down_rows),
            ] {
                let run = plane_rows(&q8_plane(&layout, kind, layer)?, 0, rows)?;
                at += run.bytes.next_multiple_of(256) as u64;
            }
        }
        Ok(granule_bytes(at))
    }

    /// **The host bytes a drafter for `shape` holds**: its image's host tables, the selector's two
    /// codebooks (none without one), held once from the load's reservation to the drafter's drop.
    /// Placement charges them to the host tier before anything is loaded, as
    /// [`Self::device_bytes`] is charged to the card.
    pub fn host_bytes(shape: &DFlashShape) -> io::Result<u64> {
        let layout = DFlashLayout::of(shape).map_err(|error| refused(error.to_string()))?;
        Ok((layout.total_bytes() - layout.device_bytes()) as u64)
    }

    /// **Uploads a drafter image** laid out by [`DFlashLayout::of`] for `shape`: its card part into
    /// device memory, and its host tables (none without a selector) answered beside it, in one
    /// fallible allocation.
    pub fn upload(
        context: &NativeContext,
        shape: &DFlashShape,
        image: &[u8],
    ) -> io::Result<(std::rc::Rc<MemoryBuffer>, Vec<u8>)> {
        let layout = DFlashLayout::of(shape).map_err(|error| refused(error.to_string()))?;
        if image.len() != layout.total_bytes() {
            return Err(refused(format!(
                "a drafter image of {} bytes; its layout is {}",
                image.len(),
                layout.total_bytes()
            )));
        }
        let (card, tables) = image.split_at(layout.device_bytes());
        let mut weights = device(context, card.len() as u64)?;
        weights.hold_as(crate::memory::ChargedAs::Weights);
        weights.write(0, card)?;
        let mut held = Vec::new();
        held.try_reserve_exact(tables.len())
            .map_err(|error| refused(format!("the drafter's host tables: {error}")))?;
        held.extend_from_slice(tables);
        Ok((std::rc::Rc::new(weights), held))
    }

    /// **Makes a drafter resident**: its image `weights` (laid out by [`DFlashLayout::of`] for
    /// `shape`), a [`RING_POSITIONS`]-position cache for each of `seats`, and buffers for an append
    /// of up to `append_rows` rows and a draft of up to `draft_seats` seats — everything it will
    /// ever allocate, so the memory is taken when the drafter loads. `tables` is the image's host
    /// part, past [`DFlashLayout::device_bytes`]: the selector's codebooks, empty without one. It
    /// is moved in and read in place, never copied.
    pub fn new(
        native: &NativeContext,
        shape: DFlashShape,
        weights: std::rc::Rc<MemoryBuffer>,
        tables: Vec<u8>,
        seats: usize,
        append_rows: usize,
        draft_seats: usize,
    ) -> io::Result<Self> {
        Self::with_rings(
            native,
            shape,
            weights,
            tables,
            (seats, append_rows, draft_seats),
            RingMode::Buffers,
        )
    }

    /// **[`Self::new`] with its rings housed as `mode` says**: buffers backed here
    /// ([`RingMode::Buffers`], every pool kind on the wire), or ring records reserved here and mapped
    /// from the one byte budget of the target it attaches to when a seat takes its ring
    /// ([`RingMode::Records`], the memory plan's S4b).
    pub fn with_rings(
        native: &NativeContext,
        shape: DFlashShape,
        weights: std::rc::Rc<MemoryBuffer>,
        tables: Vec<u8>,
        (seats, append_rows, draft_seats): (usize, usize, usize),
        mode: RingMode,
    ) -> io::Result<Self> {
        let layout = DFlashLayout::of(&shape).map_err(|error| refused(error.to_string()))?;
        if shape.has_layer_windows() {
            return Err(refused(
                "the drafter's layers attend under their own windows: the mixed engine's drafter \
                 computes one unmasked radius (Gemma 4's drafter drafts on its own engine)",
            ));
        }
        if shape.kv_width() != CACHE_ROW || shape.head_dim != 128 || shape.heads != 32 {
            return Err(refused(
                "the drafter's attention programs are compiled for 32 heads of 128 over 8",
            ));
        }
        // The programs' compiled constants (review L3): the attention's inclusive radius of 2047,
        // the convolution's block mask and group shift.
        if shape.radius != 2047
            || !shape.block_size.is_power_of_two()
            || !shape.conv_group.is_power_of_two()
            || !shape.model_dim.is_multiple_of(256)
        {
            return Err(refused(
                "the drafter's programs are compiled for a radius of 2047, a power-of-two block \
                 and convolution group, and a width of whole 256-column steps",
            ));
        }
        if tables.len() != layout.total_bytes() - layout.device_bytes() {
            return Err(refused(format!(
                "{} bytes of host tables; the layout holds {}",
                tables.len(),
                layout.total_bytes() - layout.device_bytes()
            )));
        }
        let base = weights.va();
        let mut layers = Vec::with_capacity(shape.layers);
        for layer in 0..shape.layers {
            let plane = |kind| q8_plane(&layout, kind, layer);
            let vector = |kind| vector_va(base, &layout, kind, layer);
            layers.push(DrafterLayer {
                pre_mixer_norm: vector(DFlashVector::PreMixerNorm)?,
                mixer_conv: plane(DFlashMatrix::MixerConv)?,
                mixer_pre: vector(DFlashVector::MixerPreConv)?,
                mixer_post: vector(DFlashVector::MixerPostConv)?,
                query: plane(DFlashMatrix::Query)?,
                key: plane(DFlashMatrix::Key)?,
                value: plane(DFlashMatrix::Value)?,
                query_norm: vector(DFlashVector::QueryNorm)?,
                key_norm: vector(DFlashVector::KeyNorm)?,
                output: plane(DFlashMatrix::Output)?,
                pre_mlp_norm: vector(DFlashVector::PreMlpNorm)?,
                mlp_conv: plane(DFlashMatrix::MlpConv)?,
                mlp_pre: vector(DFlashVector::MlpPreConv)?,
                mlp_post: vector(DFlashVector::MlpPostConv)?,
                gate: plane(DFlashMatrix::Gate)?,
                up: plane(DFlashMatrix::Up)?,
                down: plane(DFlashMatrix::Down)?,
            });
        }
        let context = (0..shape.target_layers.len())
            .map(|index| q8_plane(&layout, DFlashMatrix::Context, index))
            .collect::<io::Result<Vec<_>>>()?;
        let context_key = (0..shape.layers)
            .map(|layer| q8_plane(&layout, DFlashMatrix::ContextKey, layer))
            .collect::<io::Result<Vec<_>>>()?;
        let context_value = (0..shape.layers)
            .map(|layer| q8_plane(&layout, DFlashMatrix::ContextValue, layer))
            .collect::<io::Result<Vec<_>>>()?;
        let context_norm = vector_va(base, &layout, DFlashVector::ContextNorm, 0)?;
        let output_norm = vector_va(base, &layout, DFlashVector::OutputNorm, 0)?;

        let capacity = ring_positions(append_rows.max(16).next_multiple_of(16));
        if shape.radius + 2 * shape.block_size + 2 * BLOCK_POSITIONS > KEPT_POSITIONS {
            return Err(refused(
                "the drafter reaches past what a seat's window keeps",
            ));
        }
        let rings = dflash_pool_rings(seats);
        let (sizes, block_map) = DrafterBuffers::of(&shape, rings, append_rows, draft_seats, mode)?;
        let table = block_map.to_le_bytes();
        let mut block_table = device(native, sizes.table)?;
        block_table.write(0, &table)?;
        let row = (CACHE_ROW * 2) as u64;
        let ring_cache = match mode {
            RingMode::Buffers => {
                let mut keys = Vec::with_capacity(shape.layers);
                let mut values = Vec::with_capacity(shape.layers);
                for _ in 0..shape.layers {
                    keys.push(device(native, sizes.cache)?);
                    values.push(device(native, sizes.cache)?);
                }
                RingCache::buffers(keys, values, sizes.ring as u64 * row)
            }
            RingMode::Records => RingCache::records(
                native,
                rings,
                shape.layers,
                sizes.ring as u64 * row,
                BLOCK_POSITIONS as u64 * row,
            )?,
        };
        debug_assert_eq!(ring_cache.stride(), sizes.stride);
        let append = AppendBuffers {
            rows: sizes.append.rows,
            accumulated: device(native, sizes.accumulated)?,
            room: AppendRoom::new(
                device(native, sizes.append.stash(sizes.append.load_stash_rows()))?,
                sizes.append,
            )?,
        };
        let rows = sizes.draft_rows;
        let [
            hidden,
            normed,
            tile,
            conv,
            coefficients,
            query,
            key,
            value,
            attended,
            projected,
            gate,
            up,
            logits,
            split,
        ] = sizes.draft;
        let draft = DraftBuffers {
            rows,
            ids: host(native, (rows * 4) as u64)?,
            hidden: device(native, hidden)?,
            normed: device(native, normed)?,
            tile: device(native, tile)?,
            conv: device(native, conv)?,
            coefficients: device(native, coefficients)?,
            query: device(native, query)?,
            key: device(native, key)?,
            value: device(native, value)?,
            attended: device(native, attended)?,
            projected: device(native, projected)?,
            gate: device(native, gate)?,
            up: device(native, up)?,
            logits: device(native, logits)?,
            selection: host(native, (rows * 4) as u64)?,
            split: device(native, split)?,
        };
        // every byte of the allocation, so the bound the fold checks is the buffer's own size
        let mut negative_zero = device(native, sizes.negative_zero)?;
        let words = negative_zero.size() / 4;
        negative_zero.write(0, &NEGATIVE_ZERO_BITS.to_le_bytes().repeat(words))?;
        let selector = Selector::load(native, &layout, &shape, tables, rows)?;
        Ok(Self {
            shape,
            weights,
            context,
            context_key,
            context_value,
            context_norm,
            output_norm,
            layers,
            rings: ring_cache,
            block_table,
            block_map,
            capacity,
            held: vec![Some(0); seats],
            pool: RingPool::new(seats, dflash_pool_rings(seats)),
            base: vec![0; seats],
            real: vec![0; seats],
            stage: device(native, sizes.stage)?,
            append,
            draft,
            draft_seats: draft_seats.max(1).next_power_of_two(),
            selector,
            trace: None,
            negative_zero,
        })
    }

    /// **Houses the append's rows in the target's `lent` rows** (one whole card, owner decision of
    /// 2026-11-13), `false` (nothing changed) where they do not hold them.
    pub(crate) fn house_lent(&mut self, lent: &TargetRows) -> bool {
        self.append.room.house_lent(lent)
    }

    /// **Houses the append's rows in buffers of the drafter's own** ([`Self::unlent_bytes`]), beside a
    /// target that lends none (a tensor group, a pipeline stage) or for a card test of the drafter
    /// alone.
    pub fn house_own(&mut self, native: &NativeContext) -> io::Result<()> {
        self.append.room.house_own(native)
    }

    /// Gives the append's rows back at detach: a target's are its own again, the drafter's own freed.
    pub(crate) fn unhouse(&mut self) {
        self.append.room.unhouse();
    }

    /// Gives every ring back and draws them on no ledger (the detach).
    pub(crate) fn undraw_rings(&mut self) -> io::Result<()> {
        self.rings.undraw()
    }

    /// The device bytes its attach allocated for the append's rows ([`Self::unlent_bytes`] or nothing).
    pub(crate) fn own_rows_bytes(&self) -> u64 {
        self.append.room.own_bytes()
    }

    /// Every layer's ring keys then values, read back (a card test's comparison).
    #[cfg(test)]
    pub(crate) fn ring_bytes(&self) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for buffer in self.rings.buffers_of() {
            let at = bytes.len();
            bytes.resize(at + buffer.size(), 0);
            buffer.read(0, &mut bytes[at..])?;
        }
        Ok(bytes)
    }

    /// **[`fold_drafter_norms`] over one of this drafter's plans**, against its rows of `-0.0`.
    pub(crate) fn fold_plan(&self, plan: &mut Vec<Dispatch>) {
        fold_drafter_norms(plan, self.negative_zero.va(), self.negative_zero.size());
    }

    /// **Starts leaving every pass's intermediates in host memory** for a numerical oracle
    /// (TF-P02-095; development only, see [`DraftTrace`]).
    pub fn enable_trace(&mut self, native: &NativeContext) -> io::Result<()> {
        let d = self.shape.model_dim;
        let append_rows = self.append.rows;
        let rows = self.draft.rows;
        let f32_bytes = |count: usize| (count * 4) as u64;
        self.trace = Some(DraftTrace {
            features: host(
                native,
                f32_bytes(self.shape.target_layers.len() * append_rows * d),
            )?,
            context: host(native, f32_bytes(append_rows * d))?,
            keys: host(
                native,
                f32_bytes(self.shape.layers * append_rows * CACHE_ROW),
            )?,
            values: host(
                native,
                f32_bytes(self.shape.layers * append_rows * CACHE_ROW),
            )?,
            block: host(native, f32_bytes((2 * self.shape.layers + 2) * rows * d))?,
            logits: host(native, f32_bytes(rows * self.shape.vocabulary as usize))?,
            append_rows: 0,
            draft_rows: 0,
            append_capacity: append_rows,
            draft_capacity: rows,
        });
        Ok(())
    }

    /// **The selector's view of the last draft pass's first `rows` compacted proposal rows**:
    /// each row's sixteen candidate indices and logits, and its projected hidden state. `None`
    /// without a selector. Development only, beside [`Self::trace`].
    pub fn selector_rows(&self, rows: usize) -> io::Result<Option<SelectorRows>> {
        let Some(selector) = &self.selector else {
            return Ok(None);
        };
        let (indices, values) = selector.candidates(rows, self.shape.vocabulary)?;
        Ok(Some((
            indices,
            values,
            selector.hidden.read_f32(0, rows * selector.rank)?,
        )))
    }

    /// The last traced pass's intermediates, when tracing is on.
    #[must_use]
    pub const fn trace(&self) -> Option<&DraftTrace> {
        self.trace.as_ref()
    }

    #[must_use]
    pub const fn shape(&self) -> &DFlashShape {
        &self.shape
    }

    /// Positions of `seat` that hold drafter keys, or `None` when its context is unknown.
    #[must_use]
    pub fn held(&self, seat: usize) -> Option<usize> {
        self.held.get(seat).copied().flatten()
    }

    /// **What `--diagnostics seat-trace` prints of `seat`**: the logical position its window's first
    /// row holds and the ring it holds (`None` for none), beside the rings free.
    #[must_use]
    pub fn traced(&self, seat: usize) -> (usize, Option<usize>, usize) {
        (
            self.base.get(seat).copied().unwrap_or(0),
            self.pool.region(seat),
            self.pool.free(),
        )
    }

    /// The seats one draft pass can carry.
    #[must_use]
    pub const fn draft_seats(&self) -> usize {
        self.draft_seats
    }

    /// Whether a draft at `position` fits: always, since the seat's window slides; kept as the
    /// one place a bound would go.
    #[must_use]
    pub const fn fits(&self, _position: usize) -> bool {
        true
    }

    /// The seats this drafter was cut for.
    #[must_use]
    pub fn seats(&self) -> usize {
        self.held.len()
    }

    /// The rings of this drafter's pool.
    #[must_use]
    pub fn rings(&self) -> usize {
        self.pool.rings()
    }

    /// Whether `seat` holds a ring: only a seat that does can draft.
    #[must_use]
    pub fn has_ring(&self, seat: usize) -> bool {
        self.pool.region(seat).is_some()
    }

    /// Rings no seat holds now.
    #[must_use]
    pub fn free_rings(&self) -> usize {
        self.pool.free()
    }

    /// Appends and restores that found the pool dry since the drafter was made.
    #[must_use]
    pub fn ring_dry(&self) -> u64 {
        self.pool.dry()
    }

    /// **Takes a ring for `seat`** (or finds the one it holds): `None` when the pool is dry.
    ///
    /// **Under the one byte budget a ring is a record** ([`RingCache`]): a free ring still mapped is
    /// taken first; otherwise one is mapped from the budget, and a budget that cannot give one leaves
    /// the seat without a ring (`draft_skipped=no-room`), the ring given back, nothing taken.
    fn acquire_ring(&mut self, seat: usize) -> Option<usize> {
        let rings = &self.rings;
        let ring = self
            .pool
            .take_preferring(seat, |ring| rings.is_backed(ring))?;
        match self.rings.back(ring) {
            Ok(true) => Some(ring),
            Ok(false) | Err(_) => {
                self.pool.give(seat);
                None
            }
        }
    }

    /// **The rings no seat holds that still hold memory**, given back to the one byte budget (its
    /// spare records; [`RingCache::give_back`]); the caller has waited every queue that could read
    /// them. Answers the rings unmapped; nothing where the rings are backed at the load.
    ///
    /// # Errors
    ///
    /// A ring past the range.
    pub fn give_back_spare_rings(&mut self) -> io::Result<usize> {
        let spare = self.pool.free_list();
        self.rings.give_back(&spare)
    }

    /// **The rings draw on `ledger` from now on** (the one byte budget of the target's card), or are
    /// all backed now where the target has none ([`RingCache::draw_on`]). Nothing for rings backed at
    /// the load.
    ///
    /// # Errors
    ///
    /// A ring the card refuses, or one not yet retired.
    pub(crate) fn draw_rings_on(
        &mut self,
        ledger: Option<crate::memory::PoolLedger>,
    ) -> io::Result<()> {
        let rings = self.pool.rings();
        self.rings.draw_on(ledger, rings)
    }

    /// The rings' housing.
    #[must_use]
    pub const fn ring_cache(&self) -> &RingCache {
        &self.rings
    }

    /// The rings' housing, for the target engine's zeroing of the rings a take mapped
    /// ([`RingCache::zero_plan`]).
    pub fn ring_cache_mut(&mut self) -> &mut RingCache {
        &mut self.rings
    }

    /// `seat`'s ring read back, every layer's keys then values (a card test's comparison).
    #[cfg(test)]
    pub(crate) fn seat_ring_bytes(&self, seat: usize) -> io::Result<Vec<u8>> {
        self.rings.read_ring(self.region(seat)?)
    }

    /// **The free rings with memory behind them**: rings a seat's take reuses without mapping.
    #[must_use]
    pub fn spare_backed_rings(&self) -> usize {
        self.pool
            .free_list()
            .into_iter()
            .filter(|&ring| self.rings.is_backed(ring))
            .count()
    }

    /// **The bytes the rings `runs` would take must map** (the one byte budget's rings): a ring
    /// record for each seat of `runs` whose context is known and that holds no ring, past the free
    /// rings still mapped; zero where the rings are backed at the load.
    #[must_use]
    pub fn ring_bytes_wanted(&self, runs: &[AppendRun]) -> u64 {
        if !self.rings.on_demand() {
            return 0;
        }
        let mut seats: Vec<usize> = runs
            .iter()
            .map(|run| run.seat)
            .filter(|&seat| !self.has_ring(seat) && self.held(seat).is_some())
            .collect();
        seats.sort_unstable();
        seats.dedup();
        let spare = self
            .pool
            .free_list()
            .into_iter()
            .filter(|&ring| self.rings.is_backed(ring))
            .count();
        seats.len().saturating_sub(spare) as u64 * self.rings.stride()
    }

    /// **Gives `seat`'s ring back to the pool**, if it holds one.
    fn release_ring(&mut self, seat: usize) {
        self.pool.give(seat);
    }

    /// **Lends the rings to the target engine's one table** (the attach, ADR-0069 step 4:
    /// `RingPool::lend_to`); `false` where its id bound is not this drafter's.
    pub(crate) fn lend_rings_to(
        &mut self,
        records: &crate::kernels::schedule::SharedRecords,
    ) -> bool {
        self.pool.lend_to(records)
    }

    /// **Takes the rings back from the target's table** (the detach: `RingPool::take_back`).
    pub(crate) fn take_rings_back(&mut self) {
        self.pool.take_back();
    }

    /// **Notes whether `seat`'s ring rides its promise** ([`RingPool::hold_ahead`]).
    pub fn hold_ring_ahead(&mut self, seat: usize, held: bool) {
        self.pool.hold_ahead(seat, held);
    }

    /// **Whether `seat`'s ring rides its promise and is still to be taken**: its ring was held ahead
    /// with its promise, its context is known (its first append takes the ring) and it holds none yet.
    #[must_use]
    pub fn ring_held_ahead(&self, seat: usize) -> bool {
        self.pool.held_ahead(seat) && self.held(seat).is_some() && !self.has_ring(seat)
    }

    /// **An idle seat's ring for `seat`** ([`RingPool::reclaim`]); under the one byte budget beside
    /// free rings it cannot back too ([`RingPool::reclaim_unbacked`]).
    fn reclaim_ring(&mut self, seat: usize, busy: &[usize]) -> Option<usize> {
        if self.rings.on_demand() {
            self.pool.reclaim_unbacked(seat, busy)
        } else {
            self.pool.reclaim(seat, busy)
        }
    }

    /// The cache region of `seat`'s ring.
    fn region(&self, seat: usize) -> io::Result<usize> {
        self.pool
            .region(seat)
            .ok_or_else(|| refused("a seat that holds no drafter ring"))
    }

    /// **Forgets every seat's context**, as a drafter newly attached to a target whose seats hold
    /// nothing.
    pub fn reset(&mut self) {
        self.pool.reset();
        self.held.iter_mut().for_each(|held| *held = Some(0));
        self.base.iter_mut().for_each(|base| *base = 0);
        self.real.iter_mut().for_each(|real| *real = 0);
    }

    /// **The physical position of logical `first` for a write reaching `end`**, sliding the seat's
    /// window first when `end` would pass its end: the newest [`KEPT_POSITIONS`] before `first`
    /// move to the front of every layer's keys and values, by copies pushed onto `plan`.
    fn place(
        &mut self,
        seat: usize,
        first: usize,
        end: usize,
        plan: &mut Vec<Dispatch>,
    ) -> io::Result<usize> {
        let base = *self
            .base
            .get(seat)
            .ok_or_else(|| refused("a seat outside the drafter's"))?;
        let region = self.region(seat)?;
        let moved_base = match window_base(base, first, end, self.capacity, KEPT_POSITIONS) {
            Ok(moved) => moved,
            Err(WindowRefusal::Before) => return Err(refused("a write before the seat's window")),
            Err(WindowRefusal::Wider) => return Err(refused("a write wider than a seat's window")),
        };
        if moved_base == base {
            return Ok(first - base);
        }
        let shift = moved_base - base;
        let kept = first - moved_base;
        // The kept rows may overlap where they go, and a copy's workgroups run at once, so each
        // goes through the staging buffer: out, then back in at the front.
        let row = (CACHE_ROW * 2) as u64;
        let seat_bytes = self.rings.stride();
        let bytes = kept * CACHE_ROW * 2;
        if kept > 0 {
            for layer in 0..self.shape.layers {
                for buffer in [self.rings.key_va(layer), self.rings.value_va(layer)] {
                    let seat_start = buffer + region as u64 * seat_bytes;
                    plan.push(copy(
                        self.stage.va(),
                        seat_start + shift as u64 * row,
                        bytes,
                    ));
                    plan.push(copy(seat_start, self.stage.va(), bytes));
                }
            }
        }
        self.base[seat] = moved_base;
        Ok(first - moved_base)
    }

    /// **A seat's context is cut to `positions`.** Cutting to zero makes an unknown context known
    /// again; cutting below what it holds keeps the prefix, which the cache still holds.
    ///
    /// **A cut below the positions a followed pass wrote** ([`Self::pass_over`]) would leave a
    /// window of positions the ring holds no keys for, so the context is unknown from there.
    pub fn truncate(&mut self, seat: usize, positions: usize) {
        if positions != 0 && self.real.get(seat).is_some_and(|real| positions < *real) {
            self.forget_seat(seat);
            return;
        }
        if let Some(held) = self.held.get_mut(seat) {
            *held = match *held {
                _ if positions == 0 => Some(0),
                Some(now) => Some(now.min(positions)),
                None => None,
            };
        }
        if positions == 0 {
            // a context cut to nothing is known again
            self.pool.note_context(seat, true);
            // the sequence ended: its ring goes back to the pool
            self.release_ring(seat);
            if let Some(base) = self.base.get_mut(seat) {
                *base = 0;
            }
            if let Some(real) = self.real.get_mut(seat) {
                *real = 0;
            }
        }
    }

    /// **A seat's context starts empty at `position`** (ADR-0053 decision 6): the seat was attached
    /// to a shared prefix whose target keys this drafter never captured, so its window begins
    /// there, exactly as if it had slid past everything before. The next run the seat appends —
    /// its prompt's chunk at `position` — continues it. The drafter only proposes; the verify word
    /// decides every committed token, so a context that starts late changes acceptance, never an
    /// answer.
    pub fn start_at(&mut self, seat: usize, position: usize) {
        if let Some(held) = self.held.get_mut(seat) {
            *held = Some(position);
        }
        self.pool.note_context(seat, true);
        if let Some(base) = self.base.get_mut(seat) {
            *base = position;
        }
        if let Some(real) = self.real.get_mut(seat) {
            *real = position;
        }
    }

    /// **The bytes a snapshot page's drafter section holds** (ADR-0053 amendment of 2026-10-25):
    /// every layer's keys and then values of [`RING_SNAPSHOT_POSITIONS`] positions, layer by
    /// layer. Fixed, so a page of this drafter's target has one size whatever its seat held.
    #[must_use]
    pub fn ring_snapshot_bytes(&self) -> usize {
        self.shape.layers * 2 * RING_SNAPSHOT_POSITIONS * CACHE_ROW * 2
    }

    /// **How many positions of `seat`'s context a snapshot at `positions` carries**: the newest
    /// [`RING_SNAPSHOT_POSITIONS`] the window holds before `positions`, or zero when the seat's
    /// context does not stand exactly there (unknown, or behind or ahead of the target).
    #[must_use]
    pub fn ring_snapshot_positions(&self, seat: usize, positions: usize) -> usize {
        if !self.has_ring(seat) {
            return 0;
        }
        // what a followed pass wrote only (ABI 48): a pass passed over left no keys
        let real = self.real.get(seat).copied().unwrap_or(0);
        self.base.get(seat).map_or(0, |&base| {
            carried_positions(self.held(seat), base, positions).min(positions.saturating_sub(real))
        })
    }

    /// **The copies that put `seat`'s newest `carried` positions before `positions` into a page's
    /// drafter section at `section`**: a copy a layer's keys and one its values, each into its own
    /// [`RING_SNAPSHOT_POSITIONS`]-position slot, the carried rows at the slot's start.
    pub fn ring_snapshot_plan(
        &self,
        seat: usize,
        positions: usize,
        carried: usize,
        section: u64,
    ) -> io::Result<Vec<Dispatch>> {
        if carried == 0 || carried > self.ring_snapshot_positions(seat, positions) {
            return Err(refused(
                "a drafter snapshot of positions the seat does not hold",
            ));
        }
        let base = self.base.get(seat).copied().unwrap_or(0);
        self.ring_copies(seat, positions - carried - base, carried, section, true)
    }

    /// The buffers this drafter's rings lie in, as records arenas ([`RingCache::record_arenas`]):
    /// what a transfer's resolve names a ring a restore writes by.
    pub(crate) fn ring_arenas(&self) -> Vec<(u64, u64, u64)> {
        self.rings.record_arenas()
    }

    /// **The copies that put a page's drafter section of `carried` positions back into `seat`'s
    /// window**, at its physical start; [`Self::ring_restored`] then says where it stands.
    ///
    /// **A restore takes a ring**: `Ok(None)` when the pool is dry, and then nothing is carried (the seat
    /// restarts its context at `positions`, [`Self::ring_restored`] with nothing carried).
    pub fn ring_restore_plan(
        &mut self,
        seat: usize,
        positions: usize,
        carried: usize,
        section: u64,
    ) -> io::Result<Option<Vec<Dispatch>>> {
        if carried == 0
            || carried > RING_SNAPSHOT_POSITIONS
            || carried > positions
            || carried > self.capacity
            || seat >= self.seats()
        {
            return Err(refused("a drafter snapshot this seat's window cannot take"));
        }
        if self.acquire_ring(seat).is_none() {
            self.pool.count_dry();
            return Ok(None);
        }
        self.ring_copies(seat, 0, carried, section, false).map(Some)
    }

    /// The copies of `carried` positions between a page's drafter section at `section` and `seat`'s
    /// window from its physical position `first` ([`ring_section_copies`]), out of the window when
    /// `out`.
    fn ring_copies(
        &self,
        seat: usize,
        first: usize,
        carried: usize,
        section: u64,
        out: bool,
    ) -> io::Result<Vec<Dispatch>> {
        let region = self.region(seat)?;
        let caches = self.rings.caches();
        let window = RingWindow {
            seat_bytes: self.rings.stride(),
            seat: region,
            first,
            carried,
        };
        Ok(ring_section_copies(&caches, window, section, out)
            .into_iter()
            .map(|(destination, source, bytes)| copy(destination, source, bytes))
            .collect())
    }

    /// **`seat`'s window was restored from a snapshot of `carried` positions before
    /// `positions`**: it holds through `positions`, its window starting `carried` before. With
    /// nothing carried this is [`Self::start_at`].
    pub fn ring_restored(&mut self, seat: usize, positions: usize, carried: usize) {
        self.start_at(seat, positions);
        if let Some(base) = self.base.get_mut(seat) {
            *base = positions.saturating_sub(carried);
        }
        if let Some(real) = self.real.get_mut(seat) {
            *real = positions.saturating_sub(carried);
        }
    }

    /// **The appended runs reached the card**: each seat whose run continued its context now holds
    /// through the run's end; a run that did not continue it leaves the context unknown.
    pub fn settle_appended(&mut self, runs: &[AppendRun]) {
        for run in runs {
            if let Some(held) = self.held.get_mut(run.seat) {
                *held = match *held {
                    Some(now) if now == run.first => Some(run.first + run.length),
                    // A run that rewrites positions the context already holds — a verify of
                    // positions a commit then cut — continues from where it starts.
                    Some(now) if run.first < now => Some(run.first + run.length),
                    _ => None,
                };
                if held.is_none() {
                    self.pool.note_context(run.seat, false);
                    self.release_ring(run.seat);
                    // a context left unknown takes no ring this request
                    self.pool.hold_ahead(run.seat, false);
                }
            }
        }
    }

    /// **The runs' seats hold a context nothing can name**: a pass wrote their target keys and
    /// not these. They draft again once cut back to zero.
    pub fn forget(&mut self, runs: &[AppendRun]) {
        for run in runs {
            self.forget_seat(run.seat);
        }
    }

    /// **A seat's context is unknown from here** (a draft pass that moved its window failed); it
    /// drafts again once cut back to zero.
    pub fn forget_seat(&mut self, seat: usize) {
        if let Some(held) = self.held.get_mut(seat) {
            *held = None;
        }
        self.pool.note_context(seat, false);
        self.release_ring(seat);
        // a seat that cannot draft again this request takes no ring: nothing rides its promise
        self.pool.hold_ahead(seat, false);
    }

    /// A target pass that fed this drafter nothing ran: the ring pool's clock counts it
    /// (`RingPool::reclaim`).
    pub fn pass_unfed(&mut self) {
        self.pool.appended(std::iter::empty());
    }

    /// **Pins or unpins `seat`'s ring against reclaim** ([`RingPool::pin`]).
    pub fn pin_ring(&mut self, seat: usize, pinned: bool) {
        self.pool.pin(seat, pinned);
    }

    /// **A seat whose run was verified keeps `kept` of it**: the context holds `first + kept`.
    pub fn commit(&mut self, seat: usize, first: usize, kept: usize) {
        if let Some(held) = self.held.get_mut(seat)
            && held.is_some_and(|now| now >= first)
        {
            *held = Some(first + kept);
        }
    }

    /// **The capture of one target layer's residual**, when it is one the drafter reads: its rows
    /// turn into the half-precision tile and the context projection's columns for that layer add
    /// into the accumulated projection.
    pub fn capture_plan(
        &self,
        target_layer: usize,
        hidden: u64,
        count: usize,
    ) -> io::Result<Vec<Dispatch>> {
        let Some(index) = self
            .shape
            .target_layers
            .iter()
            .position(|layer| *layer as usize == target_layer)
        else {
            return Ok(Vec::new());
        };
        if count > self.append.rows {
            return Ok(Vec::new());
        }
        let at = self.append.room.at()?;
        let d = self.shape.model_dim;
        let base = self.weights.va();
        let first = index == 0;
        let mut plan = vec![
            half(at.tile, hidden, d, count),
            gemm(
                &self.context[index],
                if first {
                    self.append.accumulated.va()
                } else {
                    at.part
                },
                at.tile,
                base,
                count,
            )?,
        ];
        if !first {
            plan.push(add(self.append.accumulated.va(), at.part, count * d));
        }
        if let Some(trace) = &self.trace {
            plan.push(copy(
                trace.features.va() + (index * self.append.rows * d * 4) as u64,
                hidden,
                count * d * 4,
            ));
        }
        Ok(plan)
    }

    /// **[`Self::capture_plan`] with its projection put off** (TF-P02-095 S12): one target layer's
    /// rows are only copied aside here, and [`Self::stashed_capture_plan`] projects every stashed
    /// layer, in layer order, after the pass's head — the same dispatches over the same rows, so
    /// the context is the one the capture in place computes. On a tensor-parallel pair the
    /// drafter's card then does this work while the other card reads back the pass's rows, instead
    /// of making it wait at every exchange after a captured layer.
    ///
    /// **A pass wider than the stash captures in place** ([`AppendRoom::stashes`], owner decision of
    /// 2026-11-13): where the target lends the append its rows, the stash holds
    /// [`crate::kernels::append_room::STASH_ROWS`] rows, and a prompt's layers are projected as they
    /// are captured ([`Self::capture_plan`]), between two of the target's layers.
    pub fn stash_plan(
        &self,
        target_layer: usize,
        hidden: u64,
        count: usize,
    ) -> io::Result<Vec<Dispatch>> {
        let Some(index) = self
            .shape
            .target_layers
            .iter()
            .position(|layer| *layer as usize == target_layer)
        else {
            return Ok(Vec::new());
        };
        if count > self.append.rows {
            return Ok(Vec::new());
        }
        if !self.append.room.stashes(count) {
            return self.capture_plan(target_layer, hidden, count);
        }
        // the tail that projects the stash reads the housed rows: refused here, before the pass
        self.append.room.at()?;
        let d = self.shape.model_dim;
        let (stash, stash_rows) = self.append.room.stash();
        let mut plan = vec![copy(
            stash + (index * stash_rows * d * 4) as u64,
            hidden,
            count * d * 4,
        )];
        if let Some(trace) = &self.trace {
            plan.push(copy(
                trace.features.va() + (index * self.append.rows * d * 4) as u64,
                hidden,
                count * d * 4,
            ));
        }
        Ok(plan)
    }

    /// **Where an early projection of capture `index` keeps its tile and its product**
    /// (TF-P02-095 S28): inside that capture's own stash slot — the tile at its start, the product's
    /// rows after it — or `None` when a slot of this drafter cannot hold both for `count` rows.
    fn early_slot(&self, index: usize, count: usize) -> Option<(u64, u64)> {
        let d = self.shape.model_dim;
        let (stash, stash_rows) = self.append.room.stash();
        let slot = (stash_rows * d * 4) as u64;
        let tile = tile_bytes(count, d).next_multiple_of(256);
        let rows = covering_tokens(self.context.get(index).copied()?, count);
        let product = (rows * d * 4) as u64;
        (index < self.shape.target_layers.len() && tile + product <= slot).then(|| {
            let base = stash + index as u64 * slot;
            (base, base + tile)
        })
    }

    /// **Whether a pass of `count` rows can project its captures early** ([`Self::early_capture_plan`]):
    /// every capture's slot holds its tile and its product, and nothing is traced.
    #[must_use]
    pub fn projects_early(&self, count: usize) -> bool {
        self.trace.is_none()
            && count <= self.append.rows
            && !self.append.room.lent()
            && self.append.room.at().is_ok()
            && (0..self.shape.target_layers.len())
                .all(|index| self.early_slot(index, count).is_some())
    }

    /// **[`Self::stash_plan`] with its projection brought forward** (TF-P02-095 S28): at the capture
    /// the rows turn into their tile, as [`Self::stashed_capture_plan`] turns the stashed rows, and
    /// the layer's context product over that tile is answered apart — the caller launches it beside
    /// a later dispatch of the pass that leaves the card's memory idle, the delta rule. Its rows go
    /// to the accumulated projection for the first captured layer and to the capture's slot for
    /// the others, which [`Self::early_projection_sums`] adds in layer order after the head: the
    /// same products of the same tiles and the same additions in the same order, so the same
    /// context. Empty when `target_layer` is not one the drafter reads.
    pub fn early_capture_plan(
        &self,
        target_layer: usize,
        hidden: u64,
        count: usize,
    ) -> io::Result<Option<(Dispatch, Vec<Dispatch>)>> {
        let Some(index) = self
            .shape
            .target_layers
            .iter()
            .position(|layer| *layer as usize == target_layer)
        else {
            return Ok(None);
        };
        let (tile, rows) = self
            .early_slot(index, count)
            .ok_or_else(|| refused("an early projection's slot is too small"))?;
        let d = self.shape.model_dim;
        let output = if index == 0 {
            self.append.accumulated.va()
        } else {
            rows
        };
        // **In row runs a delta rule's length each** ([`EARLY_PROJECTION_RUNS`]): one product beside
        // one walk ran past it by half its length; each run answers its own rows of the same sums
        let plane = self.context[index];
        let mut products = Vec::with_capacity(EARLY_PROJECTION_RUNS);
        for (first, rows) in early_runs(plane.rows) {
            let run = plane_rows(&plane, first, rows)?;
            let mut product = with_stride(
                gemm(
                    &run,
                    output + (first * 4) as u64,
                    tile,
                    self.weights.va(),
                    count,
                )?,
                plane.rows,
            );
            product.barrier = false;
            products.push(product);
        }
        Ok(Some((half(tile, hidden, d, count), products)))
    }

    /// **The additions that end an early projection** ([`Self::early_capture_plan`]): every captured
    /// layer's product after the first added into the accumulated projection, in layer order.
    pub fn early_projection_sums(&self, count: usize) -> io::Result<Vec<Dispatch>> {
        let d = self.shape.model_dim;
        let mut plan = Vec::new();
        for index in 1..self.shape.target_layers.len() {
            let (_, rows) = self
                .early_slot(index, count)
                .ok_or_else(|| refused("an early projection's slot is too small"))?;
            plan.push(add(self.append.accumulated.va(), rows, count * d));
        }
        Ok(plan)
    }

    /// **The context projection of every layer [`Self::stash_plan`] stashed**, in layer order.
    /// A pass wider than the stash was projected as it was captured and has nothing here.
    pub fn stashed_capture_plan(&self, count: usize) -> io::Result<Vec<Dispatch>> {
        if count > self.append.rows || !self.append.room.stashes(count) {
            return Ok(Vec::new());
        }
        let at = self.append.room.at()?;
        let (stash, stash_rows) = self.append.room.stash();
        let d = self.shape.model_dim;
        let base = self.weights.va();
        let mut plan = Vec::new();
        for index in 0..self.shape.target_layers.len() {
            let rows = stash + (index * stash_rows * d * 4) as u64;
            let first = index == 0;
            plan.push(half(at.tile, rows, d, count));
            plan.push(gemm(
                &self.context[index],
                if first {
                    self.append.accumulated.va()
                } else {
                    at.part
                },
                at.tile,
                base,
                count,
            )?);
            if !first {
                plan.push(add(self.append.accumulated.va(), at.part, count * d));
            }
        }
        Ok(plan)
    }

    /// Whether a pass of `count` rows can be captured.
    #[must_use]
    pub const fn captures(&self, count: usize) -> bool {
        count <= self.append.rows
    }

    /// **The runs of a pass whose seats hold a ring for them**, the pool's clock counting the pass.
    ///
    /// **A seat's first append takes its ring** (owner decision of 2026-11-07): a seat whose context is
    /// unknown takes none, and a seat that finds the pool dry is left without a context (it proposes
    /// nothing and its target pass is not refused for it), unless an idle seat's ring is handed over.
    fn ring_runs(&mut self, runs: &[AppendRun]) -> Vec<AppendRun> {
        let busy: Vec<usize> = runs.iter().map(|run| run.seat).collect();
        let mut ringed = Vec::with_capacity(runs.len());
        for run in runs {
            if self.has_ring(run.seat) {
                ringed.push(*run);
            } else if self.held(run.seat).is_some() {
                if self.acquire_ring(run.seat).is_some() {
                    ringed.push(*run);
                } else if let Some(idle) = self.reclaim_ring(run.seat, &busy) {
                    // an idle seat's ring, its context forgotten (`RingPool::reclaim`)
                    self.forget_seat(idle);
                    ringed.push(*run);
                } else {
                    self.pool.count_dry();
                    self.forget_seat(run.seat);
                }
            }
        }
        self.pool.appended(ringed.iter().map(|run| run.seat));
        ringed
    }

    /// **Each seat's window placed once for all of its runs** (review L4): a second run of the same
    /// seat that slid the window would leave the first run's offset stale, so the span of every run
    /// of a seat is placed first and each run's offset read after. A slide's copies go onto `plan`.
    fn place_runs(&mut self, runs: &[AppendRun], plan: &mut Vec<Dispatch>) -> io::Result<()> {
        for (seat, first, end) in run_spans(runs) {
            self.place(seat, first, end, plan)?;
        }
        Ok(())
    }

    /// **Whether `run` may be passed over for a prompt ending at `prompt_end`** (ABI 48): its seat's
    /// context stands at the run's start and the run ends at least the window's positions before the
    /// prompt's end ([`passes_over`]), so nothing it would append is in the window there.
    #[must_use]
    pub fn passes_over(&self, run: &AppendRun, prompt_end: usize) -> bool {
        self.held(run.seat) == Some(run.first)
            && passes_over(run.first, run.length, prompt_end, self.capacity)
    }

    /// **A prompt pass whose runs are passed over** (ABI 48): every word an append moves moves as
    /// [`Self::append_plan`] moves it — each seat's ring taken or given back, the pool's clock, each
    /// window placed (its base where the append would have slid it) — and nothing is captured,
    /// projected, copied or appended. Each seat's real positions start at the run's end. The caller
    /// settles the runs ([`Self::settle_appended`]) as it settles an append.
    pub fn pass_over(&mut self, runs: &[AppendRun]) -> io::Result<()> {
        let ringed = self.ring_runs(runs);
        // the slide's copies move keys the window will not hold at the prompt's end
        let mut copies = Vec::new();
        self.place_runs(&ringed, &mut copies)?;
        for run in &ringed {
            if let Some(real) = self.real.get_mut(run.seat) {
                *real = (*real).max(run.first + run.length);
            }
        }
        Ok(())
    }

    /// **The context append after the last captured layer**: the accumulated projection
    /// normalized, projected into every drafter layer's key and value, the key normalized and
    /// turned at each run's positions, and both appended to each run's seat.
    pub fn append_plan(&mut self, count: usize, runs: &[AppendRun]) -> io::Result<Vec<Dispatch>> {
        let at = self.append.room.at()?;
        let ringed = self.ring_runs(runs);
        let runs = &ringed[..];
        let d = self.shape.model_dim;
        let base = self.weights.va();
        let mut plan = Vec::new();
        self.place_runs(runs, &mut plan)?;
        let mut rows = Vec::with_capacity(runs.len());
        for run in runs {
            let base = *self
                .base
                .get(run.seat)
                .ok_or_else(|| refused("a seat outside the drafter's"))?;
            let physical = run
                .first
                .checked_sub(base)
                .ok_or_else(|| refused("a write before the seat's window"))?;
            rows.push((physical, self.block_row(run.seat, physical + run.length)?));
        }
        plan.extend([
            rms(
                at.part,
                self.append.accumulated.va(),
                self.context_norm,
                d,
                self.shape.epsilon,
                count,
            ),
            half(at.tile, at.part, d, count),
        ]);
        if let Some(trace) = self.trace.as_mut() {
            trace.append_rows = count;
            plan.push(copy(trace.context.va(), at.part, count * d * 4));
        }
        for layer in 0..self.shape.layers {
            let key_plane = self.context_key[layer];
            let value_plane = self.context_value[layer];
            plan.push(gemm(&key_plane, at.key, at.tile, base, count)?);
            let mut value = gemm(&value_plane, at.value, at.tile, base, count)?;
            value.barrier = false;
            plan.push(value);
            // **Every run's keys turn, then every run's rows append**: the runs are other seats'
            // rows, so only the first of each kind waits for what came before it; one barrier a
            // run cost a sixty-four-row pass of eight seats eighty waits (TF-P02-021).
            for (index, run) in runs.iter().enumerate() {
                let key = at.key + (run.row * CACHE_ROW * 4) as u64;
                let mut turn = head_norm_rotary(
                    key,
                    self.layers[layer].key_norm,
                    self.shape.kv_heads,
                    run.first,
                    run.length,
                    &self.shape,
                );
                turn.barrier = index == 0;
                plan.push(turn);
            }
            for (index, (run, (physical, row))) in runs.iter().zip(&rows).enumerate() {
                let key = at.key + (run.row * CACHE_ROW * 4) as u64;
                let value = at.value + (run.row * CACHE_ROW * 4) as u64;
                plan.push(Dispatch {
                    program: Program::KvAppendBatched,
                    barrier: index == 0,
                    workgroups: (run.length * CACHE_ROW / 256) as u32,
                    arguments: kv_append_arguments(
                        self.rings.key_va(layer),
                        self.rings.value_va(layer),
                        key,
                        value,
                        *physical,
                        0,
                        *row,
                    ),
                });
            }
            if let Some(trace) = &self.trace {
                let offset = (layer * self.append.rows * CACHE_ROW * 4) as u64;
                let bytes = count * CACHE_ROW * 4;
                plan.push(copy(trace.keys.va() + offset, at.key, bytes));
                plan.push(copy(trace.values.va() + offset, at.value, bytes));
            }
        }
        Ok(plan)
    }

    fn block_row(&mut self, seat: usize, reach: usize) -> io::Result<RowVa> {
        let region = self.region(seat)?;
        let mapped = self
            .block_map
            .map_and_row(region, reach)
            .map_err(io::Error::other)?;
        if mapped.region() != region {
            return Err(io::Error::other("a drafter row mapped for another seat"));
        }
        if let Some(row) = mapped.to_send() {
            self.block_table.write(mapped.at(), row)?;
        }
        Ok(RowVa::mapped(self.block_table.va(), &mapped))
    }

    /// **One draft pass over every request**: `embed` gathers the target's embedding of the
    /// request tokens (written here into [`Self::draft_ids`]) into the drafter's hidden rows, and
    /// `head` is the target's vocabulary head over a tile. Answers the plan; the proposals are
    /// read with [`Self::read_proposals`] once it has run.
    pub fn draft_plan(
        &mut self,
        requests: &[DraftRequest],
        want: usize,
        embed: impl FnOnce(u64, u64, usize) -> io::Result<Dispatch>,
        head: impl FnOnce(u64, u64, usize, usize) -> io::Result<Vec<Dispatch>>,
    ) -> io::Result<Vec<Dispatch>> {
        self.draft_plan_cut(requests, want, embed, head, None)
            .map(|(plan, _)| plan)
    }

    /// **The selector's proposal rows this draft scans, and the tile the head runs over**:
    /// `requests × want` rows, covered by a power of two of at least sixteen.
    #[must_use]
    pub fn compact_rows(&self, requests: usize, want: usize) -> (usize, usize) {
        let want = want.clamp(1, self.shape.block_size - 1);
        let scanned = requests * want;
        (scanned, scanned.next_power_of_two().max(16))
    }

    /// **Whether a draft pass of `rows` rows can split its feed-forwards over the pair**
    /// (TF-P02-095 S12): sixteen, thirty-two or sixty-four rows (S20: each half of the gated
    /// activation is written at the whole tile's group stride, `silu_into_tile`), halves of whole
    /// 128-row tiles, and no more layers than the split signals.
    #[must_use]
    pub fn splits_mlp(&self, rows: usize) -> bool {
        let half = self.shape.hidden_dim / 2;
        matches!(rows, 16 | 32 | 64)
            && self.shape.layers <= SPLIT_MLP_LAYERS
            && self.shape.hidden_dim.is_multiple_of(256)
            && half.is_multiple_of(128)
            && (self.shape.model_dim / 2).is_multiple_of(128)
    }

    /// The rows of a draft pass of `requests` (a power of two of blocks, at least sixteen).
    #[must_use]
    pub fn draft_rows(&self, requests: usize) -> usize {
        (requests.next_power_of_two() * self.shape.block_size).max(16)
    }

    /// **The first card's halves of every layer's feed-forward** (TF-P02-095 S12): byte ranges of
    /// this drafter's image — the gate's and up's first half of rows and the down projection's —
    /// and the planes over them once packed one after another from offset zero.
    pub(crate) fn mlp_shard_layout(&self) -> io::Result<MlpShardPlan> {
        let half = self.shape.hidden_dim / 2;
        let down_rows = self.shape.model_dim / 2;
        let mut ranges = Vec::new();
        let mut planes = Vec::new();
        let mut at = 0u64;
        for layer in &self.layers {
            let mut packed = [layer.gate; 3];
            for (index, (plane, rows)) in [
                (layer.gate, half),
                (layer.up, half),
                (layer.down, down_rows),
            ]
            .into_iter()
            .enumerate()
            {
                let run = plane_rows(&plane, 0, rows)?;
                ranges.push((run.offset, run.bytes));
                packed[index] = Plane { offset: at, ..run };
                at += run.bytes.next_multiple_of(256) as u64;
            }
            planes.push(packed);
        }
        Ok(MlpShardPlan {
            ranges,
            layers: planes,
            bytes: at,
            half,
        })
    }

    /// This drafter's image on the card.
    pub(crate) fn weights_va(&self) -> u64 {
        self.weights.va()
    }

    /// Whether a draft split over a pair whose head is split can carry `requests` with `want`
    /// proposals each.
    #[must_use]
    pub fn split_rows(
        &self,
        requests: usize,
        want: usize,
        link_rows: usize,
    ) -> Option<(usize, usize, usize)> {
        self.splits_head(requests, want, link_rows).then(|| {
            let (scanned, compact) = self.compact_rows(requests, want);
            (scanned, compact, self.draft_rows(requests))
        })
    }

    /// Whether a draft of `requests` with this drafter can split its head over a pair whose head
    /// buffer holds `rows` rows: a selector's draft, untraced, whose tile fits.
    #[must_use]
    pub fn splits_head(&self, requests: usize, want: usize, rows: usize) -> bool {
        self.selector.is_some()
            && self.trace.is_none()
            && self.compact_rows(requests, want).1 <= rows
    }

    /// **[`Self::draft_plan`], its head optionally split over a tensor-parallel group**
    /// (TF-P02-095 S12, ADR-0049 S24-10, `schedule::tensor::DraftLink`). With `split`, the proposal
    /// rows' tile is copied to `split.tiles` on every helper, the plan is cut there (the first cut), `head` is
    /// this card's half of the head into `split.logits`, a buffer of whole rows, the plan is cut
    /// again before the scans (the second cut), which read the whole rows from `split.logits` once
    /// the other card's half has landed. Answers the plan and the two cuts (empty without a split).
    pub(crate) fn draft_plan_cut(
        &mut self,
        requests: &[DraftRequest],
        want: usize,
        embed: impl FnOnce(u64, u64, usize) -> io::Result<Dispatch>,
        // the head over a tile: its output, its activation, the tile's rows and the rows read
        head: impl FnOnce(u64, u64, usize, usize) -> io::Result<Vec<Dispatch>>,
        split: Option<DraftSplit>,
    ) -> io::Result<(Vec<Dispatch>, Vec<DraftCut>)> {
        if split.is_some() && !self.splits_head(requests.len(), want, usize::MAX) {
            return Err(refused("a split draft needs a selector and no trace"));
        }
        let mut cuts: Vec<DraftCut> = Vec::new();
        let block = self.shape.block_size;
        // **The pass is a power of two of blocks**: the tiled products cover a whole number of
        // tiles only at those widths (the target's batch widths are cut the same way), so a pass of
        // six seats runs eight blocks, the two past the requests mask tokens nobody reads.
        let rows = (requests.len().next_power_of_two() * block).max(16);
        let real_rows = requests.len() * block;
        if requests.is_empty() || rows > self.draft.rows || requests.len() > self.draft_seats {
            return Err(refused(format!(
                "a draft of {} seats; this drafter carries one to {}",
                requests.len(),
                self.draft_seats()
            )));
        }
        let mut ids = Vec::with_capacity(rows * 4);
        let mut slides = Vec::new();
        let mut seat_rows = Vec::with_capacity(requests.len());
        for request in requests {
            if self.held(request.seat) != Some(request.position) || !self.fits(request.position) {
                return Err(refused(format!(
                    "seat {} drafts at {} with a context of {:?}",
                    request.seat,
                    request.position,
                    self.held(request.seat)
                )));
            }
            let physical = self.place(
                request.seat,
                request.position,
                request.position + block,
                &mut slides,
            )?;
            seat_rows.push((physical, self.block_row(request.seat, physical + block)?));
            ids.extend_from_slice(&request.anchor.to_le_bytes());
            for _ in 1..block {
                ids.extend_from_slice(&self.shape.mask_token.to_le_bytes());
            }
        }
        while ids.len() < rows * 4 {
            ids.extend_from_slice(&self.shape.mask_token.to_le_bytes());
        }
        self.draft.ids.write(0, &ids)?;
        let d = self.shape.model_dim;
        let base = self.weights.va();
        let b = &self.draft;
        let mlp = split
            .and_then(|split| split.mlp)
            .filter(|_| self.splits_mlp(rows));
        let mut plan = slides;
        plan.push(embed(b.hidden.va(), b.ids.va(), rows)?);
        let trace_block = self.trace.as_ref().map(|trace| trace.block.va());
        let traced = |plan: &mut Vec<Dispatch>, stage: usize, source: u64| {
            if let Some(block_va) = trace_block {
                plan.push(copy(
                    block_va + (stage * self.draft.rows * d * 4) as u64,
                    source,
                    rows * d * 4,
                ));
            }
        };
        traced(&mut plan, 0, b.hidden.va());
        for (layer_index, layer) in self.layers.iter().enumerate() {
            // The mixer: norm, convolution, attention, convolution, residual.
            plan.push(rms(
                b.normed.va(),
                b.hidden.va(),
                layer.pre_mixer_norm,
                d,
                self.shape.epsilon,
                rows,
            ));
            plan.extend(conv_coefficients(b, &layer.mixer_conv, base, rows, d)?);
            plan.push(conv(
                b.conv.va(),
                b.normed.va(),
                layer.mixer_pre,
                b.coefficients.va(),
                &self.shape,
                rows,
                0,
            ));
            plan.push(half(b.tile.va(), b.conv.va(), d, rows));
            for (index, (plane, output)) in [
                (layer.query, b.query.va()),
                (layer.key, b.key.va()),
                (layer.value, b.value.va()),
            ]
            .into_iter()
            .enumerate()
            {
                let mut product = gemm(&plane, output, b.tile.va(), base, rows)?;
                product.barrier = index == 0;
                plan.push(product);
            }
            for (slot, request) in requests.iter().enumerate() {
                let first_row = slot * block;
                plan.push(head_norm_rotary(
                    b.query.va() + (first_row * self.shape.query_width() * 4) as u64,
                    layer.query_norm,
                    self.shape.heads,
                    request.position,
                    block,
                    &self.shape,
                ));
                let mut key = head_norm_rotary(
                    b.key.va() + (first_row * CACHE_ROW * 4) as u64,
                    layer.key_norm,
                    self.shape.kv_heads,
                    request.position,
                    block,
                    &self.shape,
                );
                key.barrier = false;
                plan.push(key);
            }
            for (slot, (_, (physical, row))) in requests.iter().zip(&seat_rows).enumerate() {
                let first_row = slot * block;
                plan.push(Dispatch {
                    program: Program::KvAppendBatched,
                    barrier: slot == 0,
                    workgroups: (block * CACHE_ROW / 256) as u32,
                    arguments: kv_append_arguments(
                        self.rings.key_va(layer_index),
                        self.rings.value_va(layer_index),
                        b.key.va() + (first_row * CACHE_ROW * 4) as u64,
                        b.value.va() + (first_row * CACHE_ROW * 4) as u64,
                        *physical,
                        0,
                        *row,
                    ),
                });
            }
            for (slot, (physical, row)) in seat_rows.iter().enumerate() {
                let first_row = slot * block;
                // a block is one tile of queries, and its scratch region is its seat slot's
                if block > 16
                    || self.shape.heads != DFLASH_SPLIT_HEADS
                    || (slot + 1) * DFLASH_SPLIT_REGION > b.split.size()
                {
                    return Err(refused(format!(
                        "a split draft attention of {block} rows over {} heads",
                        self.shape.heads
                    )));
                }
                let mut arguments = attention_flash_wide_arguments(
                    b.attended.va() + (first_row * self.shape.query_width() * 4) as u64,
                    b.query.va() + (first_row * self.shape.query_width() * 4) as u64,
                    self.rings.key_va(layer_index),
                    self.rings.value_va(layer_index),
                    *physical,
                    0,
                    block,
                    *row,
                );
                arguments.push((
                    DFLASH_SPLIT_ARGUMENT,
                    b.split.va() + (slot * DFLASH_SPLIT_REGION) as u64,
                ));
                plan.push(Dispatch {
                    program: Program::AttentionFlashDflash,
                    barrier: slot == 0,
                    workgroups: (block.div_ceil(16) * self.shape.heads * DFLASH_KEY_SPLITS) as u32,
                    arguments,
                });
            }
            plan.push(half(
                b.tile.va(),
                b.attended.va(),
                self.shape.query_width(),
                rows,
            ));
            plan.push(gemm(
                &layer.output,
                b.projected.va(),
                b.tile.va(),
                base,
                rows,
            )?);
            plan.push(conv(
                b.conv.va(),
                b.projected.va(),
                layer.mixer_post,
                b.coefficients.va(),
                &self.shape,
                rows,
                1,
            ));
            plan.push(add(b.hidden.va(), b.conv.va(), rows * d));
            traced(&mut plan, 1 + 2 * layer_index, b.hidden.va());
            // The MLP: norm, convolution, gated product, convolution, residual.
            plan.push(rms(
                b.normed.va(),
                b.hidden.va(),
                layer.pre_mlp_norm,
                d,
                self.shape.epsilon,
                rows,
            ));
            plan.extend(conv_coefficients(b, &layer.mlp_conv, base, rows, d)?);
            plan.push(conv(
                b.conv.va(),
                b.normed.va(),
                layer.mlp_pre,
                b.coefficients.va(),
                &self.shape,
                rows,
                0,
            ));
            plan.push(half(b.tile.va(), b.conv.va(), d, rows));
            let projected = match mlp {
                Some(mlp) => {
                    // **The feed-forward split over the pair** (TF-P02-095 S12): the input tile to
                    // the first card, this card's halves of the gate and up rows, its half of the
                    // gated activation into both cards' whole tiles, and its half of the down rows
                    // once the first card's half of the activation has landed; the rows the first
                    // card computes land in `mlp.projected` beside these.
                    let hidden_dim = self.shape.hidden_dim;
                    let half_rows = hidden_dim / 2;
                    let down_rows = d / 2;
                    plan.push(copy(mlp.input, b.tile.va(), tile_bytes(rows, d) as usize));
                    cuts.push(DraftCut {
                        at: plan.len(),
                        raise: Some(split_mlp_signal(layer_index, MLP_INPUT)),
                        wait: None,
                    });
                    let gate = plane_rows(&layer.gate, half_rows, half_rows)?;
                    let up_half = plane_rows(&layer.up, half_rows, half_rows)?;
                    let down = plane_rows(&layer.down, down_rows, down_rows)?;
                    plan.push(gemm(&gate, b.gate.va(), b.tile.va(), base, rows)?);
                    let mut up = gemm(&up_half, b.up.va(), b.tile.va(), base, rows)?;
                    up.barrier = false;
                    plan.push(up);
                    // the second half of every group of sixteen rows of the tile (`splits_mlp`)
                    let second = second_half_offset(half_rows);
                    plan.push(silu_into_tile(
                        mlp.silu + second,
                        b.gate.va(),
                        b.up.va(),
                        half_rows,
                        rows,
                        hidden_dim,
                    ));
                    let mut mirrored = silu_into_tile(
                        mlp.peer_silu + second,
                        b.gate.va(),
                        b.up.va(),
                        half_rows,
                        rows,
                        hidden_dim,
                    );
                    mirrored.barrier = false;
                    plan.push(mirrored);
                    cuts.push(DraftCut {
                        at: plan.len(),
                        raise: Some(split_mlp_signal(layer_index, MLP_SILU_SECOND)),
                        wait: Some(split_mlp_signal(layer_index, MLP_SILU_FIRST)),
                    });
                    plan.push(with_stride(
                        gemm(
                            &down,
                            mlp.projected + (down_rows * 4) as u64,
                            mlp.silu,
                            base,
                            rows,
                        )?,
                        d,
                    ));
                    cuts.push(DraftCut {
                        at: plan.len(),
                        raise: None,
                        wait: Some(split_mlp_signal(layer_index, MLP_DOWN_FIRST)),
                    });
                    mlp.projected
                }
                None => {
                    plan.push(gemm(&layer.gate, b.gate.va(), b.tile.va(), base, rows)?);
                    let mut up = gemm(&layer.up, b.up.va(), b.tile.va(), base, rows)?;
                    up.barrier = false;
                    plan.push(up);
                    plan.push(silu(
                        b.tile.va(),
                        b.gate.va(),
                        b.up.va(),
                        self.shape.hidden_dim,
                        rows,
                    ));
                    plan.push(gemm(
                        &layer.down,
                        b.projected.va(),
                        b.tile.va(),
                        base,
                        rows,
                    )?);
                    b.projected.va()
                }
            };
            plan.push(conv(
                b.conv.va(),
                projected,
                layer.mlp_post,
                b.coefficients.va(),
                &self.shape,
                rows,
                1,
            ));
            plan.push(add(b.hidden.va(), b.conv.va(), rows * d));
            traced(&mut plan, 2 + 2 * layer_index, b.hidden.va());
        }
        plan.push(rms(
            b.normed.va(),
            b.hidden.va(),
            self.output_norm,
            d,
            self.shape.epsilon,
            rows,
        ));
        traced(&mut plan, 1 + 2 * self.shape.layers, b.normed.va());
        if let Some(trace) = self.trace.as_mut() {
            trace.draft_rows = rows;
        }
        let vocabulary = self.shape.vocabulary as usize;
        // **The head over the proposals somebody reads** (TF-P02-021, eight clients): a request
        // reads the first `want` proposals of its block, so only those rows cross the vocabulary
        // head — beside seven other seats a request drafts three, and the head over all sixteen
        // rows of every block was most of the pass. The normalized rows are copied together into
        // the hidden rows (free once the norm has read them), converted, and the head runs over a
        // power of two of them; each scan writes its selection where a whole pass would.
        let want = want.clamp(1, block - 1);
        let compact = (requests.len() * want).next_power_of_two().max(16);
        if let Some(selector) = &self.selector {
            // **The selector reads the compacted proposal rows only**: their logits' top sixteen
            // and their hidden state projected to its rank, both into host-visible buffers.
            let row_bytes = d * 4;
            for slot in 0..requests.len() {
                let mut moved = copy(
                    b.hidden.va() + (slot * want * row_bytes) as u64,
                    b.normed.va() + ((slot * block + 1) * row_bytes) as u64,
                    want * row_bytes,
                );
                moved.barrier = slot == 0;
                plan.push(moved);
            }
            plan.push(half(b.tile.va(), b.hidden.va(), d, compact));
            let logits = match split {
                Some(split) => {
                    // **The tile to every helper** (ADR-0049 slice S24-10): the pair's one copy,
                    // and past a pair one a helper, run side by side behind the first's barrier
                    for (index, tile) in split.tiles.iter().take(split.helpers).enumerate() {
                        let mut moved = copy(*tile, b.tile.va(), compact * d * 2);
                        moved.barrier = index == 0;
                        plan.push(moved);
                    }
                    cuts.push(DraftCut {
                        at: plan.len(),
                        raise: Some(SPLIT_SIGNAL_TILE),
                        wait: None,
                    });
                    plan.extend(head(
                        split.logits,
                        b.tile.va(),
                        compact,
                        requests.len() * want,
                    )?);
                    split.logits
                }
                None => {
                    plan.extend(head(
                        b.logits.va(),
                        b.tile.va(),
                        compact,
                        requests.len() * want,
                    )?);
                    b.logits.va()
                }
            };
            let mut projected = selector.projection_plan(b.tile.va(), base, compact)?;
            projected.barrier = false;
            plan.push(projected);
            if split.is_some() {
                cuts.push(DraftCut {
                    at: plan.len(),
                    raise: None,
                    wait: Some(SPLIT_SIGNAL_HEAD),
                });
            }
            let scanned = requests.len() * want;
            // Each slice's sixteen, every slice of every row a workgroup; then each row's sixteen of
            // its slices' candidates — on the host, which reads the slices' candidates anyway
            // (TF-P02-095 S28, [`merge_slices`]).
            plan.push(selector.top_plan(logits, scanned, vocabulary));
            if let Some(trace) = &self.trace {
                plan.push(copy(
                    trace.logits.va(),
                    b.logits.va(),
                    scanned * vocabulary * 4,
                ));
            }
        } else if want < block - 1 && compact < rows {
            let row_bytes = d * 4;
            for slot in 0..requests.len() {
                let mut moved = copy(
                    b.hidden.va() + (slot * want * row_bytes) as u64,
                    b.normed.va() + ((slot * block + 1) * row_bytes) as u64,
                    want * row_bytes,
                );
                moved.barrier = slot == 0;
                plan.push(moved);
            }
            plan.push(half(b.tile.va(), b.hidden.va(), d, compact));
            plan.extend(head(
                b.logits.va(),
                b.tile.va(),
                compact,
                requests.len() * want,
            )?);
            for slot in 0..requests.len() {
                for proposal in 0..want {
                    let row = slot * block + 1 + proposal;
                    let compacted = slot * want + proposal;
                    plan.push(Dispatch {
                        program: Program::F32Argmax,
                        barrier: slot == 0 && proposal == 0,
                        workgroups: 1,
                        arguments: argmax_arguments(
                            b.selection.va() + (row * 4) as u64,
                            b.logits.va() + (compacted * vocabulary * 4) as u64,
                            vocabulary,
                        ),
                    });
                }
            }
        } else {
            plan.push(half(b.tile.va(), b.normed.va(), d, rows));
            plan.extend(head(b.logits.va(), b.tile.va(), rows, rows)?);
            for row in 0..real_rows {
                if row % block == 0 {
                    continue;
                }
                plan.push(Dispatch {
                    program: Program::F32Argmax,
                    barrier: row == 1,
                    workgroups: 1,
                    arguments: argmax_arguments(
                        b.selection.va() + (row * 4) as u64,
                        b.logits.va() + (row * vocabulary * 4) as u64,
                        vocabulary,
                    ),
                });
            }
        }
        // The completion the host waits on covers every scan.
        if let Some(last) = plan.last_mut() {
            last.barrier = true;
        }
        // **The cuts are the order the shared rule's test walks** (ADR-0049 S24-10, review L1): a
        // split plan whose handoffs came out in another order is refused by name, before it runs.
        if split.is_some()
            && cuts
                .iter()
                .map(|cut| (cut.raise, cut.wait))
                .ne(drafter_cut_signals(self.shape.layers, mlp.is_some()))
        {
            return Err(refused(
                "a split draft's cuts are not in the order its helpers' segments wait on",
            ));
        }
        Ok(fold_segments(plan, cuts, |segment| {
            self.fold_plan(segment);
            crate::kernels::schedule::widen_single_group_tiles(segment);
        }))
    }

    /// **The proposals of the last draft pass**: the first `want` of each request's
    /// `block_size - 1`, in order. A selector's path is walked here, from each request's anchor.
    /// **[`Self::read_proposals`] with each request walked under its draw** (ABI 46): the
    /// selector's walk draws among each row's sixteen candidates; a drafter without a selector
    /// proposes its rows' argmax, answered as point records.
    pub fn read_drawn(
        &self,
        requests: &[DraftRequest],
        want: usize,
        draws: &[Option<tenta_device::plugin::repr::SamplingParamsRepr>],
    ) -> io::Result<crate::kernels::drafter::DrawnProposals> {
        let block = self.shape.block_size;
        let want = want.clamp(1, block - 1);
        if let Some(selector) = &self.selector {
            return selector.walk_drawn(requests, want, self.shape.vocabulary, draws);
        }
        let tokens = self.read_proposals(requests, want)?;
        let records = tokens
            .iter()
            .enumerate()
            .map(|(slot, tokens)| {
                draws.get(slot).copied().flatten().map(|_| {
                    tokens
                        .iter()
                        .map(|token| tenta_device::plugin::repr::DraftProposalRepr::point(*token))
                        .collect()
                })
            })
            .collect();
        Ok((tokens, records))
    }

    pub fn read_proposals(
        &self,
        requests: &[DraftRequest],
        want: usize,
    ) -> io::Result<Vec<Vec<u32>>> {
        let block = self.shape.block_size;
        let want = want.clamp(1, block - 1);
        if let Some(selector) = &self.selector {
            return selector.walk(requests, want, self.shape.vocabulary);
        }
        let requests = requests.len();
        let mut words = vec![0_u8; requests * block * 4];
        self.draft.selection.read(0, &mut words)?;
        Ok((0..requests)
            .map(|slot| {
                (1..=want)
                    .map(|row| {
                        let at = (slot * block + row) * 4;
                        u32::from_le_bytes([words[at], words[at + 1], words[at + 2], words[at + 3]])
                    })
                    .collect()
            })
            .collect())
    }
}

/// **Each row's sixteen of its slices' candidates, as the card's second [`Program::F32Top16`] pass
/// answers them** (TF-P02-095 S28): rows of `per_row` candidates, a slice's sixteen after another's,
/// each a value and its index inside its slice of `slice` elements. The pass takes, sixteen times,
/// the first candidate in its order — the larger value, then the lower position — after the one it
/// took before, starting after positive infinity, so neither a not-a-number nor a positive
/// infinity is ever taken; a position is a slice's sixteen in order, so the lower position is the
/// lower vocabulary index among equal values. Answers each row's sixteen vocabulary indices and
/// values, or `None` for a row with fewer than sixteen it could take (whose missing answers the
/// card's pass would have named by a position past the row).
///
/// **A row's sixteen are kept in order as it is read, never sorted** (L11 of the long-context
/// round levers, 2026-11-08): the merge runs on the host between the draft's completion and the
/// next verify pass, and sorting a row of 512 candidates took about 10 us, 150 us a round of
/// fifteen proposal rows, while the drafter's card stood idle. The order is total (a value, then
/// its position, and no not-a-number is left), so the sixteen kept by insertion are exactly the
/// first sixteen of the sorted row, in the same order.
fn merge_slices(
    values: &[f32],
    local: &[u32],
    per_row: usize,
    slice: usize,
) -> Option<(Vec<u32>, Vec<f32>)> {
    if per_row == 0 || values.len() != local.len() || !values.len().is_multiple_of(per_row) {
        return None;
    }
    let rows = values.len() / per_row;
    let mut indices = Vec::with_capacity(rows * SELECTOR_TOP_K);
    let mut kept = Vec::with_capacity(rows * SELECTOR_TOP_K);
    for row in 0..rows {
        let row_values = &values[row * per_row..(row + 1) * per_row];
        let top = row_top(row_values)?;
        for position in top {
            let index = ((position / SELECTOR_TOP_K) * slice) as u64
                + u64::from(local[row * per_row + position]);
            indices.push(u32::try_from(index).unwrap_or(u32::MAX));
            kept.push(row_values[position]);
        }
    }
    Some((indices, kept))
}

/// **The positions of a row's first [`SELECTOR_TOP_K`] candidates** in [`merge_slices`]' order —
/// the larger value first, then the lower position — skipping every not-a-number and positive
/// infinity; `None` for a row with fewer. A candidate goes in after every kept one it does not
/// beat, so among equal values (both zeros included) the lower position stays first, and one
/// that does not beat the sixteenth is not kept at all.
pub(crate) fn row_top(row: &[f32]) -> Option<[usize; SELECTOR_TOP_K]> {
    let mut top = [0_usize; SELECTOR_TOP_K];
    let mut held = 0;
    for (at, &value) in row.iter().enumerate() {
        if value.is_nan() || value == f32::INFINITY {
            continue;
        }
        if held == SELECTOR_TOP_K && value <= row[top[SELECTOR_TOP_K - 1]] {
            continue;
        }
        let mut slot = held.min(SELECTOR_TOP_K - 1);
        while slot > 0 && row[top[slot - 1]] < value {
            top[slot] = top[slot - 1];
            slot -= 1;
        }
        top[slot] = at;
        held = (held + 1).min(SELECTOR_TOP_K);
    }
    (held == SELECTOR_TOP_K).then_some(top)
}

impl Selector {
    /// The image's host tables, as the load wrote them (a rank's image cut copies them whole).
    pub(crate) fn host_tables(&self) -> &[u8] {
        &self.tables
    }

    /// **The selector of `shape`** (`None` for a drafter without one), its codebooks read in place in the image's host
    /// `tables` laid out by `layout`, and host-visible buffers for `rows` proposal rows.
    ///
    /// # Errors
    /// A selector of another width than the program's sixteen, a codebook that is not `BF16 [vocabulary, rank]` inside
    /// the tables, or an allocation refused.
    pub(crate) fn load(
        native: &NativeContext,
        layout: &DFlashLayout,
        shape: &DFlashShape,
        tables: Vec<u8>,
        rows: usize,
    ) -> io::Result<Option<Self>> {
        let Some(selector) = shape.selector else {
            return Ok(None);
        };
        if selector.top_k != SELECTOR_TOP_K {
            return Err(refused(format!(
                "a selector of top {}; the program answers {SELECTOR_TOP_K}",
                selector.top_k
            )));
        }
        let codebook = |kind: DFlashTable| -> io::Result<std::ops::Range<usize>> {
            let placed = layout
                .placed_table(kind)
                .map_err(|error| refused(error.to_string()))?;
            let start = placed.offset - layout.device_bytes();
            let range = start..start + placed.bytes();
            let words = shape.vocabulary as usize * selector.rank;
            if tables.get(range.clone()).is_none() || placed.bytes() != 2 * words {
                return Err(refused(
                    "a codebook is not BF16 [vocabulary, rank] inside the host tables",
                ));
            }
            Ok(range)
        };
        let predecessor = codebook(DFlashTable::PredecessorCodebook)?;
        let successor = codebook(DFlashTable::SuccessorCodebook)?;
        let slices = selector_slices(shape.vocabulary as usize);
        Ok(Some(Self {
            slices,
            partial_indices: host(native, (rows * slices * SELECTOR_TOP_K * 4) as u64)?,
            partial_values: host(native, (rows * slices * SELECTOR_TOP_K * 4) as u64)?,
            projection: q8_plane(layout, DFlashMatrix::SelectorProjection, 0)?,
            rank: selector.rank,
            tables,
            predecessor,
            successor,
            hidden: host(native, (rows * selector.rank * 4) as u64)?,
            indices: host(native, (rows * SELECTOR_TOP_K * 4) as u64)?,
            values: host(native, (rows * SELECTOR_TOP_K * 4) as u64)?,
        }))
    }

    /// **The projection of the proposal rows' half tile `tile`** (`compact` rows, a power of two of whole tiles) into
    /// the selector's hidden rows, the image at `base`.
    ///
    /// # Errors
    /// A product the plane refuses.
    pub(crate) fn projection_plan(
        &self,
        tile: u64,
        base: u64,
        compact: usize,
    ) -> io::Result<Dispatch> {
        gemm(&self.projection, self.hidden.va(), tile, base, compact)
    }

    /// **The top sixteen of each of `scanned` rows of `logits`** (`vocabulary` columns a row), into the selector's
    /// candidates: one scan a row, or each slice's sixteen where the row is cut into slices ([`merge_slices`] then
    /// keeps a row's sixteen on the host).
    pub(crate) fn top_plan(&self, logits: u64, scanned: usize, vocabulary: usize) -> Dispatch {
        let top = |indices: u64, values: u64, rows: usize, count: usize| Dispatch {
            program: Program::F32Top16,
            barrier: true,
            workgroups: rows as u32,
            arguments: vec![
                (0, indices),
                (8, values),
                (16, logits),
                (24, (count as u64) | ((count as u64) << 32)),
            ],
        };
        if self.slices == 1 {
            top(self.indices.va(), self.values.va(), scanned, vocabulary)
        } else {
            top(
                self.partial_indices.va(),
                self.partial_values.va(),
                scanned * self.slices,
                vocabulary / self.slices,
            )
        }
    }

    /// **Each of the first `rows` proposal rows' sixteen candidates**, as vocabulary indices, and
    /// their logits: a sliced row's positions among its slices' candidates turned back into the
    /// indices they name.
    fn candidates(&self, rows: usize, vocabulary: u32) -> io::Result<(Vec<u32>, Vec<f32>)> {
        let words = |buffer: &MemoryBuffer, count: usize| -> io::Result<Vec<u32>> {
            let mut bytes = vec![0_u8; count * 4];
            buffer.read(0, &mut bytes)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect())
        };
        if self.slices > 1 {
            let per_row = self.slices * SELECTOR_TOP_K;
            let partial = words(&self.partial_indices, rows * per_row)?;
            let partial_values = self.partial_values.read_f32(0, rows * per_row)?;
            let slice = vocabulary as usize / self.slices;
            let (indices, values) = merge_slices(&partial_values, &partial, per_row, slice)
                .ok_or_else(|| refused("a selector row with fewer than sixteen candidates"))?;
            if indices.iter().any(|index| *index >= vocabulary) {
                return Err(refused("a selector candidate outside the vocabulary"));
            }
            return Ok((indices, values));
        }
        let mut indices = words(&self.indices, rows * SELECTOR_TOP_K)?;
        let values = self.values.read_f32(0, rows * SELECTOR_TOP_K)?;
        if self.slices > 1 {
            let per_row = self.slices * SELECTOR_TOP_K;
            let partial = words(&self.partial_indices, rows * per_row)?;
            let slice = vocabulary as usize / self.slices;
            for (at, index) in indices.iter_mut().enumerate() {
                let position = *index as usize;
                let row = at / SELECTOR_TOP_K;
                let local = partial
                    .get(row * per_row + position)
                    .ok_or_else(|| refused("a selector candidate outside its slices"))?;
                *index = ((position / SELECTOR_TOP_K) * slice) as u32 + local;
            }
        }
        if indices.iter().any(|index| *index >= vocabulary) {
            return Err(refused("a selector candidate outside the vocabulary"));
        }
        Ok((indices, values))
    }

    /// **[`Self::walk`] with each request under its draw** (ABI 46): a request with a draw takes,
    /// at each row, the candidate `DraftProposalRepr::drawn` draws from the row's sixteen scores
    /// under the draw moved to the row, and answers the row's record; one without walks greedily.
    fn walk_drawn(
        &self,
        requests: &[DraftRequest],
        want: usize,
        vocabulary: u32,
        draws: &[Option<tenta_device::plugin::repr::SamplingParamsRepr>],
    ) -> io::Result<crate::kernels::drafter::DrawnProposals> {
        use tenta_device::plugin::repr::DraftProposalRepr;
        let rows = requests.len() * want;
        let (indices, values) = self.candidates(rows, vocabulary)?;
        let hidden = self.hidden.read_f32(0, rows * self.rank)?;
        let anchors: Vec<u32> = requests.iter().map(|request| request.anchor).collect();
        let mut records: Vec<Option<Vec<DraftProposalRepr>>> =
            draws.iter().map(|draw| draw.map(|_| Vec::new())).collect();
        records.resize(requests.len(), None);
        let paths = walk_paths_choosing(
            &anchors,
            want,
            self.rank,
            (&indices, &values),
            &hidden,
            (
                &self.tables[self.predecessor.clone()],
                &self.tables[self.successor.clone()],
            ),
            &mut |slot, proposal, candidates, scores| {
                if let Some(draw) = draws.get(slot).copied().flatten() {
                    let record = DraftProposalRepr::drawn(
                        candidates,
                        scores,
                        &draw.at_row(proposal as u64),
                    )?;
                    if let Some(Some(list)) = records.get_mut(slot) {
                        list.push(record);
                    }
                    return Some(record.token);
                }
                let mut best: Option<(f32, u32)> = None;
                for (score, candidate) in scores.iter().zip(candidates) {
                    if best.is_none_or(|(top, _)| *score > top) {
                        best = Some((*score, *candidate));
                    }
                }
                best.map(|(_, chosen)| chosen)
            },
        );
        Ok((paths, records))
    }

    /// **The greedy path from each request's anchor** (the reference's `CandidateSelector.select`
    /// at temperature zero): at each proposal row, the candidate whose logit plus
    /// `Σ_r pred[previous][r] · h[r] · succ[candidate][r]` is largest, the first in the program's
    /// order among equals, becomes the next token and the next row's predecessor.
    pub(crate) fn walk(
        &self,
        requests: &[DraftRequest],
        want: usize,
        vocabulary: u32,
    ) -> io::Result<Vec<Vec<u32>>> {
        let rows = requests.len() * want;
        let (indices, values) = self.candidates(rows, vocabulary)?;
        let hidden = self.hidden.read_f32(0, rows * self.rank)?;
        let anchors: Vec<u32> = requests.iter().map(|request| request.anchor).collect();
        Ok(walk_paths(
            &anchors,
            want,
            self.rank,
            (&indices, &values),
            &hidden,
            (
                &self.tables[self.predecessor.clone()],
                &self.tables[self.successor.clone()],
            ),
        ))
    }
}

/// **The selector's greedy walk**, the arithmetic of [`Selector::walk`] over host values: for each
/// anchor, `want` rows of [`SELECTOR_TOP_K`] candidates (`indices`, `values`), each row's hidden
/// state (`rank` values) and the two `BF16` codebooks `[vocabulary, rank]`, as their little-endian
/// bytes. A candidate's score is
/// its logit plus `Σ_r pred[previous][r] · h[r] · succ[candidate][r]`, summed in `f32` in rank
/// order; the first candidate of the largest score wins.
///
/// **Every candidate's codebook row is fetched before the walk starts, and a row's sixteen sums run
/// side by side** (L11 of the long-context round levers, 2026-11-08): the walk runs on the host
/// between the draft's completion and the next verify pass, and the 254 MB codebooks are far out
/// of the host's caches, so one candidate row after another was a memory latency each. The
/// candidates are known before the walk (only the predecessor follows the path), so their rows
/// are read first, all at once; each candidate's sum still adds its rank terms one after another
/// in rank order from `0.0`, so every score is the bits it was.
fn walk_paths(
    anchors: &[u32],
    want: usize,
    rank: usize,
    (indices, values): (&[u32], &[f32]),
    hidden: &[f32],
    (predecessor, successor): (&[u8], &[u8]),
) -> Vec<Vec<u32>> {
    walk_paths_choosing(
        anchors,
        want,
        rank,
        (indices, values),
        hidden,
        (predecessor, successor),
        &mut |_, _, candidates, scores| greedy_choice(candidates, scores),
    )
}

/// **The greedy walk's choice among a row's candidates**: the first candidate of the largest score. **A NaN score never
/// wins** (the review of cbf15f7a4; the rule that a NaN goes to the no-token pick): it is passed over, and a row of no
/// number chooses nothing.
fn greedy_choice(candidates: &[u32], scores: &[f32]) -> Option<u32> {
    let mut best: Option<(f32, u32)> = None;
    for (score, candidate) in scores.iter().zip(candidates) {
        if score.is_nan() {
            continue;
        }
        if best.is_none_or(|(top, _)| *score > top) {
            best = Some((*score, *candidate));
        }
    }
    best.map(|(_, chosen)| chosen)
}

/// **[`walk_paths`] with each row's proposal chosen by `choose`** (the request's slot, the
/// proposal's row, the row's sixteen candidates and their scores): the greedy walk takes the first
/// candidate of the largest score, a drawn walk (ABI 46) draws among them; the choice is the next
/// row's predecessor.
#[allow(clippy::type_complexity)]
fn walk_paths_choosing(
    anchors: &[u32],
    want: usize,
    rank: usize,
    (indices, values): (&[u32], &[f32]),
    hidden: &[f32],
    (predecessor, successor): (&[u8], &[u8]),
    choose: &mut dyn FnMut(usize, usize, &[u32], &[f32; SELECTOR_TOP_K]) -> Option<u32>,
) -> Vec<Vec<u32>> {
    let row_bytes = 2 * rank;
    let table_row = |token: u32| -> std::ops::Range<usize> {
        let at = token as usize * row_bytes;
        at..at + row_bytes
    };
    let widen = |bytes: &[u8; 2]| f32::from_bits(u32::from(u16::from_le_bytes(*bytes)) << 16);
    let rows = anchors.len() * want;
    // one read a cache line of every candidate's successor row, none waiting for another
    let mut fetched = 0_u8;
    for candidate in indices.iter().take(rows * SELECTOR_TOP_K) {
        let codes = &successor[table_row(*candidate)];
        for line in (0..codes.len()).step_by(64) {
            fetched = fetched.wrapping_add(codes[line]);
        }
    }
    std::hint::black_box(fetched);
    let mut weighted = vec![0.0_f32; rank];
    // the row's candidates' successor codes, rank-major: `codes[r * 16 + k]`
    let mut codes = vec![0.0_f32; rank * SELECTOR_TOP_K];
    let mut paths = Vec::with_capacity(anchors.len());
    for (slot, anchor) in anchors.iter().enumerate() {
        let mut previous = *anchor;
        let mut path = Vec::with_capacity(want);
        for proposal in 0..want {
            let row = slot * want + proposal;
            let h = &hidden[row * rank..(row + 1) * rank];
            let codes_of_previous = &predecessor[table_row(previous)];
            for (weight, (h, code)) in weighted
                .iter_mut()
                .zip(h.iter().zip(codes_of_previous.as_chunks::<2>().0))
            {
                *weight = widen(code) * h;
            }
            let candidates = &indices[row * SELECTOR_TOP_K..(row + 1) * SELECTOR_TOP_K];
            for (k, candidate) in candidates.iter().enumerate() {
                let codes_of_candidate = &successor[table_row(*candidate)];
                for (r, code) in codes_of_candidate.as_chunks::<2>().0.iter().enumerate() {
                    codes[r * SELECTOR_TOP_K + k] = widen(code);
                }
            }
            let scores = candidate_scores(
                &weighted,
                &codes,
                &values[row * SELECTOR_TOP_K..(row + 1) * SELECTOR_TOP_K],
            );
            if let Some(chosen) = choose(slot, proposal, candidates, &scores) {
                path.push(chosen);
                previous = chosen;
            }
        }
        paths.push(path);
    }
    paths
}

/// **A proposal row's sixteen scores**: candidate `k`'s logit `values[k]` plus
/// `Σ_r weighted[r] · codes[r * 16 + k]`, each sum started from `0.0` and added in rank order —
/// the sixteen sums side by side, each one's terms in the order the walk has always added them.
fn candidate_scores(weighted: &[f32], codes: &[f32], values: &[f32]) -> [f32; SELECTOR_TOP_K] {
    let mut pairwise = [0.0_f32; SELECTOR_TOP_K];
    for (weight, codes) in weighted.iter().zip(codes.as_chunks::<SELECTOR_TOP_K>().0) {
        for (sum, code) in pairwise.iter_mut().zip(codes) {
            *sum += weight * code;
        }
    }
    let mut scores = [0.0_f32; SELECTOR_TOP_K];
    for ((score, value), sum) in scores.iter_mut().zip(values).zip(pairwise) {
        *score = value + sum;
    }
    scores
}

pub(crate) fn gemm(
    plane: &Plane,
    output: u64,
    activation: u64,
    base: u64,
    tokens: usize,
) -> io::Result<Dispatch> {
    matrix_product(Product {
        plane: *plane,
        weights: base + plane.offset,
        scales: base + plane.scales,
        output,
        activation,
        tokens: covering_tokens(*plane, tokens),
        residual: 0,
        accumulate: false,
        narrow_long: false,
    })
}

pub(crate) fn half(output: u64, input: u64, width: usize, count: usize) -> Dispatch {
    Dispatch {
        barrier: true,
        program: if count == 1 {
            Program::HalfFlat
        } else {
            Program::PrefillHalf
        },
        workgroups: if count == 1 {
            width.div_ceil(2_048) as u32
        } else {
            sliced_workgroups(width, count.next_multiple_of(16))
        },
        arguments: half_arguments(output, input, width),
    }
}

/// A flat copy of `bytes` (a whole number of sixteen-byte quads) from `source` to `destination`;
/// the two may overlap only with the destination first, which is how a window slides.
pub(crate) fn copy(destination: u64, source: u64, bytes: usize) -> Dispatch {
    let quads = bytes / 16;
    Dispatch {
        program: Program::CopyFlat,
        barrier: true,
        workgroups: quads.div_ceil(512).max(1) as u32,
        arguments: vec![(0, destination), (8, source), (16, quads as u64)],
    }
}

/// A zeroed device allocation, with the runner's floor of one page.
#[track_caller]
fn device(context: &NativeContext, bytes: u64) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(
        context,
        crate::kernels::qwen::allocation_bytes(bytes),
        MemoryKind::DeviceData,
    )?;
    buffer.zero()?;
    Ok(buffer)
}

/// A zeroed host-visible allocation, for what the host writes or reads back.
fn host(context: &NativeContext, bytes: u64) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(
        context,
        crate::kernels::qwen::allocation_bytes(bytes),
        MemoryKind::HostData,
    )?;
    buffer.zero()?;
    Ok(buffer)
}

pub(crate) fn add(output: u64, addend: u64, elements: usize) -> Dispatch {
    Dispatch {
        program: Program::Elementwise,
        barrier: true,
        workgroups: elements.div_ceil(256) as u32,
        arguments: elementwise_flat(output, output, addend, 0, elements, ElementwiseOp::Add),
    }
}

pub(crate) fn rms(
    output: u64,
    input: u64,
    weight: u64,
    width: usize,
    epsilon: f32,
    rows: usize,
) -> Dispatch {
    Dispatch {
        program: Program::RmsRow,
        barrier: true,
        workgroups: rows as u32,
        arguments: norm_arguments(
            output,
            input,
            weight,
            width,
            epsilon,
            1.0 / width as f32,
            0,
            0,
            0,
            0,
            0,
            0,
        ),
    }
}

/// **Runs `fold` over each segment of a cut plan on its own** (TF-P02-095 S22) and moves every
/// cut to where its segment now ends: a fold never reaches across a cut, where the other card's
/// signal stands between two dispatches. The last segment keeps the completion the host waits on.
pub(crate) fn fold_segments(
    plan: Vec<Dispatch>,
    cuts: Vec<DraftCut>,
    mut fold: impl FnMut(&mut Vec<Dispatch>),
) -> (Vec<Dispatch>, Vec<DraftCut>) {
    let mut folded = Vec::with_capacity(plan.len());
    let mut moved = Vec::with_capacity(cuts.len());
    let mut rest = plan.into_iter();
    let mut start = 0;
    for cut in cuts {
        let mut segment: Vec<Dispatch> = rest.by_ref().take(cut.at - start).collect();
        start = cut.at;
        fold(&mut segment);
        folded.extend(segment);
        moved.push(DraftCut {
            at: folded.len(),
            ..cut
        });
    }
    let mut segment: Vec<Dispatch> = rest.collect();
    fold(&mut segment);
    folded.extend(segment);
    (folded, moved)
}

/// **The widest append whose last addition folds into its normalization** (TF-P02-095 S22): a
/// verify pass of the pair's widest tile. Wider ones are prompts, which keep the addition.
const FOLDED_APPEND_ROWS: usize = 64;

/// The value [`fold_drafter_norms`]'s second partial holds in every element: `x + (-0.0)` is `x`
/// for every `x`, a zero of either sign and a NaN included, so a fold that adds it adds nothing.
pub(crate) const NEGATIVE_ZERO_BITS: u32 = 0x8000_0000;

/// **Folds the drafter's small passes into the normalization between them** (TF-P02-095 S22). A
/// draft pass and the context append after a verify pass are made of an addition into the stream,
/// its normalization and the half-precision tile of what the normalization wrote; `RmsRow` already
/// does all three for a tensor-parallel exchange, so two of every three dispatches and their waits
/// go:
///
/// - **the residual addition** — a flat `Elementwise` `h = h + c` over exactly the rows the
///   `RmsRow` right after it normalizes in place of `h` ([`folds_addition`]) — becomes the
///   normalization's exchange fold with `c` and `negative_zero` (at least the rows' bytes of
///   `-0.0`) as its two partials: the fold adds `h + (c + -0.0)`, which is `h + c` for every value,
///   writes the stream back and normalizes it, as the two passes did;
/// - **the conversion** — a `PrefillHalf` of exactly the rows the `RmsRow` right before it wrote
///   ([`folds_conversion`]) — becomes the normalization's own tile store, `v_cvt_f16_f32` of the
///   same single-precision values into the same lane-major tile.
///
/// Every value is the one the separate passes leave; only dispatches and waits go.
pub(crate) fn fold_drafter_norms(
    plan: &mut Vec<Dispatch>,
    negative_zero: u64,
    negative_zero_bytes: usize,
) {
    let mut index = 0;
    while index + 1 < plan.len() {
        if folds_addition(&plan[index], &plan[index + 1], negative_zero_bytes) {
            let rows = plan[index + 1].workgroups;
            let addend = argument(&plan[index], 16);
            let mut fused = plan[index + 1].clone();
            fused
                .arguments
                .extend([(80, addend), (88, negative_zero), (96, u64::from(rows))]);
            plan.splice(index..index + 2, [fused]);
        }
        index += 1;
    }
    let mut index = 0;
    while index + 1 < plan.len() {
        if folds_conversion(&plan[index], &plan[index + 1]) {
            let tile = argument(&plan[index + 1], 0);
            let width = argument(&plan[index], 24);
            // **The tile's columns and its rows a token are one word.** Every argument is stored
            // as eight bytes, so a separate `(76, 1)` pushed after an exchange fold's partial at
            // 80 would zero that address's low half.
            plan[index]
                .arguments
                .extend([(56, tile), (72, width | (1 << 32))]);
            plan.remove(index + 1);
        }
        index += 1;
    }
}

/// The last value a dispatch's block holds at `offset`, zero when none is written.
fn argument(dispatch: &Dispatch, offset: usize) -> u64 {
    dispatch
        .arguments
        .iter()
        .rev()
        .find(|(at, _)| *at == offset)
        .map_or(0, |(_, value)| *value)
}

/// **Whether `add` folds into the `norm` right after it** ([`fold_drafter_norms`]): a flat
/// `h = h + c` that waits for everything before it, over exactly the rows of `h` an `RmsRow` that
/// also waits normalizes one plain row a workgroup — no source stride, no grouped rows and no
/// exchange folded yet — and whose bytes the rows of `-0.0` cover.
fn folds_addition(add: &Dispatch, norm: &Dispatch, negative_zero_bytes: usize) -> bool {
    let stream = argument(norm, 8);
    let rows = norm.workgroups as usize;
    let width = argument(norm, 24) as usize;
    add.program == Program::Elementwise
        && add.barrier
        && norm.barrier
        && argument(add, 28) == ElementwiseOp::Add as u64
        && [40, 44, 48, 52, 56]
            .iter()
            .all(|at| argument(add, *at) == 256)
        && argument(add, 72) == 0
        && argument(add, 0) == stream
        && argument(add, 8) == stream
        && argument(add, 16) != 0
        && argument(add, 24) as usize == rows * width
        && norm.program == Program::RmsRow
        && [40, 48, 80].iter().all(|at| argument(norm, *at) == 0)
        && rows * width * 4 <= negative_zero_bytes
}

/// **Whether the `half` right after `norm` folds into it** ([`fold_drafter_norms`]): a
/// `PrefillHalf` of exactly what an `RmsRow` without a half form of its own wrote — one plain row
/// a workgroup, no source stride, no grouped rows and no MXFP4 quantization — over the grid
/// `half_arguments` cuts for its rows, whole 256-column steps into the tile of its own width.
fn folds_conversion(norm: &Dispatch, half: &Dispatch) -> bool {
    let rows = norm.workgroups as usize;
    let width = argument(norm, 24) as usize;
    let shift = argument(half, 28);
    norm.program == Program::RmsRow
        && half.program == Program::PrefillHalf
        && [40, 48, 56, crate::kernels::qwen::NORM_MX_ARGUMENT]
            .iter()
            .all(|at| argument(norm, *at) == 0)
        && argument(half, 8) == argument(norm, 0)
        && argument(half, 0) != 0
        && argument(half, 16) as usize == width
        && width.is_multiple_of(256)
        && argument(half, 24) == crate::kernels::qwen::tile_group_bytes(width) as u64
        && shift < 31
        && (argument(half, 20) << shift) as usize == width / 128
        && rows.is_multiple_of(16)
        && half.workgroups as usize == (rows / 16) << shift
}

pub(crate) fn head_norm_rotary(
    rows_va: u64,
    weight: u64,
    heads: usize,
    first: usize,
    count: usize,
    shape: &DFlashShape,
) -> Dispatch {
    Dispatch {
        program: Program::HeadNormRotary,
        barrier: true,
        workgroups: (count * heads) as u32,
        arguments: head_norm_rotary_arguments(
            rows_va,
            rows_va,
            weight,
            heads,
            first,
            shape.epsilon,
            1.0 / shape.head_dim as f32,
            shape.rope_base,
            1.0 / shape.head_dim as f32,
        ),
    }
}

/// The convolution's per-token coefficients: the normalized rows in half precision, projected.
fn conv_coefficients(
    buffers: &DraftBuffers,
    plane: &Plane,
    base: u64,
    rows: usize,
    width: usize,
) -> io::Result<[Dispatch; 2]> {
    Ok([
        half(buffers.tile.va(), buffers.normed.va(), width, rows),
        gemm(
            plane,
            buffers.coefficients.va(),
            buffers.tile.va(),
            base,
            rows,
        )?,
    ])
}

/// One side of a drafter convolution: `side` 0 is the one before the mixer or MLP, 1 the one after.
pub(crate) fn conv(
    output: u64,
    input: u64,
    weights: u64,
    coefficients: u64,
    shape: &DFlashShape,
    rows: usize,
    side: usize,
) -> Dispatch {
    let groups = shape.model_dim / shape.conv_group;
    let stride = shape.conv_rows();
    Dispatch {
        program: Program::DflashConv,
        barrier: true,
        workgroups: rows as u32,
        arguments: vec![
            (0, output),
            (8, input),
            (16, weights),
            (24, coefficients + (side * 2 * groups * 4) as u64),
            (32, shape.model_dim as u64),
            (36, stride as u64),
            (40, groups as u64),
            (44, (shape.block_size - 1) as u64),
            (48, u64::from(shape.conv_group.trailing_zeros())),
            (52, (shape.model_dim / 256) as u64),
        ],
    }
}

#[cfg(test)]
mod dflash_plan_tests {
    use super::*;

    /// **A DFlash 2 drafter's host bytes are its two codebooks, counted once**, and a drafter
    /// without a selector holds none: `2 × vocabulary × rank × 2` bytes for the pinned shape
    /// (248320 tokens at rank 256, 254 279 680 bytes), the host part of its image's layout, which
    /// the load reserves once and the selector reads in place.
    #[test]
    fn the_drafters_host_bytes_are_its_codebooks_once() {
        let plain = DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5120,
            hidden_dim: 17408,
            block_size: 16,
            mask_token: 248_070,
            target_layers: vec![5, 19, 33, 47, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            vocabulary: 248_320,
            selector: None,
            windows: Vec::new(),
        };
        assert_eq!(DFlashDrafter::host_bytes(&plain).expect("a layout"), 0);
        let dflash2 = DFlashShape {
            block_size: 8,
            selector: Some(tenta_execution_artifact::DFlashSelector {
                rank: 256,
                top_k: SELECTOR_TOP_K,
            }),
            ..plain
        };
        let layout = DFlashLayout::of(&dflash2).expect("a layout");
        let host = DFlashDrafter::host_bytes(&dflash2).expect("a layout");
        assert_eq!(host, 2 * 248_320 * 256 * 2);
        assert_eq!(host, 254_279_680);
        assert_eq!(
            host as usize,
            layout.total_bytes() - layout.device_bytes(),
            "the host bytes are the image's host part, nothing more"
        );
    }

    /// **A DFlash 2 drafter is counted as the card takes it** (the 2x R9700, 27B MXFP4 pair at
    /// `--positions 66560`, 89 seats, 2026-11-13: the drafter took 4,060,086,272 bytes of its card,
    /// 44,016,576 past the 4,016,069,696 its buffers' raw sizes counted, and the pool cut for the
    /// counted figure left the card 58-70 MB past its `--vram` ceiling after the load): every
    /// allocation is counted in whole granules, and the count is then the card's to the byte.
    /// **Mutation caught:** a buffer counted at its raw size.
    #[test]
    fn a_dflash2_drafter_is_counted_as_the_card_takes_it() {
        let dflash2 = DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5120,
            hidden_dim: 17408,
            block_size: 8,
            mask_token: 248_070,
            target_layers: vec![5, 19, 33, 47, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            vocabulary: 248_320,
            selector: Some(tenta_execution_artifact::DFlashSelector {
                rank: 256,
                top_k: SELECTOR_TOP_K,
            }),
            windows: Vec::new(),
        };
        // the pair's FP8 prompt mode appends passes of 2,048 rows: its load holds every buffer but the
        // append's rows, which the pair's drafter card allocates at attach (owner decision of
        // 2026-11-13); window a49-dsz measured the load at exactly this (`drafter_held measured_bytes`),
        // and the whole is the 4,060,086,272 the card held before less the stash's 1,920 rows the
        // load no longer double-holds, plus its 128-row load stash
        // (since 2026-11-15 every ring is a record backed at the attach beside a target cut at its size:
        // sixteen records of 92 MiB, 12 MiB past the ten ring buffers of 73 granules counted before;
        // since 2026-11-21 the records' zero seed beside them, a granule the card takes at the load)
        let counted = DFlashDrafter::device_bytes(&dflash2, 89, 2_048).expect("a layout");
        assert_eq!(counted, 3_785_359_360 + 12 * 1_048_576 + 2_097_152);
        // **under the one byte budget no ring is in the load** (the memory plan's S4b): the sixteen
        // rings' ten buffers of 73 granules each leave it, a ring is one record of every layer's 9 MiB
        // halves and a tail block (92 MiB), and the fixed part is the same at 16 and 1,024 seats
        let (fixed, record) =
            crate::plugin::capability::dflash_drafter_one_budget_bytes(&dflash2, 89, 2_048, 40_960)
                .expect("a layout");
        assert_eq!(counted - fixed, 16 * record);
        assert_eq!(16 * record, 10 * 73 * 2_097_152 + 12 * 1_048_576);
        assert_eq!(record, 92 * 1_048_576);
        for seats in [16, 1_024] {
            assert_eq!(
                crate::plugin::capability::dflash_drafter_one_budget_bytes(
                    &dflash2, seats, 2_048, 40_960
                )
                .expect("a layout"),
                (fixed, record)
            );
        }
        // beside a group under the one byte budget the drafter's card holds the fixed part, rank zero
        // its feed-forward halves as beside a pool of seats
        let group =
            crate::plugin::capability::dflash_group_device_bytes(&dflash2, 89, 2_048, 2, 40_960)
                .expect("the group");
        assert_eq!(
            crate::plugin::capability::dflash_group_one_budget_bytes(
                &dflash2, 89, 2_048, 2, 40_960
            )
            .expect("the group"),
            vec![group[0], fixed]
        );
        assert_eq!(group[1], fixed + 16 * record);
        // the host's per-rank ring figure is the plan's: the drafter's card alone
        let kind = crate::plugin::capability::DrafterRingKind::DFlash {
            shape: &dflash2,
            append_rows: 2_048,
        };
        assert_eq!(record, 96_468_992);
        assert_eq!(
            crate::plugin::capability::drafter_ring_record_bytes_by_rank(kind, 2).expect("rings"),
            vec![0, record]
        );
        assert_eq!(
            crate::plugin::capability::drafter_ring_record_bytes_by_rank(kind, 1).expect("rings"),
            vec![DFlashDrafter::ring_record_bytes(&dflash2, 2_048).expect("a ring")]
        );
        let rows = DFlashDrafter::unlent_bytes(&dflash2, 2_048).expect("the rows");
        assert_eq!(
            counted + rows,
            4_060_086_272 + 14_680_064 + 12 * 1_048_576 + 2_097_152
        );
        let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
        // and the lossy decode head's copy of the card's half of the head and its rerank scratch, on
        // every card of the group: the trace's 337,715,200 + 496,640 + 2 x 262,144 bytes, each in granules
        let attach = crate::plugin::capability::lossy_head_copy_device_bytes(248_320, 5_120, 2);
        assert_eq!(attach, 339_738_624 + 3 * granule);
        // rank zero of the pair holds the halves of the feed-forwards: the trace's 710,246,400 bytes
        assert_eq!(
            DFlashDrafter::mlp_shard_device_bytes(&dflash2).expect("a layout"),
            710_246_400_u64.div_ceil(granule) * granule
        );
        assert_eq!(
            crate::plugin::capability::dflash_group_device_bytes(&dflash2, 89, 2_048, 2, 40_960)
                .expect("a layout"),
            vec![710_934_528, counted]
        );
        assert_eq!(granule_bytes(1), granule);
        assert_eq!(granule_bytes(granule), granule);
        assert_eq!(granule_bytes(granule + 1), 2 * granule);
    }

    /// **The walk is the reference's greedy path**, against a direct `f64` reading of
    /// `CandidateSelector.select` at temperature zero on random tables: each row's choice
    /// conditions the next row's predecessor, and the bilinear term can overrule the logits.
    #[test]
    fn the_selector_walk_is_the_references_greedy_path() {
        let (vocabulary, rank, want, anchors) = (64_usize, 8_usize, 7_usize, [5_u32, 40]);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut uniform = || (next() % 2001) as f32 / 1000.0 - 1.0;
        let bf16 = |value: f32| (value.to_bits() >> 16) as u16;
        let predecessor: Vec<u16> = (0..vocabulary * rank)
            .map(|_| bf16(3.0 * uniform()))
            .collect();
        let successor: Vec<u16> = (0..vocabulary * rank)
            .map(|_| bf16(3.0 * uniform()))
            .collect();
        let rows = anchors.len() * want;
        let hidden: Vec<f32> = (0..rows * rank).map(|_| uniform()).collect();
        let values: Vec<f32> = (0..rows * SELECTOR_TOP_K).map(|_| uniform()).collect();
        let indices: Vec<u32> = (0..rows * SELECTOR_TOP_K)
            .map(|_| (next() % vocabulary as u64) as u32)
            .collect();
        let bytes = |table: &[u16]| -> Vec<u8> {
            table.iter().flat_map(|word| word.to_le_bytes()).collect()
        };
        let paths = walk_paths(
            &anchors,
            want,
            rank,
            (&indices, &values),
            &hidden,
            (&bytes(&predecessor), &bytes(&successor)),
        );
        let widen = |bits: u16| f64::from(f32::from_bits(u32::from(bits) << 16));
        let mut overruled = 0;
        for (slot, anchor) in anchors.iter().enumerate() {
            let mut previous = *anchor as usize;
            for proposal in 0..want {
                let row = slot * want + proposal;
                let scores: Vec<f64> = (0..SELECTOR_TOP_K)
                    .map(|k| {
                        let candidate = indices[row * SELECTOR_TOP_K + k] as usize;
                        f64::from(values[row * SELECTOR_TOP_K + k])
                            + (0..rank)
                                .map(|r| {
                                    widen(predecessor[previous * rank + r])
                                        * f64::from(hidden[row * rank + r])
                                        * widen(successor[candidate * rank + r])
                                })
                                .sum::<f64>()
                    })
                    .collect();
                let best = (0..SELECTOR_TOP_K)
                    .fold(0, |best, k| if scores[k] > scores[best] { k } else { best });
                let unary = (0..SELECTOR_TOP_K).fold(0, |best, k| {
                    if values[row * SELECTOR_TOP_K + k] > values[row * SELECTOR_TOP_K + best] {
                        k
                    } else {
                        best
                    }
                });
                overruled += usize::from(best != unary);
                let chosen = indices[row * SELECTOR_TOP_K + best];
                assert_eq!(
                    paths[slot].get(proposal),
                    Some(&chosen),
                    "slot {slot} row {proposal}"
                );
                previous = chosen as usize;
            }
        }
        assert!(
            overruled > 0,
            "the tables never overruled a logit; the test proves less"
        );
    }

    /// **Qwen's vocabulary is cut into thirty-two slices of 7,760**, each a whole number of four and
    /// held in registers, and their 512 candidates are one resident row too; a vocabulary with no
    /// such cut is streamed whole.
    #[test]
    fn a_vocabulary_row_is_cut_into_slices_the_resident_top_sixteen_holds() {
        assert_eq!(selector_slices(248_320), 32);
        assert_eq!(248_320 / 32, 7_760);
        assert_eq!(selector_slices(8_192), 1);
        assert_eq!(selector_slices(16_384), 2);
        // A prime vocabulary has no equal cut.
        assert_eq!(selector_slices(262_139), 1);
    }

    #[test]
    fn a_pass_s_rows_split_into_runs_of_one_seat_at_consecutive_positions() {
        let rows = [(2, 10), (2, 11), (2, 12), (0, 4), (1, 7), (1, 8), (2, 13)];
        assert_eq!(
            append_runs(&rows),
            vec![
                AppendRun {
                    seat: 2,
                    first: 10,
                    row: 0,
                    length: 3
                },
                AppendRun {
                    seat: 0,
                    first: 4,
                    row: 3,
                    length: 1
                },
                AppendRun {
                    seat: 1,
                    first: 7,
                    row: 4,
                    length: 2
                },
                AppendRun {
                    seat: 2,
                    first: 13,
                    row: 6,
                    length: 1
                },
            ]
        );
    }

    /// **A snapshot carries the newest 2,048 positions of a context standing exactly at it**
    /// (ADR-0053 amendment of 2026-10-25), fewer when the window holds fewer, and none of a context
    /// that is unknown, behind or ahead — a restore of those starts empty, as before.
    ///
    /// **Mutation.** Drop the `held == positions` test, or carry the whole window (`span`
    /// uncapped): a row moves.
    #[test]
    fn a_snapshot_carries_the_reach_of_a_context_standing_at_it() {
        use super::{RING_SNAPSHOT_POSITIONS, carried_positions};
        assert_eq!(
            RING_SNAPSHOT_POSITIONS,
            2047 + 1,
            "the radius and the query"
        );
        assert_eq!(carried_positions(Some(4096), 0, 4096), 2048);
        assert_eq!(carried_positions(Some(6144), 1536, 6144), 2048);
        assert_eq!(carried_positions(Some(1024), 0, 1024), 1024);
        assert_eq!(
            carried_positions(Some(2048), 2048, 2048),
            0,
            "restored with nothing"
        );
        assert_eq!(carried_positions(Some(2304), 2048, 2304), 256);
        assert_eq!(carried_positions(None, 0, 2048), 0, "unknown");
        assert_eq!(carried_positions(Some(2047), 0, 2048), 0, "behind");
        assert_eq!(carried_positions(Some(2049), 0, 2048), 0, "ahead");
        assert_eq!(carried_positions(Some(2048), 3000, 2048), 0);
    }

    /// **The section's copies are layer-major, keys then values, each in its own slot at the slot's
    /// start, from the seat's rows at the physical position named**; back in, the same pairs swapped.
    ///
    /// **Mutation.** Copy from the seat's start instead of `first`, or interleave the slots by part
    /// first: a row moves.
    #[test]
    fn a_drafter_section_copies_each_layer_into_its_own_slot() {
        use super::{RING_SNAPSHOT_POSITIONS, RingWindow, ring_section_copies};
        let row = 2048_u64;
        let slot = RING_SNAPSHOT_POSITIONS as u64 * row;
        let caches = [
            (0x10_0000_0000, 0x20_0000_0000),
            (0x30_0000_0000, 0x40_0000_0000),
        ];
        let window = RingWindow {
            seat_bytes: 4608 * row,
            seat: 3,
            first: 512,
            carried: 2048,
        };
        let section = 0x9_0000_0000;
        let out = ring_section_copies(&caches, window, section, true);
        let seat = 3 * 4608 * row + 512 * row;
        assert_eq!(
            out,
            vec![
                (section, 0x10_0000_0000 + seat, 2048 * 2048),
                (section + slot, 0x20_0000_0000 + seat, 2048 * 2048),
                (section + 2 * slot, 0x30_0000_0000 + seat, 2048 * 2048),
                (section + 3 * slot, 0x40_0000_0000 + seat, 2048 * 2048),
            ]
        );
        let back = ring_section_copies(
            &caches,
            RingWindow {
                first: 0,
                carried: 256,
                ..window
            },
            section,
            false,
        );
        assert_eq!(
            back[1],
            (0x20_0000_0000 + 3 * 4608 * row, section + slot, 256 * 2048)
        );
        assert_eq!(back.len(), 4);
    }

    /// **A seat's ring holds the kept history and one whole append** (TF-P02-095 S17): 4,096
    /// positions for the 256-row passes, as before, and 4,608 for 2,048-row ones, which a 4,096-row
    /// ring refused after a slide (2,560 kept + 2,048) and the drafter was given back.
    ///
    /// **Mutation.** Keep the ring at 4,096 for every append: this fails.
    #[test]
    fn a_seat_ring_holds_the_kept_positions_and_one_append() {
        assert_eq!(super::ring_positions(256), super::RING_POSITIONS);
        assert_eq!(super::ring_positions(2048), 4608);
        for rows in [16, 256, 512, 1024, 2048, 4096, 8192] {
            assert!(
                super::KEPT_POSITIONS + rows <= super::ring_positions(rows),
                "{rows}"
            );
        }
    }
}

#[cfg(test)]
mod ring_pool_tests {
    //! The on-demand ring pool (owner decision of 2026-11-07), without a card.
    use super::{
        DFLASH_POOL_MEASURED, DFLASH_POOL_RINGS, RING_RECLAIM_PASSES, RingPool, dflash_pool_rings,
    };

    /// The pool is the draft call's width, at least one ring, at most the seats.
    #[test]
    fn the_pool_is_sixteen_rings_wide_and_no_wider_than_the_seats() {
        assert_eq!(DFLASH_POOL_RINGS, 16);
        assert_eq!(dflash_pool_rings(1), 1);
        assert_eq!(dflash_pool_rings(0), 1);
        assert_eq!(dflash_pool_rings(5), 5);
        assert_eq!(dflash_pool_rings(16), 16);
        assert_eq!(dflash_pool_rings(1024), 16);
    }

    /// The width is where the drafter still wins in the measured table.
    #[test]
    fn the_width_is_where_the_drafter_still_wins_in_the_measured_cells() {
        for (clients, drafted, plain) in DFLASH_POOL_MEASURED {
            if clients <= DFLASH_POOL_RINGS {
                assert!(drafted > 1.3 * plain, "{clients}");
            } else {
                assert!(drafted < 1.01 * plain, "{clients}");
            }
        }
    }

    /// A ring is taken once per seat, a dry pool answers none and takes nothing, and no two seats share a ring.
    #[test]
    fn rings_are_taken_returned_and_never_shared() {
        let mut pool = RingPool::new(40, 16);
        let mut regions = Vec::new();
        for seat in 0..16 {
            let ring = pool.take(seat).expect("a free ring");
            assert_eq!(pool.take(seat), Some(ring), "a seat keeps its ring");
            regions.push(ring);
        }
        regions.sort_unstable();
        regions.dedup();
        assert_eq!(regions.len(), 16);
        assert_eq!(pool.free(), 0);
        for seat in 16..40 {
            assert_eq!(pool.take(seat), None, "a dry pool gives nothing");
            assert_eq!(pool.region(seat), None);
        }
        assert_eq!(pool.free(), 0);
    }

    /// A ring given back is taken by a later seat, and the seat that gave it holds none.
    #[test]
    fn a_ring_is_taken_after_earlier_seats_released() {
        let mut pool = RingPool::new(32, 16);
        let first: Vec<usize> = (0..16).map(|seat| pool.take(seat).expect("ring")).collect();
        assert_eq!(pool.take(20), None);
        pool.give(3);
        pool.give(9);
        assert_eq!(pool.region(3), None);
        assert_eq!(pool.free(), 2);
        let late = pool.take(20).expect("a released ring");
        assert_eq!(late, first[3], "the longest free ring first");
        assert_eq!(pool.take(21), Some(first[9]));
        assert_eq!(pool.take(22), None);
        // giving back a seat that holds none changes nothing
        pool.give(30);
        assert_eq!(pool.free(), 0);
        // every ring named exactly once
        let mut held: Vec<usize> = (0..32).filter_map(|seat| pool.region(seat)).collect();
        held.sort_unstable();
        held.dedup();
        assert_eq!(held.len(), 16);
    }

    /// **The host contract of a dry pool** (execute.rs `drafter_refused`, `take_seat`): any `Err` from the
    /// `draft` word is sticky for the whole request and any exhausted code of `acquire_seat` refuses the
    /// request, so a seat without a ring answers `Ok` with no tokens on both draft roads, and the ring is
    /// taken by an append or a restore, never by `acquire_seat`. **Mutation caught:** the empty answer after
    /// `can_draft`'s refusal, or a ring shortage named in `acquire_seat`.
    #[test]
    fn a_seat_without_a_ring_answers_empty_and_acquire_seat_never_names_a_ring() {
        let squeeze = |text: &str| -> String {
            text.lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let resident = squeeze(include_str!("../plugin/resident.rs"));
        let draft = resident.find("fn draft_word(").expect("the draft word");
        let empty = resident[draft..]
            .find("lacks_drafter_ring(seat)")
            .expect("the empty answer");
        let refusal = resident[draft..]
            .find("has no drafter context at position")
            .expect("the refusal");
        assert!(
            empty < refusal,
            "the ring-less answer comes before any refusal"
        );
        assert!(resident[draft + empty..draft + refusal].contains("return Ok(0)"));
        let tensor = squeeze(include_str!("../plugin/tensor.rs"));
        let draft = tensor.find("fn tensor_draft(").expect("the tensor draft");
        let empty = tensor[draft..]
            .find("lacks_drafter_ring(seat)")
            .expect("the empty answer");
        let refusal = tensor[draft..]
            .find("has no drafter context at position")
            .expect("the refusal");
        assert!(empty < refusal);
        assert!(tensor[draft + empty..draft + refusal].contains("Ok(Some(Vec::new()))"));
        let acquire = resident.find("pub fn acquire_seat(").expect("acquire");
        let end = resident[acquire..]
            .find("pub fn retire_seat(")
            .expect("end");
        let body = &resident[acquire..acquire + end];
        assert!(
            !body.contains("drafter") && !body.contains("dflash"),
            "{body}"
        );
    }

    /// **The one byte budget's rings** (the memory plan's S4b): a take prefers a free ring that still
    /// holds memory, and beside free rings the budget cannot back an idle seat's ring is handed over
    /// under the reclaim rule, that very ring and no unbacked one. **Mutation caught:** a take that
    /// ignores the preference, or a reclaim that hands over the front of the free list.
    #[test]
    fn a_take_prefers_a_backed_ring_and_a_reclaim_beside_unbacked_ones_hands_over_the_idle_ring() {
        use super::RING_RECLAIM_PASSES;
        let mut pool = RingPool::new(4, 3);
        assert_eq!(pool.take_preferring(0, |ring| ring == 2), Some(2));
        assert_eq!(
            pool.take_preferring(1, |_| false),
            Some(0),
            "the front without a preference"
        );
        assert_eq!(
            pool.take_preferring(1, |ring| ring == 1),
            Some(0),
            "a seat keeps its ring"
        );
        assert_eq!(pool.free_list(), vec![1]);
        pool.appended([0, 1]);
        for _ in 0..RING_RECLAIM_PASSES {
            pool.appended([1]);
        }
        assert_eq!(
            pool.reclaim(3, &[]),
            None,
            "a free ring is taken, not reclaimed"
        );
        assert_eq!(
            pool.reclaim_unbacked(3, &[1]),
            Some(0),
            "beside an unbacked free ring, the idle seat's ring"
        );
        assert_eq!(pool.region(3), Some(2), "that very ring");
        assert_eq!(pool.free_list(), vec![1]);
        assert_eq!(
            pool.reclaim_unbacked(3, &[]),
            None,
            "a seat that holds a ring takes none"
        );
    }

    /// **A dry pool hands a newcomer the ring of the least recently followed seat whose request is
    /// over, right after a burst** (the 3090's finding: no seat had been idle for the bound's passes,
    /// so the newcomer drafted nothing): a seat that holds no promise is reclaimed at once, the least
    /// recently followed first, a busy, pinned or promised one only by the idle-pass rule.
    ///
    /// **Mutation.** Drop the promise from `reclaim_unbacked`'s filter or its order: the first
    /// reclaim answers `None`, or hands over seat 2's ring.
    #[test]
    fn a_dry_pool_hands_a_newcomer_the_ring_of_a_seat_whose_request_is_over() {
        let mut pool = RingPool::new(6, 3);
        for seat in 0..3 {
            assert_eq!(pool.take(seat), Some(seat));
        }
        // a burst: every seat followed in the last pass
        pool.appended([0, 1, 2]);
        pool.appended([1, 2]);
        assert_eq!(pool.reclaim(4, &[]), None, "every seat is promised");
        // seats 0 and 2's requests end; seat 0 was followed longest ago
        pool.promise(0, false);
        pool.promise(2, false);
        assert_eq!(pool.reclaim(4, &[0]), Some(2), "a busy seat keeps its ring");
        assert_eq!(pool.region(4), Some(2));
        assert_eq!(
            pool.reclaim(5, &[]),
            Some(0),
            "the least recently followed first"
        );
        assert_eq!(pool.region(5), Some(0));
        pool.promise(1, false);
        pool.pin(1, true);
        assert_eq!(pool.reclaim(3, &[]), None, "a pinned seat keeps its ring");
        pool.promise(4, false);
        assert_eq!(
            pool.reclaim(3, &[]),
            Some(4),
            "then the next seat whose request is over"
        );
        // an unpromised seat followed just now goes before a promised one idle past the bound
        let mut pool = RingPool::new(4, 2);
        assert_eq!(pool.take(0), Some(0));
        pool.appended([0]);
        for _ in 0..super::RING_RECLAIM_PASSES {
            pool.appended(std::iter::empty());
        }
        assert_eq!(pool.take(1), Some(1));
        pool.appended([1]);
        pool.promise(1, false);
        assert_eq!(
            pool.reclaim(2, &[]),
            Some(1),
            "the seat whose request is over first"
        );
        // of two unpromised seats, the one followed longest ago
        let mut pool = RingPool::new(4, 2);
        assert_eq!(pool.take(0), Some(0));
        assert_eq!(pool.take(1), Some(1));
        pool.appended([1]);
        pool.appended([0]);
        pool.promise(0, false);
        pool.promise(1, false);
        assert_eq!(
            pool.reclaim(2, &[]),
            Some(1),
            "seat 1 was followed longest ago"
        );
    }

    /// **A pinned seat's ring is never reclaimed** (A1 review H1): a seat an import writes takes no
    /// word, so it goes idle past the bound; while it is pinned a dry pool hands another seat nothing
    /// from it, and once unpinned its ring is reclaimed as any idle seat's.
    ///
    /// **Mutation.** Leave the pin out of `reclaim_unbacked`'s filter: the importing seat's ring is
    /// handed over, and this fails.
    #[test]
    fn a_pinned_seats_ring_is_never_reclaimed() {
        use super::RING_RECLAIM_PASSES;
        let mut pool = RingPool::new(4, 2);
        pool.take(0).expect("a ring");
        pool.take(1).expect("a ring");
        pool.pin(0, true);
        for _ in 0..=RING_RECLAIM_PASSES {
            pool.appended([1]);
        }
        assert_eq!(pool.reclaim(2, &[]), None, "only the pinned seat is idle");
        assert!(pool.region(0).is_some(), "the pinned seat keeps its ring");
        assert_eq!(pool.reclaim_unbacked(2, &[]), None);
        pool.pin(0, false);
        assert_eq!(pool.reclaim(2, &[]), Some(0), "unpinned, it is reclaimed");
    }

    /// **A dry pool hands a seat the ring of the seat idle longest, once it is idle for the bound**
    /// (TF-P02-104, 2026-11-12): never a seat of the same pass, never one that appended within the
    /// last [`RING_RECLAIM_PASSES`] passes, never while a ring is free, and the seat that gave it
    /// holds none. **Mutation caught:** no bound, the newest idle seat first, a busy seat taken, or a
    /// reclaim beside a free ring.
    #[test]
    fn a_dry_pool_reclaims_the_ring_idle_longest() {
        use super::RING_RECLAIM_PASSES;
        let mut pool = RingPool::new(8, 3);
        for seat in 0..3 {
            pool.take(seat).expect("a ring");
        }
        pool.appended([0, 1, 2]);
        // seat 1 appends later than 0 and 2
        pool.appended([1]);
        assert_eq!(pool.reclaim(5, &[]), None, "nobody idle long enough");
        for _ in 0..RING_RECLAIM_PASSES - 1 {
            pool.appended([]);
        }
        assert_eq!(
            pool.reclaim(5, &[]),
            Some(0),
            "the longest idle, the lower seat first"
        );
        assert_eq!(pool.region(0), None);
        assert!(pool.region(5).is_some());
        assert_eq!(
            pool.reclaim(6, &[2]),
            None,
            "seat 2 rides this pass, seat 1 is not idle long enough"
        );
        pool.appended([]);
        assert_eq!(pool.reclaim(6, &[]), Some(2));
        assert_eq!(
            pool.reclaim(5, &[]),
            None,
            "a seat that holds a ring takes none"
        );
        pool.give(6);
        assert_eq!(
            pool.reclaim(7, &[]),
            None,
            "a free ring is taken, not reclaimed"
        );
        let mut held: Vec<usize> = (0..8).filter_map(|seat| pool.region(seat)).collect();
        held.sort_unstable();
        held.dedup();
        assert_eq!(held.len(), 2);
    }

    /// A reset returns every ring.
    #[test]
    fn a_reset_returns_every_ring() {
        let mut pool = RingPool::new(8, 4);
        for seat in 0..4 {
            pool.take(seat);
        }
        pool.reset();
        assert_eq!(pool.free(), 4);
        assert!((0..8).all(|seat| pool.region(seat).is_none()));
    }

    /// **A ring that rides a seat's promise is held until it is taken or the promise goes** (the ring
    /// rule of 2026-11-19): `hold_ahead` marks the seat; the take, a promise given back, a reset and a
    /// cleared hold let it go, and nothing else moves the other seats' marks or the rings.
    ///
    /// **Mutation caught:** a promise given back that keeps the ring riding (the next request on the
    /// seat would be charged a ring it never asked for), a reset that keeps it, a take that leaves the
    /// mark (a ring given back later would make the seat ride again).
    #[test]
    fn a_ring_rides_its_seats_promise_until_the_promise_goes() {
        let mut pool = RingPool::new(4, 2);
        assert!(
            !pool.held_ahead(0),
            "no ring rides before a promise holds it"
        );
        pool.hold_ahead(0, true);
        pool.hold_ahead(2, true);
        assert!(pool.held_ahead(0) && pool.held_ahead(2) && !pool.held_ahead(1));
        assert!(!pool.held_ahead(9), "a seat outside the pool rides nothing");
        pool.promise(0, true);
        assert!(pool.held_ahead(0), "a promise kept keeps its ring riding");
        pool.promise(0, false);
        assert!(
            !pool.held_ahead(0),
            "a promise given back takes its ring's hold with it"
        );
        assert!(pool.held_ahead(2), "the other seats keep theirs");
        assert_eq!(pool.take(2), Some(0));
        assert!(!pool.held_ahead(2), "a ring taken ends its ride");
        pool.give(2);
        assert!(
            !pool.held_ahead(2),
            "a ring given back after its take never revives the ride"
        );
        pool.hold_ahead(2, true);
        pool.hold_ahead(2, false);
        assert!(!pool.held_ahead(2));
        pool.hold_ahead(3, true);
        pool.reset();
        assert!(!pool.held_ahead(3), "a reset lets every ring go");
        assert_eq!(pool.free(), 2);
    }

    /// **The ring pool before the shared table, transcribed as the oracle** (the source of
    /// `RingPool` on main before ADR-0069 step 4's AMD adoption, its doc lines left out): the
    /// adopted pool must answer every take, give, reclaim and count as this did.
    #[derive(Debug, Clone)]
    struct RingPoolOracle {
        of: Vec<Option<usize>>,
        free: std::collections::VecDeque<usize>,
        rings: usize,
        dry: u64,
        clock: u64,
        used: Vec<u64>,
        pinned: Vec<bool>,
        promised: Vec<bool>,
        ahead: Vec<bool>,
    }

    impl RingPoolOracle {
        fn new(seats: usize, rings: usize) -> Self {
            Self {
                of: vec![None; seats],
                free: (0..rings).collect(),
                rings,
                dry: 0,
                clock: 0,
                used: vec![0; seats],
                pinned: vec![false; seats],
                promised: vec![true; seats],
                ahead: vec![false; seats],
            }
        }

        fn promise(&mut self, seat: usize, promised: bool) {
            if let Some(slot) = self.promised.get_mut(seat) {
                *slot = promised;
            }
            if !promised {
                self.hold_ahead(seat, false);
            }
        }

        fn hold_ahead(&mut self, seat: usize, held: bool) {
            if let Some(slot) = self.ahead.get_mut(seat) {
                *slot = held;
            }
        }

        fn held_ahead(&self, seat: usize) -> bool {
            self.ahead.get(seat).copied().unwrap_or(false)
        }

        fn pin(&mut self, seat: usize, pinned: bool) {
            if let Some(slot) = self.pinned.get_mut(seat) {
                *slot = pinned;
            }
        }

        fn reset(&mut self) {
            self.of.iter_mut().for_each(|ring| *ring = None);
            self.free = (0..self.rings).collect();
            self.ahead.iter_mut().for_each(|held| *held = false);
        }

        fn take(&mut self, seat: usize) -> Option<usize> {
            let slot = self.of.get_mut(seat)?;
            if slot.is_none() {
                *slot = self.free.pop_front();
                if slot.is_some()
                    && let Some(used) = self.used.get_mut(seat)
                {
                    *used = self.clock;
                }
                // **a ring taken ends its ride** (the ring rule's review, Low): the mark covers the
                // promise up to the take, so a ring given back later (a cut to zero, a context left
                // unknown) never makes the seat ride again on a stale mark
                if slot.is_some()
                    && let Some(ahead) = self.ahead.get_mut(seat)
                {
                    *ahead = false;
                }
            }
            *slot
        }

        fn take_preferring(
            &mut self,
            seat: usize,
            prefer: impl Fn(usize) -> bool,
        ) -> Option<usize> {
            if self.of.get(seat)?.is_none()
                && let Some(at) = self.free.iter().position(|&ring| prefer(ring))
            {
                let ring = self.free.remove(at)?;
                self.free.push_front(ring);
            }
            self.take(seat)
        }

        fn free_list(&self) -> Vec<usize> {
            self.free.iter().copied().collect()
        }

        fn appended(&mut self, seats: impl IntoIterator<Item = usize>) {
            self.clock += 1;
            for seat in seats {
                if self.of.get(seat).is_some_and(Option::is_some)
                    && let Some(used) = self.used.get_mut(seat)
                {
                    *used = self.clock;
                }
            }
        }

        fn reclaim(&mut self, seat: usize, busy: &[usize]) -> Option<usize> {
            if !self.free.is_empty() {
                return None;
            }
            self.reclaim_unbacked(seat, busy)
        }

        fn reclaim_unbacked(&mut self, seat: usize, busy: &[usize]) -> Option<usize> {
            if seat >= self.of.len() || self.of[seat].is_some() {
                return None;
            }
            let clock = self.clock;
            let promised = |other: usize| self.promised.get(other).copied().unwrap_or(true);
            let victim = (0..self.of.len())
                .filter(|&other| {
                    other != seat
                        && self.of[other].is_some()
                        && !busy.contains(&other)
                        && !self.pinned.get(other).copied().unwrap_or(false)
                        && (!promised(other)
                            || clock.saturating_sub(self.used[other]) >= RING_RECLAIM_PASSES)
                })
                .min_by_key(|&other| (promised(other), self.used[other], other))?;
            // the idle seat gives its ring back and `seat` takes that ring (beside free rings the device
            // cannot back, the ring with memory behind it), as after any give-back
            let ring = self.of[victim];
            self.give(victim);
            self.take_preferring(seat, |free| Some(free) == ring);
            Some(victim)
        }

        fn give(&mut self, seat: usize) {
            if let Some(ring) = self.of.get_mut(seat).and_then(Option::take) {
                self.free.push_back(ring);
            }
        }

        fn region(&self, seat: usize) -> Option<usize> {
            self.of.get(seat).copied().flatten()
        }

        const fn rings(&self) -> usize {
            self.rings
        }

        fn free(&self) -> usize {
            self.free.len()
        }

        const fn dry(&self) -> u64 {
            self.dry
        }

        fn count_dry(&mut self) {
            self.dry += 1;
        }
    }

    /// A splitmix64 stream: the parity runs are the same on every machine.
    struct Draw(u64);

    impl Draw {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn below(&mut self, bound: usize) -> usize {
            usize::try_from(self.next() % bound.max(1) as u64).unwrap_or(0)
        }
    }

    /// **The adopted pool reclaims as the oracle, reclaim for reclaim** (ADR-0069 step 4, AMD's
    /// adoption: the shared Ring table, its pass clock, pins, promises, rides and two-tier reclaim
    /// in place of the drafter's own): 300 random pools of 1 to 10 seats and 1 to 6 rings, 600
    /// random words each, passes of up to 3 x [`RING_RECLAIM_PASSES`] appends so the idle-pass tier
    /// fires, every take (plain, preferring a random set of mapped rings, and a take whose map the
    /// housing refuses, given back at once as `acquire_ring` does), give, promise, ride, pin,
    /// reclaim (dry and beside unbacked rings) and reset; every answer and, after each word, every
    /// seat's ring and ride, the free list in its order, the free count and the dry count are the
    /// oracle's.
    ///
    /// **Mutation.** Drop the second tier from `PoolRecords::ring_victim`, order its tiers the other
    /// way, take the newest free ring, or keep a ride across a take: the first differing word fails.
    #[test]
    fn the_adopted_pool_reclaims_as_the_oracle_reclaim_for_reclaim() {
        let mut draw = Draw(0x5eed_0069_0004_0002);
        let mut reclaims = 0;
        for _ in 0..300 {
            let seats = 1 + draw.below(10);
            let rings = 1 + draw.below(6);
            let mut pool = RingPool::new(seats, rings);
            let mut oracle = RingPoolOracle::new(seats, rings);
            assert_eq!(pool.rings(), oracle.rings());
            for word in 0..600 {
                let seat = draw.below(seats + 1);
                let mapped = draw.next();
                let prefer = move |ring: usize| ring < 64 && (mapped >> ring) & 1 == 1;
                let busy: Vec<usize> = (0..seats).filter(|_| draw.below(4) == 0).collect();
                match draw.below(14) {
                    0 => assert_eq!(pool.take(seat), oracle.take(seat), "{word}"),
                    1 | 2 => assert_eq!(
                        pool.take_preferring(seat, prefer),
                        oracle.take_preferring(seat, prefer),
                        "{word}"
                    ),
                    3 => {
                        // a take whose map the housing refuses: given back at once
                        let taken = pool.take_preferring(seat, prefer);
                        assert_eq!(taken, oracle.take_preferring(seat, prefer), "{word}");
                        if taken.is_some() {
                            pool.give(seat);
                            oracle.give(seat);
                        }
                    }
                    4 => {
                        pool.give(seat);
                        oracle.give(seat);
                    }
                    5 => {
                        let promised = draw.below(3) != 0;
                        pool.promise(seat, promised);
                        oracle.promise(seat, promised);
                    }
                    6 => {
                        let held = draw.below(2) == 0;
                        pool.hold_ahead(seat, held);
                        oracle.hold_ahead(seat, held);
                    }
                    7 => {
                        let pinned = draw.below(3) == 0;
                        pool.pin(seat, pinned);
                        oracle.pin(seat, pinned);
                    }
                    8 => {
                        let answer = pool.reclaim(seat, &busy);
                        reclaims += usize::from(answer.is_some());
                        assert_eq!(answer, oracle.reclaim(seat, &busy), "{word}");
                    }
                    9 => {
                        let answer = pool.reclaim_unbacked(seat, &busy);
                        reclaims += usize::from(answer.is_some());
                        assert_eq!(answer, oracle.reclaim_unbacked(seat, &busy), "{word}");
                    }
                    10 => {
                        if draw.below(30) == 0 {
                            pool.reset();
                            oracle.reset();
                        }
                    }
                    11 => {
                        pool.count_dry();
                        oracle.count_dry();
                    }
                    _ => {
                        // one follow set a burst, so the seats outside it age into the idle tier
                        let passes = 1 + draw.below(3 * RING_RECLAIM_PASSES as usize);
                        let followed: Vec<usize> =
                            (0..seats).filter(|_| draw.below(3) == 0).collect();
                        for _ in 0..passes {
                            pool.appended(followed.iter().copied());
                            oracle.appended(followed.iter().copied());
                        }
                    }
                }
                for seat in 0..=seats {
                    assert_eq!(pool.region(seat), oracle.region(seat), "{word} ring {seat}");
                    // the drafter asks a ride with no ring held (`ring_held_ahead`)
                    assert_eq!(
                        pool.held_ahead(seat),
                        oracle.held_ahead(seat) && oracle.region(seat).is_none(),
                        "{word} ride {seat}"
                    );
                }
                assert_eq!(pool.free_list(), oracle.free_list(), "{word}");
                assert_eq!(pool.free(), oracle.free(), "{word}");
                assert_eq!(pool.dry(), oracle.dry(), "{word}");
            }
        }
        // the oracle's own floor: enough reclaims that both tiers and the pin were exercised (a
        // count of words, not a capacity)
        const ORACLE_RECLAIMS_AT_LEAST: usize = 1_000;
        assert!(
            reclaims > ORACLE_RECLAIMS_AT_LEAST,
            "the runs reclaim ({reclaims})"
        );
    }
}

#[cfg(test)]
mod split_mlp_tests {
    //! The split feed-forward's tile placement for drafts of several groups (TF-P02-095 S20).
    use super::*;

    /// **Each half of the gated activation lands at its columns of every group of the whole
    /// tile**: the second half starts `half / 16` column blocks into a group, and the group stride
    /// is the whole tile's. **Mutation caught:** the half's own group stride (the second group of a
    /// 32-row draft would land inside the first), or the second half placed by rows.
    #[test]
    fn a_half_of_the_activation_lands_at_the_whole_tiles_group_stride() {
        let (half, whole) = (8_704, 17_408);
        assert_eq!(second_half_offset(half), (half / 16 * 512) as u64);
        // one group of sixteen rows: where the one-group split always wrote it
        assert_eq!(second_half_offset(half), (16 * half * 2) as u64);
        let dispatch = silu_into_tile(0x1000, 0x2000, 0x3000, half, 64, whole);
        let word = |offset: usize| {
            dispatch
                .arguments
                .iter()
                .find(|(at, _)| *at == offset)
                .map(|(_, value)| *value)
        };
        assert_eq!(
            word(40),
            Some(crate::kernels::qwen::tile_group_bytes(whole) as u64)
        );
        assert_eq!(word(32), Some(half as u64));
        assert_eq!(dispatch.workgroups, sliced_workgroups(half, 64));
    }
}

#[cfg(test)]
mod fold_tests {
    //! The drafter's normalization folds (TF-P02-095 S22): every guard of [`folds_addition`] and
    //! [`folds_conversion`] has a case it alone refuses.
    use super::*;

    const D: usize = 5_120;
    const ROWS: usize = 16;
    const HIDDEN: u64 = 0x10_0000;
    const CONV: u64 = 0x20_0000;
    const NORMED: u64 = 0x30_0000;
    const TILE: u64 = 0x40_0000;
    const WEIGHT: u64 = 0x50_0000;
    const ZERO: u64 = 0x60_0000;
    const ZERO_BYTES: usize = ROWS * D * 4;

    fn set(dispatch: &mut Dispatch, offset: usize, value: u64) {
        dispatch.arguments.push((offset, value));
    }

    fn the_add() -> Dispatch {
        add(HIDDEN, CONV, ROWS * D)
    }

    fn the_norm() -> Dispatch {
        rms(NORMED, HIDDEN, WEIGHT, D, 1e-6, ROWS)
    }

    fn the_half() -> Dispatch {
        half(TILE, NORMED, D, ROWS)
    }

    /// **The draft's addition, normalization and conversion become one `RmsRow`** that folds the
    /// conv rows and the rows of `-0.0` as its exchange over its sixteen rows and writes the tile
    /// of its own width, one row a token, as one word; the dispatch around them is untouched.
    #[test]
    fn an_addition_a_norm_and_a_conversion_fold_into_one_normalization() {
        let before = copy(0x70_0000, 0x80_0000, 4096);
        let mut plan = vec![
            before.clone(),
            the_add(),
            the_norm(),
            the_half(),
            before.clone(),
        ];
        fold_drafter_norms(&mut plan, ZERO, ZERO_BYTES);
        assert_eq!(plan.len(), 3);
        let fused = &plan[1];
        assert_eq!(fused.program, Program::RmsRow);
        assert!(fused.barrier);
        assert_eq!(fused.workgroups as usize, ROWS);
        assert_eq!(argument(fused, 0), NORMED);
        assert_eq!(argument(fused, 8), HIDDEN);
        assert_eq!(argument(fused, 80), CONV);
        assert_eq!(argument(fused, 88), ZERO);
        assert_eq!(argument(fused, 96), ROWS as u64);
        assert_eq!(argument(fused, 56), TILE);
        assert_eq!(argument(fused, 72), D as u64 | (1 << 32));
        // the exchange's partial keeps its whole address in the block the runner writes
        let mut block = [0u8; crate::kernels::program::KERNARG_BLOCK];
        for (offset, value) in &fused.arguments {
            block[*offset..*offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(u64::from_le_bytes(block[80..88].try_into().unwrap()), CONV);
        assert_eq!(u32::from_le_bytes(block[76..80].try_into().unwrap()), 1);
        assert_eq!(plan[0].program, before.program);
        assert_eq!(plan[2].program, before.program);
    }

    /// **Every guard of the addition's fold refuses a case of its own**, and the plan keeps the
    /// addition: removing any one of them makes its case fold.
    #[test]
    fn each_guard_of_the_addition_refuses_its_own_case() {
        assert!(folds_addition(&the_add(), &the_norm(), ZERO_BYTES));
        let cases: Vec<(&str, Dispatch, Dispatch, usize)> = vec![
            (
                "a program other than the addition",
                {
                    let mut add = the_add();
                    add.program = Program::CopyFlat;
                    add
                },
                the_norm(),
                ZERO_BYTES,
            ),
            (
                "an addition that does not wait",
                {
                    let mut add = the_add();
                    add.barrier = false;
                    add
                },
                the_norm(),
                ZERO_BYTES,
            ),
            (
                "a normalization that does not wait",
                the_add(),
                {
                    let mut norm = the_norm();
                    norm.barrier = false;
                    norm
                },
                ZERO_BYTES,
            ),
            (
                "another operation",
                {
                    let mut add = the_add();
                    set(&mut add, 28, ElementwiseOp::AddScale as u64);
                    add
                },
                the_norm(),
                ZERO_BYTES,
            ),
            (
                "an addition that is not flat",
                {
                    let mut add = the_add();
                    set(&mut add, 48, 512);
                    add
                },
                the_norm(),
                ZERO_BYTES,
            ),
            (
                "an addition that writes a half form",
                {
                    let mut add = the_add();
                    set(&mut add, 72, TILE);
                    add
                },
                the_norm(),
                ZERO_BYTES,
            ),
            (
                "an addition into another buffer",
                {
                    let mut add = the_add();
                    set(&mut add, 0, CONV + 0x10_0000);
                    add
                },
                the_norm(),
                ZERO_BYTES,
            ),
            (
                "an addition of another first operand",
                {
                    let mut add = the_add();
                    set(&mut add, 8, CONV + 0x10_0000);
                    add
                },
                the_norm(),
                ZERO_BYTES,
            ),
            (
                "an addend at zero, which the program reads as no fold",
                {
                    let mut add = the_add();
                    set(&mut add, 16, 0);
                    add
                },
                the_norm(),
                ZERO_BYTES,
            ),
            (
                "an addition over other rows",
                add(HIDDEN, CONV, (ROWS - 1) * D),
                the_norm(),
                ZERO_BYTES,
            ),
            (
                "a normalization of another program",
                the_add(),
                {
                    let mut norm = the_norm();
                    norm.program = Program::RmsRows;
                    norm
                },
                ZERO_BYTES,
            ),
            (
                "a normalization at a source stride",
                the_add(),
                {
                    let mut norm = the_norm();
                    set(&mut norm, 40, D as u64 * 2);
                    norm
                },
                ZERO_BYTES,
            ),
            (
                "a normalization of grouped rows",
                the_add(),
                {
                    let mut norm = the_norm();
                    set(&mut norm, 48, 4);
                    norm
                },
                ZERO_BYTES,
            ),
            (
                "a normalization that already folds an exchange",
                the_add(),
                {
                    let mut norm = the_norm();
                    set(&mut norm, 80, CONV);
                    norm
                },
                ZERO_BYTES,
            ),
            (
                "rows of -0.0 shorter than the rows",
                the_add(),
                the_norm(),
                ZERO_BYTES - 4,
            ),
        ];
        for (name, add, norm, bytes) in cases {
            assert!(!folds_addition(&add, &norm, bytes), "{name}");
            let mut plan = vec![add, norm];
            fold_drafter_norms(&mut plan, ZERO, bytes);
            assert_eq!(plan.len(), 2, "{name}");
        }
    }

    /// **Every guard of the conversion's fold refuses a case of its own**, and the plan keeps the
    /// conversion: removing any one of them makes its case fold.
    #[test]
    fn each_guard_of_the_conversion_refuses_its_own_case() {
        assert!(folds_conversion(&the_norm(), &the_half()));
        let narrow = 384;
        let cases: Vec<(&str, Dispatch, Dispatch)> = vec![
            (
                "a normalization of another program",
                {
                    let mut norm = the_norm();
                    norm.program = Program::RmsRows;
                    norm
                },
                the_half(),
            ),
            ("a conversion of another program", the_norm(), {
                let mut half = the_half();
                half.program = Program::SiluHalf;
                half
            }),
            (
                "a normalization at a source stride",
                {
                    let mut norm = the_norm();
                    set(&mut norm, 40, D as u64 * 2);
                    norm
                },
                the_half(),
            ),
            (
                "a normalization of grouped rows",
                {
                    let mut norm = the_norm();
                    set(&mut norm, 48, 4);
                    norm
                },
                the_half(),
            ),
            (
                "a normalization with a half form of its own",
                {
                    let mut norm = the_norm();
                    set(&mut norm, 56, TILE + 0x10_0000);
                    norm
                },
                the_half(),
            ),
            (
                "a normalization that quantizes its half form",
                {
                    let mut norm = the_norm();
                    set(&mut norm, crate::kernels::qwen::NORM_MX_ARGUMENT, 1);
                    norm
                },
                the_half(),
            ),
            (
                "a conversion of other rows",
                the_norm(),
                half(TILE, HIDDEN, D, ROWS),
            ),
            (
                "a conversion into nothing",
                the_norm(),
                half(0, NORMED, D, ROWS),
            ),
            ("a conversion of another width", the_norm(), {
                let mut half = the_half();
                set(&mut half, 16, (D - 256) as u64);
                half
            }),
            (
                "a width of half steps",
                rms(NORMED, HIDDEN, WEIGHT, narrow, 1e-6, ROWS),
                half(TILE, NORMED, narrow, ROWS),
            ),
            ("a conversion at another group stride", the_norm(), {
                let mut half = the_half();
                set(
                    &mut half,
                    24,
                    crate::kernels::qwen::tile_group_bytes(2 * D) as u64,
                );
                half
            }),
            // 67 wraps to the true shift of three in a release build's shifts
            ("a slice shift past the word", the_norm(), {
                let mut half = the_half();
                set(&mut half, 28, 67);
                half
            }),
            ("slices that do not cover the width", the_norm(), {
                let mut half = the_half();
                set(&mut half, 20, 1);
                half
            }),
            (
                "rows that are not whole token groups",
                rms(NORMED, HIDDEN, WEIGHT, D, 1e-6, ROWS + 1),
                half(TILE, NORMED, D, ROWS),
            ),
            (
                "a conversion of more token groups",
                the_norm(),
                half(TILE, NORMED, D, 2 * ROWS),
            ),
        ];
        for (name, norm, half) in cases {
            assert!(!folds_conversion(&norm, &half), "{name}");
            let mut plan = vec![norm, half];
            fold_drafter_norms(&mut plan, ZERO, ZERO_BYTES);
            assert_eq!(plan.len(), 2, "{name}");
        }
    }

    /// **A cut plan folds segment by segment and every cut moves to its segment's new end**: an
    /// addition and its normalization on either side of a cut stay apart, and the cut after a fold
    /// stands where the folded segment ends. **Mutation caught:** folding the plan whole (the pair
    /// across the cut folds), or cuts left at their old indices.
    #[test]
    fn a_cut_plan_folds_each_segment_and_moves_its_cuts() {
        let cut = |at: usize| DraftCut {
            at,
            raise: Some(at),
            wait: None,
        };
        // [add, norm, half] | [add] | [norm, copy]
        let plan = vec![
            the_add(),
            the_norm(),
            the_half(),
            the_add(),
            the_norm(),
            copy(0x70_0000, 0x80_0000, 4096),
        ];
        let (folded, cuts) = fold_segments(plan, vec![cut(3), cut(4)], |segment| {
            fold_drafter_norms(segment, ZERO, ZERO_BYTES);
        });
        assert_eq!(folded.len(), 4);
        assert_eq!(
            cuts.iter().map(|cut| cut.at).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(cuts[0].raise, Some(3));
        assert_eq!(folded[1].program, Program::Elementwise);
        assert_eq!(folded[2].program, Program::RmsRow);
        assert_eq!(argument(&folded[2], 80), 0);
    }
}

#[cfg(test)]
mod negative_zero_tests {
    //! The rows of `-0.0` the folded normalizations read (TF-P02-095 S22).
    use super::*;

    /// **The rows of `-0.0` are the widest verify pass's or draft's, never a prompt's append**:
    /// at an append of 2,048 rows they stay 64 rows of the model width, a megabyte and a quarter
    /// where the append's rows would be forty, which at 64k left the second card without room for
    /// the drafter's MXFP4 head. **Mutation caught:** the buffer sized by the append.
    #[test]
    fn the_negative_zero_rows_are_a_verify_pass_and_not_a_prompt() {
        let shape = DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5120,
            hidden_dim: 17408,
            block_size: 8,
            mask_token: 248_070,
            target_layers: vec![5, 19, 33, 47, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            vocabulary: 248_320,
            selector: None,
            windows: Vec::new(),
        };
        let (buffers, _) =
            DrafterBuffers::of(&shape, 8, 2_048, 8, RingMode::Buffers).expect("the buffers");
        assert_eq!(buffers.negative_zero, (64 * 5120 * 4) as u64);
        let (narrow, _) =
            DrafterBuffers::of(&shape, 1, 256, 1, RingMode::Buffers).expect("the buffers");
        assert_eq!(narrow.negative_zero, (64 * 5120 * 4) as u64);
    }

    /// **The drafter is charged the pool's rings, not the seats'**: the same bytes beside 16 and beside 1,024
    /// seats, and 16 rings of 94,371,840 B (10 buffers of 4,608 positions) plus the fixed part beside 62.
    /// **Mutation caught:** a charge that follows the seats.
    #[test]
    fn the_charge_is_the_pools_rings_and_not_the_seats() {
        let shape = DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5120,
            hidden_dim: 17408,
            block_size: 8,
            mask_token: 248_070,
            target_layers: vec![5, 19, 33, 47, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            vocabulary: 248_320,
            selector: None,
            windows: Vec::new(),
        };
        let bytes = |seats: usize| {
            let (buffers, _) = DrafterBuffers::of(
                &shape,
                dflash_pool_rings(seats),
                2_048,
                seats.min(16),
                RingMode::Buffers,
            )
            .expect("buffers");
            buffers.device_bytes(shape.layers)
        };
        assert_eq!(bytes(16), bytes(62));
        assert_eq!(bytes(16), bytes(1024));
        let cache = |seats: usize| {
            DrafterBuffers::of(
                &shape,
                dflash_pool_rings(seats),
                2_048,
                16,
                RingMode::Buffers,
            )
            .expect("buffers")
            .0
            .cache
        };
        // ten buffers (keys and values of five layers) of 4,608 positions make one ring
        let ring = (4_608 * CACHE_ROW * 2 * 10) as u64;
        assert_eq!(ring, 94_371_840);
        assert_eq!(10 * (cache(62) - cache(1)), 15 * ring);
    }

    /// **The drafter's load holds no prompt-pass rows but its accumulated row and a stash of 128 rows**
    /// (owner decision of 2026-11-13): at a 2,048-row pass the 27B's DFlash 2 drafter is charged
    /// 276,299,776 B less than with its own rows (the stash's 1,920 rows, the tile, part, key and value
    /// rows), and an attach beside a target that lends none adds the tile, part, key, value and a whole
    /// stash, 289,406,976 B. **Mutation caught:** a load that allocates the rows a target lends, or a
    /// charge of a whole stash at the load.
    #[test]
    fn the_load_holds_no_rows_a_target_lends() {
        let shape = DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5120,
            hidden_dim: 17408,
            block_size: 8,
            mask_token: 248_070,
            target_layers: vec![5, 19, 33, 47, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            vocabulary: 248_320,
            selector: None,
            windows: Vec::new(),
        };
        let (buffers, _) =
            DrafterBuffers::of(&shape, 16, 2_048, 16, RingMode::Buffers).expect("the buffers");
        let rows = buffers.append;
        assert_eq!(buffers.accumulated, (2_048 * 5120 * 4) as u64);
        assert_eq!(
            rows.load_stash_rows(),
            crate::kernels::append_room::STASH_ROWS
        );
        let own = rows.tile + rows.part + rows.key + rows.value + rows.stash(2_048);
        assert_eq!(own, 289_406_976);
        assert_eq!(rows.own_bytes(), own);
        assert_eq!(own - rows.stash(128), 276_299_776);
        assert_eq!(
            DFlashDrafter::unlent_bytes(&shape, 2_048).expect("the rows"),
            own
        );
    }
}

#[cfg(test)]
mod merge_slices_tests {
    use super::*;

    /// The card's second pass, round for round: sixteen times the first candidate after the one
    /// taken before, starting after positive infinity at position `u32::MAX` (`top_k.rs`).
    fn rounds(values: &[f32]) -> Vec<(f32, usize)> {
        let (mut previous, mut previous_at) = (f32::INFINITY, u32::MAX as usize);
        let mut taken = Vec::new();
        for _ in 0..SELECTOR_TOP_K {
            let (mut best, mut best_at) = (f32::NEG_INFINITY, u32::MAX as usize);
            for (at, value) in values.iter().copied().enumerate() {
                let after = value < previous || (value == previous && at > previous_at);
                let before = value > best || (value == best && at < best_at);
                if after && before {
                    best = value;
                    best_at = at;
                }
            }
            taken.push((best, best_at));
            previous = best;
            previous_at = best_at;
        }
        taken
    }

    fn pseudo(seed: u64, at: usize) -> u64 {
        let mut word = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(at as u64)
            .wrapping_mul(1_442_695_040_888_963_407);
        word ^= word >> 33;
        word
    }

    /// **The host merge answers what the card's pass answered**, over rows of many ties,
    /// not-a-numbers, infinities of both signs and both zeros (S28).
    #[test]
    fn the_host_merge_takes_the_sixteen_the_cards_pass_takes() {
        let (per_row, slice, rows) = (32 * SELECTOR_TOP_K, 7_760, 7);
        for seed in 0..40u64 {
            let values: Vec<f32> = (0..rows * per_row)
                .map(|at| match pseudo(seed, at) % 53 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => -0.0,
                    4 => 0.0,
                    word => (word % 7) as f32 - 3.0,
                })
                .collect();
            let local: Vec<u32> = (0..rows * per_row)
                .map(|at| (pseudo(seed + 99, at) % slice as u64) as u32)
                .collect();
            let (indices, kept) =
                merge_slices(&values, &local, per_row, slice).expect("sixteen candidates a row");
            for row in 0..rows {
                let expected = rounds(&values[row * per_row..(row + 1) * per_row]);
                for (rank, (value, position)) in expected.into_iter().enumerate() {
                    let at = row * SELECTOR_TOP_K + rank;
                    assert_eq!(kept[at].to_bits(), value.to_bits(), "seed {seed} row {row}");
                    let index = (position / SELECTOR_TOP_K) * slice
                        + local[row * per_row + position] as usize;
                    assert_eq!(indices[at] as usize, index, "seed {seed} row {row}");
                }
            }
        }
    }

    /// **The sixteen kept by insertion are the sorted row's first sixteen, in its order** (L11):
    /// against the sort the merge ran before, over rows of many ties, both zeros, negative
    /// infinities, not-a-numbers and positive infinities, rows with exactly sixteen it could take
    /// and rows whose best candidates come last.
    ///
    /// **Mutation caught:** a candidate equal to the sixteenth kept (the later position must lose),
    /// a tie inserted ahead of an earlier position, the zeros told apart, or the eviction of
    /// another kept candidate than the last.
    #[test]
    fn the_insertion_keeps_the_sorted_rows_first_sixteen() {
        let sorted = |row: &[f32]| -> Option<Vec<usize>> {
            let mut order: Vec<usize> = (0..row.len())
                .filter(|at| !row[*at].is_nan() && row[*at] != f32::INFINITY)
                .collect();
            if order.len() < SELECTOR_TOP_K {
                return None;
            }
            order.sort_by(|a, b| {
                row[*b]
                    .partial_cmp(&row[*a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(b))
            });
            order.truncate(SELECTOR_TOP_K);
            Some(order)
        };
        let mut checked = 0;
        for seed in 0..400u64 {
            let width = [16, 17, 31, 64, 512][(seed % 5) as usize];
            let spread = 1 + seed % 9;
            let row: Vec<f32> = (0..width)
                .map(|at| match pseudo(seed, at) % 41 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => -0.0,
                    4 => 0.0,
                    // the best last: a rising row
                    5 if seed % 7 == 0 => at as f32,
                    word => (word % spread) as f32 - 2.0,
                })
                .collect();
            let expected = sorted(&row);
            let kept = row_top(&row).map(|top| top.to_vec());
            assert_eq!(kept, expected, "seed {seed}");
            checked += usize::from(expected.is_some());
        }
        assert!(
            checked > 200,
            "too few rows held sixteen; the test proves less"
        );
        // a rising row keeps its last sixteen, the largest first
        let rising: Vec<f32> = (0..512).map(|at| at as f32).collect();
        assert_eq!(
            row_top(&rising).map(|top| top.to_vec()),
            Some((496..512).rev().collect())
        );
        // equal values keep their order of position
        assert_eq!(
            row_top(&[1.0; 40]).map(|top| top.to_vec()),
            Some((0..16).collect())
        );
    }

    /// **The walk's scores are the bits one candidate after another gives** (L11): the walk that
    /// reads every candidate's row first and sums a row's sixteen side by side chooses what the
    /// sequential walk chose, over tables whose small integer codes make many scores equal (the
    /// first candidate must win) and over random tables.
    ///
    /// **Mutation caught:** a sum started from another value, its terms added in another order, a
    /// later equal score winning, or a predecessor taken from another row of the path.
    #[test]
    fn the_walk_chooses_what_the_sequential_walk_chooses() {
        let sequential = |anchors: &[u32],
                          want: usize,
                          rank: usize,
                          (indices, values): (&[u32], &[f32]),
                          hidden: &[f32],
                          (predecessor, successor): (&[u8], &[u8])| {
            let code = |table: &[u8], token: u32, r: usize| {
                let at = 2 * (token as usize * rank + r);
                f32::from_bits(u32::from(u16::from_le_bytes([table[at], table[at + 1]])) << 16)
            };
            let mut paths = Vec::new();
            for (slot, anchor) in anchors.iter().enumerate() {
                let mut previous = *anchor;
                let mut path = Vec::new();
                for proposal in 0..want {
                    let row = slot * want + proposal;
                    let h = &hidden[row * rank..(row + 1) * rank];
                    let weighted: Vec<f32> = (0..rank)
                        .map(|r| code(predecessor, previous, r) * h[r])
                        .collect();
                    let mut best: Option<(f32, u32)> = None;
                    for k in 0..SELECTOR_TOP_K {
                        let candidate = indices[row * SELECTOR_TOP_K + k];
                        let mut pairwise = 0.0_f32;
                        for (r, weight) in weighted.iter().enumerate() {
                            pairwise += weight * code(successor, candidate, r);
                        }
                        let score = values[row * SELECTOR_TOP_K + k] + pairwise;
                        if best.is_none_or(|(top, _)| score > top) {
                            best = Some((score, candidate));
                        }
                    }
                    if let Some((_, chosen)) = best {
                        path.push(chosen);
                        previous = chosen;
                    }
                }
                paths.push(path);
            }
            paths
        };
        let bf16 = |value: f32| (value.to_bits() >> 16) as u16;
        let bytes = |table: &[u16]| -> Vec<u8> {
            table.iter().flat_map(|word| word.to_le_bytes()).collect()
        };
        for seed in 0..60u64 {
            let (vocabulary, rank, want) = (97_usize, [1, 8, 33, 256][(seed % 4) as usize], 7);
            let anchors: Vec<u32> = (0..1 + seed % 4)
                .map(|at| (pseudo(seed, 9_000 + at as usize) % vocabulary as u64) as u32)
                .collect();
            let integers = seed % 2 == 0;
            let value = |at: usize, salt: u64| {
                let word = pseudo(seed + salt, at);
                if integers {
                    (word % 3) as f32 - 1.0
                } else {
                    (word % 20_001) as f32 / 1_000.0 - 10.0
                }
            };
            let predecessor: Vec<u16> = (0..vocabulary * rank)
                .map(|at| bf16(value(at, 1)))
                .collect();
            let successor: Vec<u16> = (0..vocabulary * rank)
                .map(|at| bf16(value(at, 2)))
                .collect();
            let rows = anchors.len() * want;
            let hidden: Vec<f32> = (0..rows * rank).map(|at| value(at, 3)).collect();
            let values: Vec<f32> = (0..rows * SELECTOR_TOP_K).map(|at| value(at, 4)).collect();
            let indices: Vec<u32> = (0..rows * SELECTOR_TOP_K)
                .map(|at| (pseudo(seed + 5, at) % vocabulary as u64) as u32)
                .collect();
            let tables = (bytes(&predecessor), bytes(&successor));
            let (predecessor, successor) = (&tables.0[..], &tables.1[..]);
            assert_eq!(
                walk_paths(
                    &anchors,
                    want,
                    rank,
                    (&indices, &values),
                    &hidden,
                    (predecessor, successor)
                ),
                sequential(
                    &anchors,
                    want,
                    rank,
                    (&indices, &values),
                    &hidden,
                    (predecessor, successor)
                ),
                "seed {seed}"
            );
        }
    }

    /// **A row's sixteen scores are the bits of sixteen sums made one after another** (L11): each
    /// candidate's terms added in rank order from `0.0`, then its logit, over ranks that make the
    /// order of the additions show in the rounding.
    ///
    /// **Mutation caught:** the terms of a sum added in another order, a sum started from another
    /// value, or the logit added first.
    #[test]
    fn a_rows_scores_are_the_sequential_sums_bits() {
        let mut moved = 0;
        for seed in 0..200u64 {
            let rank = [1, 3, 64, 256][(seed % 4) as usize];
            let value = |at: usize, salt: u64| {
                let word = pseudo(seed + salt, at);
                ((word % 2_000_001) as f32 / 1_000.0 - 1_000.0)
                    * if word.is_multiple_of(5) { 1e-4 } else { 1.0 }
            };
            let weighted: Vec<f32> = (0..rank).map(|at| value(at, 1)).collect();
            let codes: Vec<f32> = (0..rank * SELECTOR_TOP_K).map(|at| value(at, 2)).collect();
            let values: Vec<f32> = (0..SELECTOR_TOP_K).map(|at| value(at, 3)).collect();
            let scores = candidate_scores(&weighted, &codes, &values);
            for k in 0..SELECTOR_TOP_K {
                let mut pairwise = 0.0_f32;
                let mut backward = 0.0_f32;
                for r in 0..rank {
                    pairwise += weighted[r] * codes[r * SELECTOR_TOP_K + k];
                    let back = rank - 1 - r;
                    backward += weighted[back] * codes[back * SELECTOR_TOP_K + k];
                }
                assert_eq!(
                    scores[k].to_bits(),
                    (values[k] + pairwise).to_bits(),
                    "seed {seed} candidate {k}"
                );
                moved += usize::from((values[k] + backward).to_bits() != scores[k].to_bits());
            }
        }
        assert!(
            moved > 100,
            "the order of the additions never showed; the test proves less"
        );
    }

    /// A row with fewer than sixteen candidates the pass could take is refused, as the card's
    /// answer past the row was.
    #[test]
    fn a_row_of_fewer_than_sixteen_candidates_is_refused() {
        let mut values = vec![f32::NAN; 2 * SELECTOR_TOP_K];
        for value in values.iter_mut().take(SELECTOR_TOP_K - 1) {
            *value = 1.0;
        }
        values[SELECTOR_TOP_K] = f32::INFINITY;
        let local = vec![0; values.len()];
        assert!(merge_slices(&values, &local, values.len(), 64).is_none());
        values[SELECTOR_TOP_K + 1] = 2.0;
        assert!(merge_slices(&values, &local, values.len(), 64).is_some());
    }
}

#[cfg(test)]
mod early_projection_tests {
    use super::*;

    /// **The runs cover every row once, in whole 128-row tiles, the first the longest**, and a
    /// plane of fewer tiles than runs, or of a ragged length, is one run (S28).
    #[test]
    fn an_early_products_runs_cover_its_rows_in_whole_tiles() {
        for rows in [5_120usize, 1_024, 384, 4_096 + 128] {
            let runs = early_runs(rows);
            assert_eq!(runs.len(), EARLY_PROJECTION_RUNS);
            let mut next = 0;
            for (first, count) in &runs {
                assert_eq!(*first, next);
                assert!(count.is_multiple_of(128) && *count > 0);
                next += count;
            }
            assert_eq!(next, rows);
            assert!(runs.windows(2).all(|pair| pair[0].1 >= pair[1].1));
        }
        assert_eq!(early_runs(256), vec![(0, 256)]);
        assert_eq!(early_runs(5_000), vec![(0, 5_000)]);
    }
}

#[cfg(test)]
mod pass_over_tests {
    //! **Passing a prompt's early passes over leaves the window following every pass leaves**
    //! (ABI 48). A host model of a seat's window, run by the drafters' own rules — `window_base`
    //! (both drafters' `place`), `run_spans` and `passes_over` — once following every chunk of a
    //! prompt (each slide copying the kept rows to the front, each run written at its physical
    //! position) and once passing over every chunk `passes_over` names (the base moved, nothing
    //! copied or written). A slot holds the logical position whose keys it carries, so two windows
    //! are equal exactly when every slot the seat holds names the same position; the keys of a
    //! position are a function of that position's captured rows alone (a row's bits are the same in
    //! any pass), so equal slots are equal bytes.
    use super::{
        AppendRun, KEPT_POSITIONS, RING_POSITIONS, carried_positions, passes_over, run_spans,
        window_base,
    };
    use tenta_execution_artifact::{DSPINE_KEPT_POSITIONS, DSPINE_RING_POSITIONS};

    /// One seat's window: its base, the positions it holds, the slots, and the first position a
    /// followed pass wrote.
    struct Window {
        capacity: usize,
        kept: usize,
        base: usize,
        held: usize,
        real: usize,
        slots: Vec<Option<usize>>,
    }

    impl Window {
        fn starting_at(capacity: usize, kept: usize, position: usize) -> Self {
            Self {
                capacity,
                kept,
                base: position,
                held: position,
                real: position,
                slots: vec![None; capacity],
            }
        }

        /// One prompt pass of `runs` of this seat, followed or passed over.
        fn pass(&mut self, runs: &[AppendRun], follow: bool) {
            for (_, first, end) in run_spans(runs) {
                let moved = window_base(self.base, first, end, self.capacity, self.kept)
                    .expect("a write the window takes");
                if moved != self.base && follow {
                    let (shift, kept) = (moved - self.base, first - moved);
                    let moving: Vec<Option<usize>> = self.slots[shift..shift + kept].to_vec();
                    self.slots[..kept].copy_from_slice(&moving);
                }
                self.base = moved;
            }
            for run in runs {
                assert_eq!(self.held, run.first, "a prompt continues its context");
                if follow {
                    for position in run.first..run.first + run.length {
                        self.slots[position - self.base] = Some(position);
                    }
                } else {
                    self.real = self.real.max(run.first + run.length);
                }
                self.held = run.first + run.length;
            }
        }

        /// The slots the seat holds, `base .. held`.
        fn held_slots(&self) -> &[Option<usize>] {
            &self.slots[..self.held - self.base]
        }
    }

    /// The chunks of a prompt of `prompt_end` positions from `start`, `chunk` wide, its last one
    /// shorter.
    fn chunks(start: usize, prompt_end: usize, chunk: usize) -> Vec<AppendRun> {
        (start..prompt_end)
            .step_by(chunk)
            .map(|first| AppendRun {
                seat: 3,
                first,
                row: 0,
                length: chunk.min(prompt_end - first),
            })
            .collect()
    }

    /// **The window a prompt's end leaves is the same, slot for slot, whether its early passes were
    /// followed or passed over**, for DFlash's ring (one card, and the wider ring of a wide pass) and
    /// DSpine's, chunks of 16 to 2,048 rows, prompts from one chunk to past 64K, from position zero
    /// and from an attached prefix; and every slot it holds names its own position. A draft after the
    /// prompt reads only this window, so it proposes the same tokens.
    ///
    /// **Mutation.** Let `passes_over` pass a run that ends inside `capacity` of the prompt's end
    /// (`reach < prompt_end + chunk`), or skip the base move of a passed run: a slot differs.
    #[test]
    fn a_prompts_end_holds_the_window_following_every_pass_holds() {
        let rings = [
            (RING_POSITIONS, KEPT_POSITIONS),
            (super::ring_positions(2048), KEPT_POSITIONS),
            (DSPINE_RING_POSITIONS, DSPINE_KEPT_POSITIONS),
        ];
        for (capacity, kept) in rings {
            for chunk in [16, 256, 512, 1000, 1024, 2048] {
                if kept + chunk > capacity {
                    continue;
                }
                for start in [0, 300, 4096] {
                    for length in [1, 255, 4095, 4096, 4097, 8192, 8200, 12_289, 32_768, 65_543] {
                        let prompt_end = start + length;
                        let runs = chunks(start, prompt_end, chunk);
                        let mut followed = Window::starting_at(capacity, kept, start);
                        let mut skipping = Window::starting_at(capacity, kept, start);
                        let mut passed = 0_usize;
                        for run in &runs {
                            followed.pass(std::slice::from_ref(run), true);
                            let over = passes_over(run.first, run.length, prompt_end, capacity);
                            passed += usize::from(over);
                            skipping.pass(std::slice::from_ref(run), !over);
                        }
                        // the one card's ring at a 1,024-row chunk: every chunk ending a ring before
                        // the prompt's end, 65,543 - 4,096 = 61,447, is passed over
                        if (capacity, chunk, start, length) == (RING_POSITIONS, 1024, 0, 65_543) {
                            assert_eq!(passed, 60, "the chunks a 64K prompt passes over");
                        }
                        let case =
                            format!("ring {capacity} chunk {chunk} from {start} to {prompt_end}");
                        assert_eq!(followed.base, skipping.base, "{case}: base");
                        assert_eq!(followed.held, skipping.held, "{case}: held");
                        assert_eq!(
                            followed.held_slots(),
                            skipping.held_slots(),
                            "{case}: slots"
                        );
                        assert!(
                            skipping
                                .held_slots()
                                .iter()
                                .enumerate()
                                .all(|(at, slot)| *slot == Some(skipping.base + at)),
                            "{case}: every slot holds its own position"
                        );
                        assert!(
                            skipping.real <= skipping.base,
                            "{case}: nothing passed is held"
                        );
                    }
                }
            }
        }
    }

    /// **A snapshot inside a prompt carries only positions a followed pass wrote**: the rule
    /// `ring_snapshot_positions` keeps (`carried_positions` cut at `positions - real`) names, at every
    /// chunk boundary of a prompt whose early chunks were passed over, slots that all hold their own
    /// position; a boundary within the snapshot's reach of the last passed run carries fewer (or
    /// none: the restored seat starts its context there, which costs acceptance, never an answer).
    ///
    /// **Mutation.** Drop the cut at `real`: a snapshot near the boundary carries slots of passed
    /// positions.
    #[test]
    fn a_snapshot_inside_a_passed_over_prompt_carries_only_written_positions() {
        for chunk in [256, 1024] {
            let prompt_end = 16_384;
            let mut window = Window::starting_at(RING_POSITIONS, KEPT_POSITIONS, 0);
            let mut short = 0;
            for run in chunks(0, prompt_end, chunk) {
                let over = passes_over(run.first, run.length, prompt_end, RING_POSITIONS);
                window.pass(std::slice::from_ref(&run), !over);
                let at = window.held;
                let carried = carried_positions(Some(at), window.base, at)
                    .min(at.saturating_sub(window.real));
                short += usize::from(carried < super::RING_SNAPSHOT_POSITIONS.min(at));
                let first = at - carried - window.base;
                assert!(
                    window.slots[first..first + carried]
                        .iter()
                        .enumerate()
                        .all(|(index, slot)| *slot == Some(at - carried + index)),
                    "chunk {chunk} at {at}: a carried slot of a passed position"
                );
            }
            assert!(short > 0, "chunk {chunk}: some boundary carries less");
        }
    }
}

#[cfg(test)]
mod greedy_choice_tests {
    use super::greedy_choice;

    /// **A NaN score never wins the greedy walk** (the review of cbf15f7a4): a first NaN is passed over for the largest
    /// number, a tie keeps the first, and a row of no number chooses nothing.
    ///
    /// **Mutation caught:** the NaN check dropped (a first NaN becomes the best, as `score > NaN` is false for every
    /// later candidate).
    #[test]
    fn a_nan_score_never_wins() {
        let candidates = [7, 8, 9, 10];
        assert_eq!(
            greedy_choice(&candidates, &[f32::NAN, 1.0, 3.0, 3.0]),
            Some(9)
        );
        assert_eq!(
            greedy_choice(&candidates, &[2.0, f32::NAN, -1.0, 0.5]),
            Some(7)
        );
        assert_eq!(greedy_choice(&candidates, &[f32::NAN; 4]), None);
    }
}
