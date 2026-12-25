// =============================================================================
// File: tensor.rs
// Description: Tensor-parallel passes of the hybrid engine across a group of cards (ADR-0048,
//              option B; ADR-0049 slice S24-6): the feed-forward, the recurrence and the head of
//              every layer split between the cards, the partial sums added by the rank tree.
// Example: let peer = engine.tensor_prepare(0, &cards)?;
// =============================================================================

//! **What a card holds** (ADR-0049 decision 6, slice S24-4): its shards of the split tensors —
//! its rows of each feed-forward's gate and up projections and its steps of the down projection,
//! its heads' rows and steps of a split recurrence, its heads' rows of a split attention — and every
//! replicated tensor whole, by `tenta_tensor_parallel::residency` ([`shard_window`]). Its shards are
//! runs of its own arena, packed: the contraction shards are the planes their products read, with
//! no copy. Every card runs the same embedding, norms, attention output projection and head on the
//! same bits. What is split between the `N` cards of a group:
//!
//! - **The feed-forward of every layer**: each card computes its share of the gate and up rows
//!   (ADR-0049 rule 1, units of `lcm(tile, 256)` rows), the gated activation over that share, and
//!   the down projection over the contraction that is that share; the partial sums are exchanged
//!   card to card behind barrier-AND signals and added on every card ([`TensorStep::all_reduce`]).
//! - **The recurrence, by value heads** (ADR-0048 addendum): each card walks its share of the value
//!   heads (units of heads whose columns are whole 256-column steps) over its own share of the
//!   state. It computes every head's query and key rows, the value and output-gate rows of its own
//!   heads, the convolution over the whole row (cheap, and it keeps the windows whole), the delta
//!   rule over its heads, and the output projection over its heads' columns of the contraction;
//!   that partial is all-reduced exactly as a feed-forward's is. A recurrence whose units cannot give
//!   every card one (more cards than units) or whose planes do not cut stays whole on every card.
//! - **The head, by rows** (whole tiles of its product): each card computes its share of a row of
//!   logits and writes it into every card's buffer of whole rows ([`HeadHalf`]).
//! - **Attention, by key heads** (TF-P02-095 S13 for the pair; ADR-0049 slice S24-7 for every
//!   group): each card its floor share of the key heads (`1, 1, 2` of Qwen 3.8's four over three
//!   cards) and the query heads that read them, projecting, turning, caching and attending them
//!   alone with the six- or twelve-head programs. A pair gathers the attended rows whole on both
//!   cards and projects them whole, as it always did; a larger group projects each card's heads'
//!   columns of the output projection into a partial the rank tree adds, one more exchange a layer.
//!   A group of more cards than key heads keeps every attention layer whole on every card: that is
//!   the key-head × sequence-slice grid's (slice S24-8).
//!
//! **The sum** (ADR-0049 rule 2): a pair adds `residual + (partial + received)`, exact in both
//! directions since two operands commute, as it always did — folded into the normalization that
//! reads the stream next, its partial mirrored into the other card by the product that writes it,
//! and compressed to E4M3 in the lossy decode mode (S19). A group of more than two cards copies its
//! partial into every peer's slot for its rank and adds the `N` partials by the balanced rank tree
//! over the rank indices (`partition::rank_tree_adds`): `N − 2` two-operand adds into the tree's
//! scratch, then the root's two operands added to the stream as the pair adds its two, `residual +
//! (left + right)` — the same dispatches in the same order on every card, each card's own partial
//! at its own rank's leaf, so every card holds the same residual. **The canonical depth** (ADR-0049
//! owner ruling O1, slice S24-3): every MXFP4 contraction share is cut into the canonical leaves it
//! holds (`product::canonical_word`), so a group of four or eight repeats one card's tree and
//! answers one card's bits for those sums; any other count answers bits of its own, reproducible on
//! its topology.
//!
//! **One-shot or two-shot past a pair** (ADR-0049 decision 5, slice S24-9): the group runs the
//! algorithm the host chose for the pass's width from the startup measurement
//! (`tenta_tensor_parallel::exchange::ExchangeChoice`). Two-shot cuts the partial into whole blocks
//! of sixteen values (`exchange::two_shot_slices`), sends slice `s` to card `s`, which sums its slice
//! of every card's partial by the same rank tree and gathers it back behind a second signal
//! ([`TensorStep::two_shot_reduce`]); every value is summed by the same adds as one-shot's, so the
//! two answer the same bits. **The E4M3 exchange past a pair**: in the lossy decode mode's second
//! level, where the plan's exchange row names the group's size or a developer variable set it, the
//! sixteen-token product writes its codes into the partial, and every card decodes every card's
//! codes, its own included, before the rank tree (one-shot), or each owner decodes its slice of
//! every card's (two-shot). A row for any number of cards keeps a group past a pair `f32`.
//!
//! One exchange a layer for the feed-forward, one more for a recurrent layer's mixer and for a split
//! attention layer's gather (a pair) or output projection (a larger group). A card holds the
//! recurrent state of the heads it walks alone (TF-P02-099, [`cut_state_heads`]), so every pass of
//! a tensor-parallel model walks the same share, a prompt chunk's included.
//!
//! Passes up to a chunk of a prompt wide (256 rows).

use super::*;
use crate::kernels::group::frame::{leaf_form, pack_bf16, tree_add, tree_forms};
use crate::kernels::group::{
    Compressed, ExchangeMap, FLAGS_RAISE, FLAGS_WAIT, FlagBlock, FlagRoad, Gate, GroupCards,
    MAX_GROUP_CARDS, ReceiveSlots, SIGNAL_KIND_USER, SIGNAL_STRIDE, TensorMeeting, TensorPeer,
    TensorRank, TwoShot, admit_cards, keep_mapped, other_cards, pass_word, signal_bank,
    slot_parity, tree_addresses,
};
use crate::kernels::remote::{LOGITS_REGION, RemoteCuts, RemoteSide};
use crate::kernels::split::{BLOCK_COLUMNS, row_run, row_run_row_major, shard_tensor, tile_rows};
use crate::kernels::stage::{copy, copy_list};
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::Arc;
use tenta_tensor_parallel::exchange::ExchangeChoice;
use tenta_tensor_parallel::partition::{ExchangeAlgorithm, TreeAdd, rank_tree_adds};
use tenta_tensor_parallel::residency::{
    RecurrenceFacts, ShapeFacts, ShardAttention, ShardEngine, ShardLayer, ShardMixer, ShardModel,
};

/// The widest pass that runs tensor-parallel at the default chunk: a chunk of a prompt.
const MAX_TENSOR_WIDTH: usize = 256;

/// **The widest pass that runs tensor-parallel**: a chunk of a prompt as the model's plan cuts it
/// (TF-P02-095 S17; ABI 22), never narrower than [`MAX_TENSOR_WIDTH`], which the drafter's use of
/// the exchange is checked against.
const fn max_tensor_width(chunk: usize) -> usize {
    if chunk > MAX_TENSOR_WIDTH {
        chunk
    } else {
        MAX_TENSOR_WIDTH
    }
}
/// Rows of the head's logits one split pass answers at most (a tile of a product over the head is
/// as wide as the pass): thirty-two since S20 (an eight-client verify pass of thirty-two rows
/// computed the whole BF16 head on both cards, 4.4 ms a card, instead of a half each), sixty-four
/// since TF-P02-101 ([`HEAD_SPLIT_ROWS`]). A split draft's head tile stays thirty-two rows
/// (`HEAD_SPLIT_TILE`): an eight-seat draft's head is not split.
const HEAD_SPLIT_SELECTED: usize = 64;
const HEAD_SPLIT_TILE: usize = 32;
/// **Rows of the head's logits a pass's split head answers at most, and the rows of the buffer of
/// whole rows each card holds for them** (TF-P02-101): sixty-four, so a batched step or a verify
/// pass of 33 to 64 rows computes half the head a card instead of the whole head on both — 4.5 ms
/// of a 40-row step against 2.3 a card on the pair. The buffer is 32 MB more a card, in the rank's
/// exchange charge ([`exchange_device_bytes`]). A split draft keeps its
/// head tile of [`HEAD_SPLIT_TILE`] rows inside the same buffer.
const HEAD_SPLIT_ROWS: usize = 64;
/// **One exchange buffer of a rank** (its partial, each receive slot, each intermediate sum of the
/// rank tree): the widest tensor-parallel pass of `chunk` rows ([`max_tensor_width`]) of a
/// `hidden`-wide row in `f32`, for a group whose widest pass is `widest` rows ([`group_width`]; a chunk's rows are
/// read as [`max_tensor_width`] reads them).
pub(crate) const fn exchange_slot_bytes(widest: usize, hidden: usize) -> u64 {
    (max_tensor_width(widest) * hidden * 4) as u64
}

/// **The widest pass a rank of a group runs tensor-parallel**: a routed stream's rank runs its engine's own pass
/// (`stream_pass`, `schedule::pass_tokens`: the packed pass of several seats' whole chunks and a lone prompt's joined
/// words, `PACKED_PROMPT_ROWS` halved with the card), which its stream and routed buffers are already cut for, so its
/// exchange slots and slot of zeros are cut that wide too; every other engine a chunk of a prompt
/// ([`max_tensor_width`]). At a 256-row pass a rank of Qwen4-35B-A3B read every expert's share again for about eight
/// rows an expert, and the pair ran slower than one card's joined and packed passes
/// (`evidence/TF-P02-140/amd-qwen4-pair-wide-passes-20261213.md`).
pub(crate) const fn group_width(chunk: usize, stream_pass: Option<usize>) -> usize {
    match stream_pass {
        Some(pass) if pass > max_tensor_width(chunk) => pass,
        _ => max_tensor_width(chunk),
    }
}

/// **The buffer of whole logits rows a card of a split head holds** ([`HEAD_SPLIT_ROWS`] rows of
/// `vocabulary` in `f32`).
pub(crate) const fn head_logits_bytes(vocabulary: usize) -> u64 {
    (HEAD_SPLIT_ROWS * vocabulary * 4) as u64
}

/// **What a rank of an in-process tensor group of `ranks` cards holds on its card for the hybrid
/// engine's exchange** (the memory contract's C1, ABI 51 `exchange_bytes`), as `tensor_prepare` cuts
/// it, each buffer in whole `granule`s as the driver charges it: its partial, two receive slots a
/// sender ([`crate::kernels::group::ReceiveSlots`]), the rank tree's `ranks − 2` intermediate sums
/// (one allocation), all [`exchange_slot_bytes`] wide, and the split head's buffer of whole logits
/// rows ([`head_logits_bytes`]) where `splits_head` ([`head_splits`]): a head that does not split (an
/// MXFP4 one, or an interleaved `Q8_0` one) leaves it unallocated. A caller that cannot read the head
/// passes `true`, an upper bound of [`head_logits_bytes`]; the signal banks are host memory and a sender whose peer mapping is
/// refused gets host slots, so neither is the card's. It replaced the fixed
/// `residency::PAIR_EXCHANGE_BYTES` (256 MiB, "with room to spare") for this engine: the 27B's pair
/// holds 189,399,040 bytes (2026-11-16, `--diagnostics memory-trace`).
pub(crate) fn exchange_device_bytes(
    widest: usize,
    hidden: usize,
    vocabulary: usize,
    ranks: usize,
    granule: u64,
    splits_head: bool,
) -> u64 {
    let charged = |bytes: u64| bytes.next_multiple_of(granule.max(1));
    let slot = charged(exchange_slot_bytes(widest, hidden));
    let senders = ranks.saturating_sub(1) as u64;
    let tree = match ranks {
        0..=2 => 0,
        _ => charged(exchange_slot_bytes(widest, hidden) * (ranks as u64 - 2)),
    };
    slot.saturating_mul(1 + 2 * senders)
        .saturating_add(tree)
        .saturating_add(if splits_head {
            charged(head_logits_bytes(vocabulary))
        } else {
            0
        })
}

/// **Whether a group of `ranks` splits the head `head` by its rows** (ADR-0049 rule 1 over the head's tiles): a tiled
/// `Q4_K`, `Q6_K`, `Q8_0`, BF16 or FP8 plane (Qwen4-35B-A3B's head is a `Q8_0` one, its file's row-major rows re-laid in
/// groups of 32 at the load: its steps carry their scales, so a run of whole groups is a plane of its own,
/// `rows_share`), of every row of the vocabulary whose shares are whole tiles on every rank. The cut and the placement's price of the logits rows' buffer ([`exchange_device_bytes`]) read
/// this one rule. Unsplit, the Qwen4 pair's rank 0 read the whole 540 MB `Q8_0` head alone after the last exchange,
/// 1.34 ms of a 9.3 ms decode round while its peer waited (`evidence/TF-P02-140/amd-qwen4-pair-head-split-20261213.md`).
pub(crate) fn head_splits(head: &Plane, vocabulary: usize, ranks: usize) -> bool {
    head.rows == vocabulary
        && head.group_shift != 0
        // a row of the head depends on its own weights alone, BF16's included
        && matches!(head.kind, Kind::Q4 | Kind::Q6 | Kind::Q8 | Kind::Bf16 | Kind::Fp8)
        // every rank cuts its share whole, or no rank splits the head: decided before anything
        // is allocated, the same on every card
        && (0..ranks).all(|rank| {
            TensorRank::new(rank, ranks)
                .and_then(|other| head_share(head, other))
                .and_then(|rows| rows_share(head, rows))
                .is_ok()
        })
}

/// Bytes of one copy workgroup.
const GRAIN: usize = COPY_QUADS_PER_WORKGROUP * COPY_QUAD_BYTES;

/// One layer's feed-forward shards on this card. The gate and up halves are runs of the arena (their
/// offsets are the arena's, read from the layer's base); the down half is a plane of its own whose
/// `offset` is the address of its bytes, read from a base of zero.
#[derive(Clone, Copy, Debug)]
pub(super) struct FfnShard {
    gate: Plane,
    up: Plane,
    down: Plane,
    /// The canonical pieces of `down`'s share of the contraction (ADR-0049 S24-3,
    /// `product::canonical_word`).
    down_cut: u64,
    /// **A routed layer's share** (ADR-0049 amendment of 2026-12-07): the route of the whole layer
    /// over this card's width of every expert, `gate`, `up` and `down` its expert tensors (one share
    /// plane each, the planes `*_plane_bytes` apart); `None` for a dense feed-forward.
    routed: Option<tenta_schedule::mixed::RoutedLayer>,
    /// **A routed stream's shared expert share** (ADR-0068 beside ADR-0049): this card's rows of its gate and up
    /// planes and the same steps of its down plane's contraction (`ShardModel::shared_rows`), its gated output a
    /// partial the layer's one exchange sums with the routed experts'; `None` for a layer with no shared expert.
    pub(super) shared: Option<[Plane; 3]>,
}

/// **One run of this card's value heads that the delta rule walks in a single dispatch.**
///
/// The program finds a head's key head as the head's index modulo the key heads it is told of, so a
/// run is a stretch of value heads whose key heads follow one another from the first: a run that
/// starts part-way through the key heads (`key_shift` of them in) is told of the key heads that are
/// left and has its key and query pointers moved by the shift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HeadRun {
    /// The run's first value head, counted over the whole model.
    pub(super) first: usize,
    pub(super) heads: usize,
    /// Key heads the run's pointers are moved past.
    pub(super) key_shift: usize,
    /// The key-head count the dispatch is told.
    pub(super) key_heads: usize,
}

/// **The value heads this card owns** (ADR-0048 addendum). The recurrence's heads are independent
/// of one another, so each card walks half of them over its own half of the state; the key and the
/// query of every head are shared by the value heads that tile over them, and every card computes
/// all of those. What a card does not own it never reads, and since TF-P02-099 it holds no state
/// of those heads at all (`state_first`), which is why every pass of a tensor-parallel model walks
/// the same half.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HeadSplit {
    /// This card's first value head.
    pub(super) first: usize,
    pub(super) heads: usize,
    pub(super) runs: Vec<HeadRun>,
    /// **The first value head the card's state buffer holds** (TF-P02-099): this card's own first
    /// head where its cut held the state of its heads alone ([`ScheduleEngine::state_heads`]), so a
    /// run's state is at its head less this one; zero where the card holds every head's state.
    pub(super) state_first: usize,
}

impl HeadSplit {
    /// **Rank `rank`'s share of `ranks` cards**, or `None` when the heads do not split into units
    /// whose output columns are whole contraction steps, or give some card none: ADR-0049 rule 1
    /// over those units (`tenta_tensor_parallel::partition::recurrence_shares`), with the runs the
    /// delta rule walks. For a pair it is the halves the pair always walked, and an odd unit count
    /// keeps the recurrence whole as it always did (`pair_runs_today`).
    pub(super) fn of(rank: usize, ranks: usize, recurrence: &RecurrenceShape) -> Option<Self> {
        let shares = tenta_tensor_parallel::partition::recurrence_shares(
            recurrence.value_heads,
            recurrence.key_heads,
            recurrence.state,
            ranks,
        )
        .ok()?;
        let heads: Vec<Range<usize>> = shares.iter().map(|share| share.heads.clone()).collect();
        if !tenta_tensor_parallel::partition::pair_runs_today(&heads) {
            return None;
        }
        let share = shares.into_iter().nth(rank)?;
        Some(Self {
            first: share.heads.start,
            heads: share.heads.len(),
            state_first: 0,
            runs: share
                .runs
                .into_iter()
                .map(|run| HeadRun {
                    first: run.first,
                    heads: run.heads,
                    key_shift: run.key_shift,
                    key_heads: run.key_heads,
                })
                .collect(),
        })
    }

    /// The contraction steps of the output projection this card's heads' columns are.
    pub(super) fn steps(&self, state: usize) -> Range<usize> {
        self.first * state / BLOCK_COLUMNS..(self.first + self.heads) * state / BLOCK_COLUMNS
    }

    /// Elements of one token's recurrent output this card produces.
    pub(super) const fn width(&self, state: usize) -> usize {
        self.heads * state
    }
}

/// One recurrent layer's shards on this card: the rows of the projections it needs, and its half of
/// the output projection's contraction. The row runs are runs of the arena (their offsets are the
/// arena's, read from the layer's base); the output half is a plane of its own whose `offset` is the
/// address of its bytes, read from a base of zero.
#[derive(Clone, Copy, Debug)]
pub(super) struct MixerShard {
    /// The query and key rows, every head's: both cards need all of them.
    pub(super) qk: Plane,
    /// The value rows of this card's heads.
    pub(super) value: Plane,
    /// The output gate's rows of this card's heads.
    pub(super) gate: Plane,
    /// The output projection over this card's heads' columns.
    pub(super) out: Plane,
    /// Its canonical pieces (ADR-0049 S24-3, `product::canonical_word`).
    pub(super) out_cut: u64,
}

/// **One full-attention layer's shards on this card, when attention is split by key heads**
/// (TF-P02-095 S13; ADR-0049 slice S24-7 for every group): the query rows (each head beside its
/// gate) of this card's query heads and the key and value rows of the key heads they read, all
/// runs of the arena. Each card attends its heads over its own share of the cache. A pair gathers
/// the attended rows whole on both cards before the output projection, which then runs on both as
/// on one card; a larger group projects each card's heads' columns of the output projection
/// (`output`, its steps packed as a down projection's are) into a partial the rank tree adds.
#[derive(Clone, Copy, Debug)]
pub(super) struct AttentionShard {
    pub(super) query: Plane,
    pub(super) key: Plane,
    pub(super) value: Plane,
    /// The output projection over this card's heads' columns, past a pair.
    pub(super) output: Option<Plane>,
    /// Its canonical pieces (ADR-0049 S24-3, `product::canonical_word`), zero for none.
    pub(super) output_cut: u64,
    /// **The query and gate rows of the heads a grid card projects** (ADR-0049 S24-8): a run of
    /// `query`'s, projected beside it so the gate its merged rows pass through is compact over
    /// those heads alone. `None` without a grid.
    pub(super) gate: Option<Plane>,
    /// The heads these rows are.
    pub(super) heads: SplitHeads,
}

/// **The attention heads a card of a split attention holds**: its first query head, its query
/// heads and the key heads they read (ADR-0049 rule 1 over the key heads, slice S24-7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SplitHeads {
    pub(super) first_query: usize,
    pub(super) query: usize,
    pub(super) key: usize,
    /// **The heads this card projects** (its first and how many): the heads it attends, or on a
    /// grid (ADR-0049 S24-8) its slice's share of its key-head group's, whose slices' records it
    /// merges.
    pub(super) first_output: usize,
    pub(super) output: usize,
    /// Its sequence slice and its key-head group's slices (zero and one without a grid).
    pub(super) slice: usize,
    pub(super) slices: usize,
}

impl SplitHeads {
    /// Whether these heads are a grid's slice (ADR-0049 S24-8).
    pub(super) const fn sliced(&self) -> bool {
        self.slices > 1
    }
}

/// Exchanges a layer makes: the mixer's output projection and the feed-forward, and the gathered
/// token maxima of an FP8 down projection and an FP8 mixer output projection (TF-P02-139:
/// [`FFN_MAXIMA_EXCHANGE`], [`MIXER_MAXIMA_EXCHANGE`]).
const EXCHANGES: usize = 4;
/// **The exchange that gathers the token maxima of an FP8 down projection's input**, a layer's third
/// (TF-P02-139, owner decision of 2026-11-13: one token scale over the whole row).
const FFN_MAXIMA_EXCHANGE: usize = 2;
/// The same for an FP8 mixer output projection, a layer's fourth.
const MIXER_MAXIMA_EXCHANGE: usize = 3;
/// Handoff signals a split draft keeps in each card's bank (`DraftLink`): the drafter's tile, a
/// helper's share of the head, and four a layer of a split feed-forward (`dflash::SPLIT_SIGNALS`).
/// The count does not grow with the group: every card raises its own in its own bank, and the
/// drafter's scans wait on every helper's head signal (ADR-0049 slice S24-10). Past them, two a layer
/// of a DSpine drafter split over the group (`dflash::DSPINE_EXCHANGE_SIGNALS`, TF-P02-104 S4).
const DRAFT_SIGNALS: usize =
    crate::kernels::dflash::SPLIT_SIGNALS + crate::kernels::dflash::DSPINE_EXCHANGE_SIGNALS;
/// Where the first card keeps a split feed-forward's whole tile of the gated activation in its
/// second exchange buffer: past the head's tile, which a draft of thirty-two rows keeps under it.
const DRAFT_SILU_OFFSET: u64 = 1 << 20;

/// **Whether a split draft's rows fit the exchange buffers they move through** (review L3): the
/// head's tile of `head_rows` rows at the start of the second exchange buffer and under the
/// activation tile at [`DRAFT_SILU_OFFSET`]; with a split feed-forward of `mlp_rows` rows, that
/// tile after it, the input and output rows in the first buffer, and a drafter as wide as the
/// target, whose stride the first card's down projection writes at. A drafter of another shape
/// drafts alone rather than writing past a buffer.
pub(crate) fn draft_split_fits(
    target_hidden: usize,
    model_dim: usize,
    hidden_dim: usize,
    head_rows: usize,
    mlp_rows: Option<usize>,
) -> bool {
    let exchange = MAX_TENSOR_WIDTH * target_hidden * 4;
    let silu_at = DRAFT_SILU_OFFSET as usize;
    let tile = head_rows * model_dim * 2;
    let head = tile <= silu_at && tile <= exchange;
    let mlp = mlp_rows.is_none_or(|rows| {
        model_dim == target_hidden
            && silu_at + rows * hidden_dim * 2 <= exchange
            && rows * model_dim * 4 <= exchange
    });
    head && mlp
}

/// Whether every pass times its segments (`--diagnostics tp-segments`, TF-P02-095 S16): the
/// pass's first segment then waits on a host signal of this card's own, the host publishes the
/// whole pass, meets the other card, opens the gate and reads each handoff signal fall in turn, so
/// each segment's end is a host time both cards share. The answers are the ordinary ones; the pass
/// is slower by the time it takes to publish it before it starts.
pub(super) fn segment_trace() -> bool {
    crate::diagnostics::on(crate::diagnostics::Instrument::TpSegments)
}

/// The host time every segment trace counts from, so the two cards' lines share one clock.
fn trace_epoch() -> Instant {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// **What a draft split over a tensor-parallel group needs of this card** (TF-P02-095 S12 for a
/// pair; ADR-0049 slice S24-10 for any group).
///
/// The drafter lives on the group's last rank (`tenta_tensor_parallel::drafter::drafter_rank`).
/// Its body runs there, and the vocabulary head over its proposal rows — the larger half of a
/// draft's bytes — is split by the head's rows as a pass's head is ([`HeadHalf`]): the drafter
/// copies the proposal rows' activation tile into every other card's buffer and signals; each card
/// computes its share of every row of logits; every helper copies (or its product mirrors) its
/// share into the drafter's buffer of whole rows and signals; the drafter then scans the whole rows
/// as it always does. A row of the head depends on its own weights alone, so every logit, and every
/// proposal, is the one the drafter's card alone computes over the same head. A split feed-forward
/// runs between the drafter and rank zero alone (`drafter::feed_forward_helper`).
/// **Whether a helper takes its share of a split draft of `scanned` proposal rows over a tile of
/// `compact`** — the rule the drafter's card chose the split by: a DSpine draft (`walks`) up to
/// [`crate::kernels::dspine::DSPINE_SPLIT_ROWS`] rows, its tiles in its own slot; a DFlash draft up
/// to its link's tile of `link_rows`.
pub(super) const fn split_assist_admits(
    scanned: usize,
    compact: usize,
    link_rows: usize,
    walks: bool,
) -> bool {
    scanned <= compact
        && if walks {
            compact <= crate::kernels::dspine::DSPINE_SPLIT_ROWS
        } else {
            compact <= link_rows
        }
}

#[derive(Clone, Copy)]
pub(super) struct DraftLink {
    /// This card's rank, and the group's size.
    pub(super) rank: usize,
    pub(super) ranks: usize,
    /// This card's share of the head, its buffer of whole rows and every other card's.
    pub(super) head: HeadHalf,
    /// The rows a split draft carries at most: the head buffer's tile.
    pub(super) rows: usize,
    /// Where a helper reads the tile (its own buffer, the one the drafter writes); on the drafter,
    /// every helper's, in rank order ([`Self::tiles`]).
    pub(super) tile: u64,
    tiles: [u64; crate::kernels::dflash::SPLIT_HELPERS],
    /// By rank, the first of every card's draft signals, this card's own included: a signal a card
    /// raises is in its own bank, and the cards that wait on it read it there
    /// (`dflash::split_signal_kind`, `tenta_tensor_parallel::drafter::raisers`).
    banks: [u64; MAX_GROUP_CARDS],
    /// The buffers a split feed-forward moves its rows through, as this card names them: the
    /// drafter's and rank zero's; `None` on every other card, which helps with the head alone.
    pub(super) mlp: Option<crate::kernels::dflash::MlpSplit>,
}

/// **The signals one segment of a split draft waits on**, at most one a card of the widest group,
/// held inline (review L3); it reads as the slice of addresses a gate takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct DraftWaits {
    addresses: [u64; MAX_GROUP_CARDS],
    count: usize,
}

impl std::ops::Deref for DraftWaits {
    type Target = [u64];

    fn deref(&self) -> &[u64] {
        &self.addresses[..self.count]
    }
}

impl DraftLink {
    /// **This card's link of a split draft** from its group's addresses: this card's `(rank,
    /// ranks)`, its share of the head (every other card's buffer of whole rows known), by sender
    /// the slots on this card and by peer this card's slots on that peer (`ExchangeMap`'s
    /// `slot_from`, `slot_on`), and every card's first draft signal. Pure: the CPU test builds the
    /// real link from it (review L1). `None` when the shared rule gives this group no split draft.
    pub(super) fn of(
        (rank, ranks): (usize, usize),
        head: HeadHalf,
        (slot_from, slot_on): (&[[u64; 2]], &[[u64; 2]]),
        banks: [u64; MAX_GROUP_CARDS],
    ) -> Option<Self> {
        use tenta_tensor_parallel::drafter::{
            DraftRole, draft_role, drafter_rank, feed_forward_helper,
        };
        let drafter = drafter_rank(ranks).ok()?;
        let role = draft_role(rank, ranks).ok()?;
        let helper = feed_forward_helper(ranks).ok()??;
        if slot_from.len() < ranks || slot_on.len() < ranks {
            return None;
        }
        // A split feed-forward's buffers, between the drafter and its helper alone: the helper's
        // input tile in its first slot from the drafter, its whole activation tile past the head's
        // tile in its second; the drafter's whole activation tile in its second slot from the
        // helper, its whole output rows in its first.
        let mlp = match role {
            DraftRole::Helper { feed_forward: true } => {
                let (own, peer) = (slot_from[drafter], slot_on[drafter]);
                Some(crate::kernels::dflash::MlpSplit {
                    input: own[0],
                    silu: own[1] + DRAFT_SILU_OFFSET,
                    peer_silu: peer[1],
                    projected: peer[0],
                })
            }
            DraftRole::Drafter => {
                let (own, peer) = (slot_from[helper], slot_on[helper]);
                Some(crate::kernels::dflash::MlpSplit {
                    input: peer[0],
                    silu: own[1],
                    peer_silu: peer[1] + DRAFT_SILU_OFFSET,
                    projected: own[0],
                })
            }
            DraftRole::Helper {
                feed_forward: false,
            } => None,
        };
        // the tile: a helper's second slot from the drafter, which the drafter writes
        let mut tiles = [0; crate::kernels::dflash::SPLIT_HELPERS];
        let tile = if role == DraftRole::Drafter {
            for (at, peer) in tiles
                .iter_mut()
                .zip((0..ranks).filter(|peer| *peer != rank))
            {
                *at = slot_on[peer][1];
            }
            0
        } else {
            slot_from[drafter][1]
        };
        Some(Self {
            rank,
            ranks,
            head,
            rows: HEAD_SPLIT_TILE,
            tile,
            tiles,
            banks,
            mlp,
        })
    }

    /// The rank the drafter lives on, by the shared rule: the group's last.
    pub(super) fn drafter(&self) -> usize {
        tenta_tensor_parallel::drafter::drafter_rank(self.ranks)
            .unwrap_or(self.ranks.saturating_sub(1))
    }

    /// Whether this card runs the drafter's body.
    pub(super) fn drafts(&self) -> bool {
        self.rank == self.drafter()
    }

    /// The address of the draft signal `signal` this card raises.
    pub(super) fn raise(&self, signal: usize) -> u64 {
        self.banks[self.rank] + (signal * SIGNAL_STRIDE) as u64
    }

    /// **Whether this card raises the draft signal `signal`** (and so arms and lowers it): by the
    /// shared rule, the pair's [`crate::kernels::dflash::split_signal_kind`] roles for any group.
    pub(super) fn raises(&self, signal: usize) -> bool {
        tenta_tensor_parallel::drafter::raisers(
            crate::kernels::dflash::split_signal_kind(signal),
            self.ranks,
        )
        .is_ok_and(|raisers| raisers.contains(self.rank))
    }

    /// **The addresses of the draft signal `signal` this card waits on**: every other card that
    /// raises it, in rank order — the drafter's one for a helper, every helper's for the drafter's
    /// scans of the head. Empty on a card the shared rule does not make wait on `signal`. No
    /// allocation (review L3).
    pub(super) fn wait(&self, signal: usize) -> DraftWaits {
        use tenta_tensor_parallel::drafter::{raisers, waiters};
        let kind = crate::kernels::dflash::split_signal_kind(signal);
        let mut waits = DraftWaits::default();
        if !waiters(kind, self.ranks).is_ok_and(|waiters| waiters.contains(self.rank)) {
            return waits;
        }
        for rank in raisers(kind, self.ranks)
            .unwrap_or_default()
            .iter()
            .filter(|rank| *rank != self.rank && *rank < MAX_GROUP_CARDS)
        {
            waits.addresses[waits.count] = self.banks[rank] + (signal * SIGNAL_STRIDE) as u64;
            waits.count += 1;
        }
        waits
    }

    /// The helpers' buffers the drafter copies its tile into, in rank order.
    pub(super) fn tiles(&self) -> &[u64] {
        &self.tiles[..self.ranks.saturating_sub(1).min(self.tiles.len())]
    }

    /// The drafter's buffer of whole rows, which a helper writes its share of the head into: the
    /// last of its peers' (the drafter is the last rank).
    pub(super) fn drafter_logits(&self) -> u64 {
        self.head.peer_buffers().last().copied().unwrap_or(0)
    }
}

/// The other cards of the widest group: the buffers of whole rows a card's share of the head is
/// written into.
const HEAD_PEERS: usize = MAX_GROUP_CARDS - 1;

/// **This card's share of the head** (the vocabulary projection split by its rows, a half on a
/// pair): the plane over the rows it computes, where in a row of logits they go, and the buffers
/// the cards exchange their shares through.
#[derive(Clone, Copy)]
pub(super) struct HeadHalf {
    pub(super) plane: Plane,
    /// Bytes into a row of logits where this card's share starts.
    pub(super) start: u64,
    /// Bytes of this card's share of a row.
    pub(super) bytes: usize,
    /// This card's buffer of whole rows.
    pub(super) logits: u64,
    /// Every other card's buffer of whole rows, in rank order (the first `peers` entries; the
    /// pair's other card's is the first).
    pub(super) peer_logits: [u64; HEAD_PEERS],
    pub(super) peers: usize,
}

impl HeadHalf {
    /// The other cards' buffers of whole rows this card writes its share into, in rank order.
    pub(super) fn peer_buffers(&self) -> &[u64] {
        &self.peer_logits[..self.peers.min(HEAD_PEERS)]
    }

    /// **The pair's other card's buffer**, which a product can mirror its rows into and a split
    /// draft writes; `None` past a pair, whose shares are copied into every peer's buffer.
    pub(super) fn pair_peer(&self) -> Option<u64> {
        (self.peers == 1).then_some(self.peer_logits[0])
    }

    /// Whether every other card's buffer is known (they are once the group is connected).
    fn connected(&self, ranks: usize) -> bool {
        self.peers + 1 == ranks && self.peer_buffers().iter().all(|buffer| *buffer != 0)
    }
}

/// A card's share of a tensor-parallel hybrid model.
pub(super) struct TensorState {
    /// This card's rank in the group, and the group's size.
    group: TensorRank,
    layers: Vec<FfnShard>,
    mixers: Vec<Option<MixerShard>>,
    heads: Option<HeadSplit>,
    /// Every layer's attention shards, when attention is split by key heads (all full-attention
    /// layers or none: a card holds only its key heads of the cache).
    attention: Vec<Option<AttentionShard>>,
    /// The head's half and the buffer of whole rows, when the head is split: this card's own, or
    /// `None` when the member's link holds it (a group with a remote rank, ABI 25, whose senders
    /// write their shares into it through the link).
    head: Option<(HeadHalf, Option<ManuallyDrop<MemoryBuffer>>)>,
    partial: MemoryBuffer,
    /// **An exchange slot of zeros a routed layer's combine reads as its residual** (ADR-0049
    /// amendment of 2026-12-07), so it writes this card's experts alone into its partial; `None`
    /// for a model with no routed layer.
    zeros: Option<MemoryBuffer>,
    /// Two slots a sender, by its rank, each mapped into its sender.
    _received: ReceiveSlots,
    signals: ManuallyDrop<MemoryBuffer>,
    /// The pass's addresses, once every card's answer is in.
    map: Option<Arc<ExchangeMap>>,
    /// **The addresses of a chained greedy pass on the bank's second page** (ABI 44 group 41): the
    /// bank holds [`CHAIN_BANKS`] pages of handoff signals, so a group's chained pass arms its own
    /// page while the pass before it may still wait on the other's; `None` for a group that chains
    /// no pass (a grid, a rank in another plugin instance).
    chain_map: Option<Arc<ExchangeMap>>,
    /// Where every other card keeps its buffer of whole logits rows, in rank order (zero when it
    /// splits no head), and how many there are.
    peer_logits: [u64; HEAD_PEERS],
    peers: usize,
    /// The rank tree's intermediate sums, one exchange wide each, for a group of more than two
    /// cards (`N − 2` of them); `None` for a pair, whose one add writes the stream.
    tree: Option<MemoryBuffer>,
    /// The rank tree's adds (ADR-0049 rule 2), the same on every card.
    adds: Arc<[TreeAdd]>,
    /// The bytes one exchange slot, partial or intermediate sum is cut with.
    exchange_bytes: u64,
    meeting: Option<Arc<TensorMeeting>>,
    /// The host signal a traced pass's first segment waits on ([`segment_trace`]); this card's
    /// alone, never mapped into the other's.
    trace_gate: Option<MemoryBuffer>,
    /// The tensor-parallel passes this card ran, for an injected fault (`tp-fault`, S24-E).
    frames: u64,
    /// **What a grid card's merge exchange reads** (ADR-0049 S24-8), `None` without a grid.
    grid: Option<GridExchange>,
    /// **The exchange algorithm of each pass width** (ADR-0049 S24-9), the one the host chose for
    /// every card of the group from the startup measurement; one-shot until it has.
    exchange: ExchangeChoice,
    /// **The remote road** (ABI 25 group 27, ADR-0049 slice S24-13a), when a rank of the group runs
    /// in another plugin instance: the member's link, this card's outboxes and its view of every
    /// remote rank.
    remote: Option<RemoteSide>,
    /// Whether this card answers the rows: the first rank this process runs (rank zero in one
    /// process; a member's first rank across plugin instances, which every member answers alike).
    answers: bool,
    /// **This card's flag block** (`tenta_tensor_parallel::flags`): the in-kernel handoff of a segment that ends in the
    /// persistent program's routed block (`crate::kernels::phases`); `None` for a group with a remote rank, whose
    /// handoffs cross the link.
    flag_block: Option<Arc<FlagBlock>>,
}

/// **A grid card's place in its key-head group's merge exchange** (ADR-0049 slice S24-8): the
/// group's first rank, this card's slice, the group's first query head and every slice's projected
/// heads, in slice order.
#[derive(Clone, Debug)]
pub(super) struct GridExchange {
    first_rank: usize,
    slice: usize,
    query_start: usize,
    outputs: Vec<Range<usize>>,
}

/// **The handoff signals a hybrid card's bank holds**: a pass's, two exchanges a layer and the
/// head's, then the split draft's (`DraftLink`), a grid's merges (ADR-0049 S24-8) and, past a pair,
/// the two-shot all-gather's twin of every pass exchange (S24-9, [`gather_exchange`]). The bank is
/// cut and released over this count.
const fn bank_signals(layers: usize, grid: bool, gathers: bool) -> usize {
    merge_exchange(layers)
        + if grid { layers } else { 0 }
        + if gathers { layers * EXCHANGES } else { 0 }
}

/// **The slot exchanges a pass cut**: its cuts less the head's, whose handoff writes the peers'
/// whole-row buffers and no receive slot (ABI 44 group 41: the pass behind a chained one starts on
/// the slots this leaves, so this, not the cuts, has to be even).
pub(super) const fn slot_exchanges(cuts: usize, head_cut: bool) -> usize {
    cuts - if head_cut && cuts > 0 { 1 } else { 0 }
}

/// **The pages of handoff signals a card's bank holds** (ABI 44 group 41): one a chained greedy pass
/// in flight, two in flight at most; every other pass arms page zero.
pub(super) const CHAIN_BANKS: usize = 2;

/// **The first gather signal of a bank past a pair's** (ADR-0049 S24-9): past the merges (or the
/// split draft's, without a grid), one a pass exchange — the all-gather of two-shot exchange `e` is
/// `gather_exchange(layers, grid) + e`. A pair's bank holds them too: a pair runs one-shot unless a
/// two-shot is forced on it (an instrument's).
const fn gather_exchange(layers: usize, grid: bool) -> usize {
    merge_exchange(layers) + if grid { layers } else { 0 }
}

/// **The first merge signal of a grid card's bank** (ADR-0049 S24-8): past the pass's handoffs,
/// the head's and the split draft's, one a layer — the merge exchange of attention layer `i` is
/// `merge_exchange(layers) + i`. A bank without a grid has none.
const fn merge_exchange(layers: usize) -> usize {
    layers * EXCHANGES + 1 + DRAFT_SIGNALS
}

impl Drop for TensorState {
    fn drop(&mut self) {
        // SAFETY: each field is taken once, here, and never used again.
        unsafe {
            keep_mapped(ManuallyDrop::take(&mut self.signals));
            if let Some((_, Some(logits))) = self.head.as_mut() {
                keep_mapped(ManuallyDrop::take(logits));
            }
        }
    }
}

/// What one pass reads of the state, by value, so the plan can be built beside the engine's fields.
pub(super) struct TensorStep {
    /// The head's exchange: the last of the pass's handoffs.
    head_exchange: usize,
    /// A grid card's first merge exchange (ADR-0049 S24-8): attention layer `i`'s is this plus `i`.
    merges: usize,
    /// What a grid card's merge exchange reads, `None` without a grid.
    grid: Option<GridExchange>,
    /// This card's rank in the group.
    rank: usize,
    layers: Vec<FfnShard>,
    mixers: Vec<Option<MixerShard>>,
    heads: Option<HeadSplit>,
    attention: Vec<Option<AttentionShard>>,
    /// This card's share of the head with the other cards' buffers filled in, when split.
    head: Option<HeadHalf>,
    /// The sum the last all-reduce left to the dispatch that follows it, until that dispatch is
    /// built or something else is.
    pending: Option<PendingSum>,
    partial: u64,
    /// The exchange slot of zeros a routed combine reads (zero for none).
    zeros: u64,
    /// The rank tree's scratch (zero for a pair), its stride, and its adds.
    tree: u64,
    tree_stride: u64,
    adds: Arc<[TreeAdd]>,
    /// The pass's slots and signals.
    map: Arc<ExchangeMap>,
    next_block: usize,
    pending_gate: Option<Gate>,
    /// **The wait of the last in-kernel handoff** (`FLAGS_WAIT`), which opens the next segment: the segment the
    /// handoff ends raises alone, so the next one's launch runs while the peers' raises cross (TF-P02-140 stage 2).
    pending_wait: Option<Dispatch>,
    meeting: Arc<TensorMeeting>,
    begun: Instant,
    segments: usize,
    /// **The exchanges this pass has cut so far** — the slot parity of the next one is
    /// [`slot_parity`] of it. Counted per pass and the same on every card, since every card cuts
    /// the same exchanges in the same order.
    slot_cuts: usize,
    /// **Whether the head's exchange was cut**: its handoff is counted in [`Self::slot_cuts`] (it
    /// is the pass's last cut) and writes no receive slot, so it is no slot exchange
    /// ([`slot_exchanges`]).
    head_cut: bool,
    /// Rows of the pass, for the trace.
    width: usize,
    /// **The pass's real rows** (TF-P02-101): the rows past them are padding, which a product
    /// of 33 to 48 real rows leaves uncomputed ([`super::narrow_products`]). The width until the
    /// pass names them.
    pub(super) live: usize,
    /// **The rows this pass's products compute**: up to the last row that holds a token, to a whole key tile
    /// ([`super::split_padded_products`]). The width until the pass names them.
    pub(super) computed: usize,
    /// **The rows of a flat pass** (TF-P02-104, [`super::FLAT_ROWS_MOST`]): the pass's activations
    /// are row-major flat rows and every sixteen-token product of a segment is turned into the
    /// single-token form over these rows as it is published ([`super::flat_row_products`]); zero for a
    /// pass of tiles.
    pub(super) flat_rows: usize,
    /// **Whether this pass's MXFP4 products read E4M3 activations** (the `decode-activation` FP8
    /// option, TF-P02-104): every segment's `MxQuantizeHalf` becomes `Fp8QuantizeHalf` as it is
    /// published, before the folds. False until the pass says so.
    pub(super) fp8_rows: bool,
    /// **The two words a folded gated activation meets its row through** (S2-2): this card's.
    pub(super) fp8_tail: u64,
    /// **The narrow W4A8 products' activations** (TF-P02-104 S2-4): where the option's quantizations
    /// write their E4M3 tiles for the narrow products ([`super::W4a8Decode`]); empty for none.
    pub(super) fp8_narrow: Vec<super::NarrowW4a8Target>,
    /// **Where an FP8 product's E4M3 tile is held while it runs** (TF-P02-139,
    /// `fp8_channel::rewrite`): the engine's regions, each segment rewritten as it is published.
    fp8_scratch: [crate::kernels::fp8_channel::CodeRegion; 2],
    /// Diagnostic (`tp-census`): how many dispatches of each family the pass carried.
    census: Option<std::collections::BTreeMap<String, usize>>,
    /// **The W4A8 prompt product prototype's targets** (TF-P02-095 S14), empty when it is off:
    /// every segment is rewritten by `w4a8_rewrite` as it is published.
    w4a8: Vec<super::W4a8Target>,
    /// **Whether this pass's all-reduces cross as E4M3** (TF-P02-095 S19, the lossy decode mode):
    /// a pass of up to two token tiles, whose sixteen-token products write the compressed exchange.
    compress: bool,
    /// **Whether this pass's all-reduces cross as BF16** (TF-P02-104, the pair's default since the
    /// owner decision of 2026-11-08): each partial rounded to BF16 where it is written for the
    /// other card ([`crate::kernels::qwen::GEMM_MXFP4_MIRROR_BF16`], or the copy road's
    /// `PackBf16`) and where this card reads its own for the sum (`AddAddBf16`, or the folded
    /// normalization's [`crate::kernels::qwen::RMS_EXCHANGE_BF16`]), the two summed in `f32` in
    /// the pair's order, so both cards hold one sum and a row's bits do not depend on its batch.
    bf16: bool,
    /// Diagnostic (`tp-segments`): each published segment's handoff slot and the programs
    /// it carried, in the order they were cut; `None` when the pass is not traced.
    cuts: Option<Vec<(usize, String)>>,
    /// **How this pass's all-reduces move their partials** (ADR-0049 S24-9): one-shot, or past a
    /// pair two-shot, by the group's choice for the pass's width.
    algorithm: ExchangeAlgorithm,
    /// The first gather signal of the bank (every group's).
    gathers: Option<usize>,
    /// **What this pass's segments write for remote peers** (ABI 25), when a rank of the group runs
    /// in another plugin instance.
    remote: Option<RemoteCuts>,
    /// **The KV ring's ready signal of the attention layer being planned** (`kv_stream`), and the
    /// exchange that ends the segment holding its attention: that segment is gated on it, and its
    /// handoff is the signal the copy that reuses the layer's bank waits for on the copy queue.
    ring_ready: Option<(u64, usize)>,
    /// **The exchanges a streamed pass has cut**, `None` for a pass that streams nothing: each is cut
    /// once a pass, so a handoff the copy queue waits on is lowered by its attention's segment alone.
    ring_cuts: Option<Vec<bool>>,
    /// **The next all-reduce's sum asked of the stream's next norm** (the pair scaling series of 2026-12-12): the bytes
    /// of the residual row a sum the norm cannot take clears first ([`Self::fold_next_into_stream`]).
    fold_next: Option<usize>,
    /// **What the last all-reduce left the stream's norm to add**: the received partial and its forms (bit 0 this
    /// card's own rounded, bit 1 the received stored as BF16), this card's own in [`Self::stream_partial`].
    folded: Option<(u64, u32)>,
    /// **A chained pass's turn to the host before it reads its side rows** (ABI 79 on a tensor group): the address its
    /// first reading dispatch names, and the turn's posted and done signals, placed in the segment holding that
    /// dispatch ([`Self::turn_before_reading`]).
    turn: Option<(u64, u64, u64)>,
    /// **A split drafter's pass** ([`Self::draft_frame`]): its segments are published as the drafter planned them, none
    /// of the target pass's rewrites applied (they name the target's programs and buffers).
    raw: bool,
    /// **The card's flag block where this pass hands off in the kernel** (`tenta_tensor_parallel::flags`, the
    /// persistent program's stage 1 of 2026-12-17): a one-shot, uncompressed group in one process with no grid and no
    /// trace; a segment that ends in a run the runner folds ends with the raise, the persistent dispatch's last
    /// phase, and the next segment opens with the wait (stage 2), behind no gate.
    flag_block: Option<Arc<FlagBlock>>,
    /// The exchanges this pass has handed off in the kernel, committed to the block once its last segment is published.
    flags_cut: u32,
}

/// **The sum an all-reduce ended with**, as the dispatch that adds it and where that dispatch stands in
/// the plan: the normalization that reads the stream next can take the sum in itself.
#[derive(Clone, Copy)]
struct PendingSum {
    /// The plan's length once the addition was pushed: the addition is its last dispatch.
    end: usize,
    residual: u64,
    partial: u64,
    received: u64,
    rows: usize,
    /// The byte offset of the scales when the two partials are a compressed exchange
    /// (TF-P02-095 S19), zero for `f32` rows.
    compressed: u64,
    /// **The two operands' forms** (TF-P02-104), the elementwise pass's word: zero for `f32`
    /// operands, else `OPERAND_ROUNDED` / `OPERAND_STORED` for each (the BF16 exchange).
    forms: u64,
}

/// The buffers of a pass a feed-forward reads and writes.
#[derive(Clone, Copy)]
pub(super) struct FfnBuffers {
    pub(super) half_hidden: u64,
    pub(super) feed_a: u64,
    pub(super) feed_b: u64,
    pub(super) half_feed: u64,
    /// The residual stream the block's contribution is added to.
    pub(super) hidden: u64,
    /// Where a tiled down product keeps levels one and two of its cut sum (ADR-0049 S24-3).
    pub(super) cut_levels: crate::kernels::product::CutLevels,
}

fn refused_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// **The slices one merge folds** (ADR-0049 S24-8): the merge program reads its sources from eight
/// pointer arguments, `0x08..0x48` (kernel-forge's `attention_grid_merge::MERGE_SOURCES`), so a
/// grid of more slices has no program to merge it.
pub(crate) const GRID_MERGE_SOURCES: usize = 8;

/// **Refuses by name a merge of more slices than the merge program reads** (S24-8 review L2),
/// before any copy or dispatch of it is planned: a ninth slice's pointer would land on the slice
/// count's argument.
///
/// # Errors
///
/// No slice, or more than [`GRID_MERGE_SOURCES`].
pub(crate) fn admit_merge_sources(slices: usize) -> io::Result<()> {
    if slices == 0 || slices > GRID_MERGE_SOURCES {
        return Err(refused_input(format!(
            "a grid merge of {slices} sequence slices: the merge program reads 1 to \
             {GRID_MERGE_SOURCES} slices' records"
        )));
    }
    Ok(())
}

/// **Refuses a run of rows the tiled products of its encoding would not cover whole.** The MXFP4
/// and BF16 tiles answer 128 rows a workgroup and count their grid by rounding the rows down, so a
/// run of 32-row groups that is not whole tiles would leave its last rows unwritten by a batched
/// pass (TF-P02-095 S9 review). The other encodings' runs are what they were.
fn admit_tiled_rows(kind: Kind, rows: usize) -> io::Result<()> {
    let tile = match kind {
        Kind::Mxfp4 => crate::kernels::qwen::GEMM_MXFP4_ROWS_PER_GROUP,
        Kind::Bf16 => crate::kernels::qwen::GEMM_BF16_ROWS_PER_GROUP,
        Kind::Nvfp4 => crate::kernels::qwen::GEMM_NVFP4_ROWS_PER_GROUP,
        Kind::Fp8 => crate::kernels::fp8_channel::PROMPT_ROWS_PER_GROUP,
        _ => return Ok(()),
    };
    if rows.is_multiple_of(tile) {
        Ok(())
    } else {
        Err(refused_input(format!(
            "a run of {rows} rows is not whole {tile}-row tiles of its products"
        )))
    }
}

/// **Whether `program` stores its rows into a second output as well** (`MIRROR_ARGUMENT`): the
/// pipelined single- and sixteen-token MXFP4 products, the streamed 32- and 64-token ones
/// (TF-P02-131), the prompt's 256-token one, its NVFP4 form, and every FP8 W8A8 product (TF-P02-139: the same
/// mirror words, `f32` rows or BF16 values under `GEMM_MXFP4_MIRROR_BF16`), and the `Q4_0` products of every width and
/// the FP8 prompt's and the `Q8_0` products of every width (the pair scaling series, 2026-12-12: Gemma 4's output and
/// down products, Qwen4's attention and mixer output products).
pub(crate) const fn mirrors(program: Program) -> bool {
    matches!(
        program,
        Program::Mxfp4GemmF16T1
            | Program::Mxfp4GemmF16T16
            | Program::Mxfp4GemmF16T256
            | Program::Mxfp4GemmF16T32
            | Program::Mxfp4GemmF16T64
            | Program::Nvfp4GemmF16T256
            | Program::Q40GemmF16T1c
            | Program::Q40GemmF16T16
            | Program::Q40GemmF16T32
            | Program::Q40GemmF16T48
            | Program::Q40GemmF16
            | Program::Q40GemmF16T128
            | Program::Q40W4a8T256
            | Program::Q8GemmF16T1
            | Program::Q8GemmF16T1Ahead
            | Program::Q8GemmF16T16
            | Program::Q8GemmF16T32
            | Program::Q8GemmF16
    ) || crate::kernels::fp8_channel::is_product(program)
}

/// **Whether a split head's product can write its half of the rows into the other card's buffer
/// of whole rows as it writes its own** (TF-P02-095 S22; the single-token BF16 form since
/// TF-P02-104): a BF16 product or a pipelined MXFP4 one, both of which store their tokens' rows a second time into the mirror for the first
/// `rows` tokens of the tile, and the rows read are exactly the tile's first ones in order.
pub(super) fn head_mirrors(program: Program, rows: &[usize]) -> bool {
    (matches!(
        program,
        Program::Bf16GemmF16
            | Program::Bf16GemmF16T1
            | Program::Bf16GemmF16T16
            | Program::Bf16GemmF16T32
    ) || mirrors(program))
        && !rows.is_empty()
        && rows.iter().enumerate().all(|(at, row)| *row == at)
}

/// **Points a product's mirror at `mirror` for the tile's first `rows` tokens** (TF-P02-095 S22):
/// the token count in the split word's high half, where the mirrored programs read it, and the
/// mirror's address. Every argument is stored as eight bytes in list order, so the count goes
/// into the split word rather than a word of its own at the next four bytes.
pub(super) fn mirror_rows(dispatch: &mut Dispatch, mirror: u64, rows: usize) {
    use crate::kernels::qwen::{GEMM_MXFP4_MIRROR_ARGUMENT, GEMM_MXFP4_SPLIT_ARGUMENT};
    let mut set = false;
    for (at, value) in dispatch.arguments.iter_mut().rev() {
        if *at == GEMM_MXFP4_SPLIT_ARGUMENT {
            *value = (*value & 0xffff_ffff) | ((rows as u64) << 32);
            set = true;
            break;
        }
    }
    if !set {
        dispatch
            .arguments
            .push((GEMM_MXFP4_SPLIT_ARGUMENT, (rows as u64) << 32));
    }
    dispatch
        .arguments
        .push((GEMM_MXFP4_MIRROR_ARGUMENT, mirror));
}

/// **Moves the mirror of a product's part to the part's own rows**: `tokens` of the whole product's tokens lie before
/// it, each `stride` values. Its mirror starts that far on and stores that many tokens fewer; a part past the mirrored
/// tokens mirrors nothing. A product without a mirror is left as it is.
pub(super) fn move_mirror(part: &mut Dispatch, tokens: u64, stride: u64) {
    use crate::kernels::qwen::{
        GEMM_MXFP4_MIRROR_ARGUMENT, GEMM_MXFP4_MIRROR_BF16, GEMM_MXFP4_SPLIT_ARGUMENT,
    };
    let argument = |at: usize| part.arguments.iter().rposition(|(offset, _)| *offset == at);
    let (Some(mirror), Some(split)) = (
        argument(GEMM_MXFP4_MIRROR_ARGUMENT),
        argument(GEMM_MXFP4_SPLIT_ARGUMENT),
    ) else {
        return;
    };
    if part.arguments[mirror].1 == 0 {
        return;
    }
    let word = part.arguments[split].1;
    let (mirrored, bf16) = (
        (word >> 32) & !GEMM_MXFP4_MIRROR_BF16,
        (word >> 32) & GEMM_MXFP4_MIRROR_BF16,
    );
    let left = mirrored.saturating_sub(tokens);
    let value_bytes = if bf16 == 0 { 4 } else { 2 };
    part.arguments[split].1 = (word & 0xffff_ffff) | ((left | bf16) << 32);
    if left == 0 {
        part.arguments[mirror].1 = 0;
    } else {
        part.arguments[mirror].1 += tokens * stride * value_bytes;
    }
}

/// **The gated product a pair of `program` products folds into** (`schedule::fold_gated_tiles`),
/// with the rows a workgroup of `program` answers and the sixteen-token groups one of its token
/// tiles carries: the sixteen-token tile's (TF-P02-095 S18) and the streamed 64-token product's
/// (TF-P02-131). `None` for every other program.
pub(super) const fn gated_product(program: Program) -> Option<(Program, u64, u64)> {
    use crate::kernels::qwen::{
        GEMM_MXFP4_MICRO_ROWS_PER_GROUP, GEMM_MXFP4_STREAMED_ROWS_PER_GROUP,
    };
    match program {
        Program::Mxfp4GemmF16T16 => Some((
            Program::Mxfp4GemmF16T16Glu,
            GEMM_MXFP4_MICRO_ROWS_PER_GROUP as u64,
            1,
        )),
        Program::Mxfp4GemmF16T64 => Some((
            Program::Mxfp4GemmF16T64Glu,
            GEMM_MXFP4_STREAMED_ROWS_PER_GROUP as u64,
            4,
        )),
        _ => None,
    }
}

/// **The tokens a pipelined MXFP4 product of one tile writes**: one for the single-token form,
/// sixteen for the sixteen-token tile, `None` for any other program.
pub(super) const fn pipelined_tokens(program: Program) -> Option<u64> {
    match program {
        Program::Mxfp4GemmF16T1 => Some(1),
        Program::Mxfp4GemmF16T16 => Some(16),
        _ => None,
    }
}

/// **Makes the plan's last dispatch mirror its rows into `peer`**, when it is a pipelined MXFP4
/// product writing `partial`: the mirror's address and the `real` tokens it mirrors are two of the
/// product's own arguments. Answers whether it did.
pub(crate) fn mirror_partial(
    plan: &mut [Dispatch],
    partial: u64,
    peer: u64,
    real: usize,
    compress: Option<u64>,
    bf16: bool,
) -> Option<u64> {
    use crate::kernels::qwen::{
        GEMM_MXFP4_EXCHANGE_ARGUMENT, GEMM_MXFP4_MIRROR_ARGUMENT, GEMM_MXFP4_SPLIT_ARGUMENT,
    };
    let last = plan.last_mut()?;
    // **the routed down product's combine writes the partial** (the pair decode series of 2026-12-17): its rows go out
    // at its combine's first row, and it stores each into the mirror as it stores its own (no pack)
    let combined = last.program == Program::Q4GemmF16ExpertsT1;
    let output = if combined { COMBINE_OUTPUT_ARGUMENT } else { 0 };
    // (the caller asks only on a pair exchanging one-shot)
    let pipelined = combined
        || tenta_tensor_parallel::exchange::split_end(true, mirrors(last.program), false).mirrored;
    let writes_partial = last
        .arguments
        .iter()
        .rev()
        .find(|(at, _)| *at == output)
        .is_some_and(|(_, value)| *value == partial);
    if !pipelined || !writes_partial || (combined && compress.is_some()) {
        return None;
    }
    // the mirror's tokens, and above them the BF16 exchange's bit (TF-P02-104)
    let word = real as u64
        | if bf16 {
            crate::kernels::qwen::GEMM_MXFP4_MIRROR_BF16
        } else {
            0
        };
    let mut rows_set = false;
    for (at, value) in last.arguments.iter_mut().rev() {
        if *at == GEMM_MXFP4_SPLIT_ARGUMENT {
            *value = (*value & 0xffff_ffff) | (word << 32);
            rows_set = true;
            break;
        }
    }
    if !rows_set {
        last.arguments.push((GEMM_MXFP4_SPLIT_ARGUMENT, word << 32));
    }
    last.arguments.push((GEMM_MXFP4_MIRROR_ARGUMENT, peer));
    // **The lossy decode mode compresses the exchange** (TF-P02-095 S19): only the sixteen-token
    // product writes the E4M3 form, a single token's keeps its rows.
    let compressed = compress.filter(|_| last.program == Program::Mxfp4GemmF16T16);
    if let Some(offset) = compressed {
        last.arguments.push((GEMM_MXFP4_EXCHANGE_ARGUMENT, offset));
    }
    Some(compressed.unwrap_or(0))
}

/// **Where the routed down product's combine writes its first row** (`Q4GemmF16ExpertsT1`, `gemm_q4::combine_after_down`):
/// a partial it writes there is mirrored by it.
const COMBINE_OUTPUT_ARGUMENT: usize = 0x38;

/// The tokens a compressed exchange holds codes for, two tiles of the sixteen-token product: its
/// scales start past them (TF-P02-095 S19 for one tile; S20 two, since a thirty-two-row verify
/// pass runs the sixteen-token product over two token tiles).
/// The host shapes its passes by the same figure
/// ([`tenta_tensor_parallel::exchange::COMPRESSED_EXCHANGE_ROWS`]).
const EXCHANGE_TOKENS: usize = tenta_tensor_parallel::exchange::COMPRESSED_EXCHANGE_ROWS;

/// **Makes the plan's last dispatch write its partial as a compressed exchange** (ADR-0049 S24-9,
/// a group past a pair): when it is the sixteen-token MXFP4 product writing `partial` (and
/// its E4M3 codes and scales are written into
/// `partial` itself, the scales from `scales` on, and no mirror; answers where each part lies,
/// the decoded values past the scales of [`EXCHANGE_TOKENS`] tokens. Any other product's partial
/// stays `f32` (`None`), as a pair's single-token product's does.
fn compress_partial(plan: &mut [Dispatch], partial: u64, scales: u64) -> Option<Compressed> {
    use crate::kernels::qwen::GEMM_MXFP4_EXCHANGE_ARGUMENT;
    let last = plan.last_mut()?;
    let writes_partial = last
        .arguments
        .iter()
        .rev()
        .find(|(at, _)| *at == 0)
        .is_some_and(|(_, value)| *value == partial);
    if last.program != Program::Mxfp4GemmF16T16 || !writes_partial {
        return None;
    }
    last.arguments.push((GEMM_MXFP4_EXCHANGE_ARGUMENT, scales));
    Some(Compressed {
        scales,
        decoded: scales + scales / 4,
    })
}

fn grains(bytes: usize) -> usize {
    bytes.div_ceil(GRAIN) * GRAIN
}

/// **The rows `rows` of a plane a card computes of a row-split product**, as a plane over a run of
/// the same bytes: an interleaved plane's or a row-major one's.
pub(super) fn rows_share(plane: &Plane, rows: Range<usize>) -> io::Result<Plane> {
    if plane.kind == Kind::Fp8 {
        return fp8_rows(plane, rows.start, rows.len());
    }
    let row_major = plane.group_shift == 0;
    if !row_major && plane.groups * 32 != plane.rows {
        return Err(refused_input("a row-split plane holds no padding rows"));
    }
    if plane.scales != 0 {
        return Err(refused_input("a row-split plane carries no scale plane"));
    }
    let run = if row_major {
        row_run_row_major
    } else {
        row_run
    };
    let (start, length) = run(
        plane.rows,
        plane.columns,
        plane.block_bytes,
        rows.start,
        rows.len(),
    )?;
    admit_tiled_rows(plane.kind, rows.len())?;
    Ok(Plane {
        offset: plane.offset + start as u64,
        rows: rows.len(),
        groups: rows.len().div_ceil(32),
        bytes: length,
        ..*plane
    })
}

/// **The rows of a row-split product's tile** the partition core cuts its shares in: the 128-row
/// tile of the MXFP4 and BF16 products, a group of 32 rows otherwise.
const fn row_tile(kind: Kind) -> usize {
    match kind {
        Kind::Mxfp4 => crate::kernels::qwen::GEMM_MXFP4_ROWS_PER_GROUP,
        Kind::Bf16 => crate::kernels::qwen::GEMM_BF16_ROWS_PER_GROUP,
        Kind::Nvfp4 => crate::kernels::qwen::GEMM_NVFP4_ROWS_PER_GROUP,
        Kind::Fp8 => crate::kernels::fp8_channel::PROMPT_ROWS_PER_GROUP,
        _ => crate::kernels::split::GROUP_ROWS,
    }
}

/// **The model as the residency rule reads it, from the planes this engine reads** (ADR-0049
/// slice S24-4): the split tensors of every layer, the arena's length and the shape's figures. The
/// plugin holds it to the one the host's ledger reads off the manifest before a byte is placed.
///
/// # Errors
///
/// A layer that names some of its attention projections but not all three (`attn_q`, `attn_k`, `attn_v`), refused by
/// name: it is never read as a layer with no attention (ADR-0049 amendment of 2026-12-06, a3).
pub(crate) fn shard_model(
    layers: &[Layer],
    shape: &ModelShape,
    recurrence: &RecurrenceShape,
    arena_bytes: u64,
    stream: Option<&tenta_schedule::stream::StreamParts>,
) -> io::Result<ShardModel> {
    Ok(ShardModel {
        engine: tenta_tensor_parallel::residency::ShardEngine::Hybrid,
        arena_bytes,
        layers: layers
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                let (mixer, partial_mixer) = match (layer.qkv, layer.gate, layer.ssm_out) {
                    (Some(qkv), Some(gate), Some(out)) => (
                        Some(ShardMixer {
                            qkv: shard_tensor(&qkv),
                            gate: shard_tensor(&gate),
                            out: shard_tensor(&out),
                        }),
                        false,
                    ),
                    (None, None, None) => (None, false),
                    _ => (None, true),
                };
                let attention = match (layer.query, layer.key, layer.value) {
                    (Some(query), Some(key), Some(value)) => Some(ShardAttention {
                        query: shard_tensor(&query),
                        key: Some(shard_tensor(&key)),
                        value: Some(shard_tensor(&value)),
                        output: layer.output.as_ref().map(shard_tensor),
                        gate: None,
                    }),
                    (None, None, None) => None,
                    (query, key, value) => {
                        let missing: Vec<&str> = [
                            ("attn_q", query.is_none()),
                            ("attn_k", key.is_none()),
                            ("attn_v", value.is_none()),
                        ]
                        .into_iter()
                        .filter_map(|(name, absent)| absent.then_some(name))
                        .collect();
                        return Err(refused_input(format!(
                            "layer {index} names some attention projections but no {}: the hybrid engine cuts \
                             a layer's attention whole or not at all",
                            missing.join(", ")
                        )));
                    }
                };
                Ok(ShardLayer {
                    ffn_gate: shard_tensor(&layer.ffn_gate),
                    ffn_up: shard_tensor(&layer.ffn_up),
                    ffn_down: shard_tensor(&layer.ffn_down),
                    // a routed layer's expert tensors are its experts' planes end to end (ADR-0049
                    // amendment of 2026-12-07)
                    experts: layer.routed.map_or(1, |routed| routed.experts),
                    mixer,
                    partial_mixer,
                    attention,
                    // a routed stream's shared expert, split by its width (`ShardModel::shared_rows`)
                    shared: stream
                        .and_then(|parts| parts.layers.get(index))
                        .map(|parts| parts.shared.each_ref().map(shard_tensor)),
                })
            })
            .collect::<io::Result<_>>()?,
        shape: shape_facts(shape, recurrence),
    })
}

/// **The value heads of the recurrent state rank `group` holds, `(first, count)`, decided at the
/// cut before anything is allocated** (TF-P02-099): the heads it walks where the recurrence splits
/// by heads — the split [`ScheduleEngine::tensor_prepare`] arms, read by the same rule off the same
/// planes (`ShardModel::recurrence_share`, then [`HeadSplit::of`]) — or `None`, every head, where
/// it stays whole.
///
/// # Errors
///
/// The model's refusal by name (a layer short of a projection, ADR-0049 amendment of 2026-12-06),
/// never read as a whole state.
pub(super) fn cut_state_heads(
    layers: &[Layer],
    shape: &ModelShape,
    recurrence: &RecurrenceShape,
    group: TensorRank,
) -> io::Result<Option<(usize, usize)>> {
    Ok(shard_model(layers, shape, recurrence, 0, None)?
        .recurrence_share(group.rank(), group.ranks())
        .and_then(|_| HeadSplit::of(group.rank(), group.ranks(), recurrence))
        .filter(|split| split.heads < recurrence.value_heads)
        .map(|split| (split.first, split.heads)))
}

/// The shape figures the residency rule reads, off this engine's shape and recurrence.
pub(crate) fn shape_facts(shape: &ModelShape, recurrence: &RecurrenceShape) -> ShapeFacts {
    ShapeFacts {
        layer_kinds: shape.kv_layout,
        engine: ShardEngine::Hybrid,
        layers: shape.layers,
        query_heads: shape.query_heads,
        kv_heads: shape.kv_heads,
        head_dim: shape.head_dim,
        recurrence: shape.recurrence.map(|_| RecurrenceFacts {
            value_heads: recurrence.value_heads,
            key_heads: recurrence.key_heads,
            state: recurrence.state,
        }),
    }
}

/// **The shape figures the attention's layout reads, off this engine's shape alone** (ADR-0049
/// slice S24-7): the residency rule's attention split reads the heads and whether the model is the
/// hybrid's, so the shape's own recurrence figures serve where no other is at hand (the placement
/// words, which are asked of a shape before any load).
pub(crate) fn attention_facts(shape: &ModelShape) -> ShapeFacts {
    ShapeFacts {
        layer_kinds: shape.kv_layout,
        engine: ShardEngine::Hybrid,
        layers: shape.layers,
        query_heads: shape.query_heads,
        kv_heads: shape.kv_heads,
        head_dim: shape.head_dim,
        recurrence: shape.recurrence.map(|recurrence| RecurrenceFacts {
            value_heads: recurrence.value_heads,
            key_heads: recurrence.key_heads,
            state: recurrence.state,
        }),
    }
}

/// **The part of the arena rank `group` holds** (ADR-0049 decision 6, slice S24-4): its stage's
/// `window` narrowed to the residency rule's ranges — every replicated byte and the runs of each
/// split tensor its share keeps, the attention's only when the card splits it (`attention`: its
/// key-head share or its grid place, ADR-0049 S24-8).
///
/// # Errors
///
/// A feed-forward the group cannot split, or a split tensor the rule cannot cut into whole runs.
pub(crate) fn shard_window(
    window: &crate::kernels::tiers::StageWindow,
    layers: &[Layer],
    shape: &ModelShape,
    recurrence: &RecurrenceShape,
    group: TensorRank,
    attention: impl Into<tenta_tensor_parallel::residency::AttentionCut>,
    stream: Option<&tenta_schedule::stream::StreamParts>,
) -> io::Result<crate::kernels::tiers::StageWindow> {
    let base: Vec<(u64, u64)> = window.ranges().collect();
    let ranges = shard_model(layers, shape, recurrence, window.arena, stream)?
        .rank_ranges(&base, group.rank(), group.ranks(), attention)
        .map_err(|error| refused_input(error.to_string()))?;
    window.narrowed(&ranges)
}

/// **A card's share of the head's rows**, whole tiles of its product: a `Q8_0` head's in the 128-row groups its tiled
/// products cut ([`crate::kernels::qwen::GEMM_Q8_ROWS_PER_GROUP`]; its single-row form reads groups of 32), so a share
/// is never a part of a tile. Cut in groups of 32, a share of Qwen4-35B-A3B's head over three ranks ended 64 rows
/// into a tile and the sixteen-row product answered those rows other bits than the whole head's
/// (`head_split_device_tests`); the halves of a pair and the quarters of four ranks are whole tiles either way.
pub(super) fn head_share(plane: &Plane, group: TensorRank) -> io::Result<Range<usize>> {
    let tile = match plane.kind {
        Kind::Q8 => crate::kernels::qwen::GEMM_Q8_ROWS_PER_GROUP,
        kind => row_tile(kind),
    };
    let share = tile_rows(plane.rows, tile, group.rank(), group.ranks())?;
    // (a `Q8_0` share's tiled products round its rows down to whole tiles: a tail would be logits never written, so a
    // head whose shares are not whole tiles is not split; `head_splits` asks every rank)
    if plane.kind == Kind::Q8 && !share.len().is_multiple_of(tile) {
        return Err(refused_input(
            "a Q8_0 head's share is not whole 128-row tiles of its products",
        ));
    }
    Ok(share)
}

/// **The rows `first..first + rows` of an interleaved plane**, as a plane over a run of the same bytes.
fn rows_of(plane: &Plane, first: usize, rows: usize) -> io::Result<Plane> {
    if plane.kind == Kind::Fp8 {
        return fp8_rows(plane, first, rows);
    }
    if plane.groups * 32 != plane.rows || plane.scales != 0 || plane.group_shift == 0 {
        return Err(refused_input(
            "a row run is cut from an interleaved plane with no padding rows and no scale plane",
        ));
    }
    let (start, length) = row_run(plane.rows, plane.columns, plane.block_bytes, first, rows)?;
    admit_tiled_rows(plane.kind, rows)?;
    Ok(Plane {
        offset: plane.offset + start as u64,
        rows,
        groups: rows / 32,
        bytes: length,
        ..*plane
    })
}

/// **The rows `first..first + rows` of an FP8 record** (TF-P02-139): their codes, a run of whole
/// 32-row groups of the codes, and their scales, `4 · rows` bytes at the record's scales (its own
/// [`Plane::scales`], or the end of its codes for a whole record) plus `4 · first`, named in the
/// plane's `scales` so the product reads them wherever the share's runs were packed. The share's
/// bytes are its codes'.
fn fp8_rows(plane: &Plane, first: usize, rows: usize) -> io::Result<Plane> {
    if plane.groups * 32 != plane.rows || plane.group_shift == 0 {
        return Err(refused_input(
            "an FP8 row run is cut from an interleaved record with no padding rows",
        ));
    }
    let (start, length) = row_run(plane.rows, plane.columns, plane.block_bytes, first, rows)?;
    if !rows.is_multiple_of(crate::kernels::fp8_channel::PROMPT_ROWS_PER_GROUP) {
        return Err(refused_input(format!(
            "a run of {rows} rows is not whole 128-row tiles of the FP8 products"
        )));
    }
    let scales = if plane.scales == 0 {
        plane.offset + (plane.rows * plane.columns) as u64
    } else {
        plane.scales
    };
    Ok(Plane {
        offset: plane.offset + start as u64,
        scales: scales + 4 * first as u64,
        rows,
        groups: rows / 32,
        bytes: length,
        ..*plane
    })
}

/// **Names a tensor group's gathered maxima in an FP8 product** (TF-P02-139), which the rewrite hands
/// to its quantization.
fn name_maxima(dispatch: &mut Dispatch, maxima: Option<(u64, u32, u32)>) {
    if let Some((address, ranks, stride)) = maxima {
        dispatch.arguments.extend([
            (
                crate::kernels::fp8_channel::PRODUCT_MAXIMA_ARGUMENT,
                address,
            ),
            (
                crate::kernels::fp8_channel::PRODUCT_MAXIMA_SHAPE_ARGUMENT,
                u64::from(ranks) | (u64::from(stride) << 32),
            ),
        ]);
    }
}

/// Overrides the row stride a tiled product writes its tokens at. The kernels take one number for
/// the plane's height and for the distance between two tokens' rows; a product over half of a plane
/// writes its half into a buffer of the whole height by being told the whole height.
pub(crate) fn with_output_stride(mut dispatch: Dispatch, stride: usize) -> Dispatch {
    for (offset, value) in &mut dispatch.arguments {
        if *offset == 28 {
            *value = stride as u64;
        }
    }
    dispatch
}

/// Adds `delta` to the pointer or word the dispatch carries at `offset`, when it carries one.
fn shift_argument(dispatch: &mut Dispatch, offset: usize, delta: u64) {
    for (at, word) in &mut dispatch.arguments {
        if *at == offset && *word != 0 {
            *word += delta;
        }
    }
}

/// Replaces the word at `offset`, which the program declares.
fn replace_argument(dispatch: &mut Dispatch, offset: usize, value: u64) {
    for (at, word) in &mut dispatch.arguments {
        if *at == offset {
            *word = value;
        }
    }
}

/// **A delta-rule dispatch over every value head, as the dispatches over this card's heads.**
///
/// `rule` is built over the whole recurrence and a compact output: its output and gate rows are
/// this card's heads' (`heads.width` wide), its state, value and coefficient pointers are the
/// first head's, and its workgroup count is every head's times the rows it is folded over. Each
/// run of the card's heads gets its own copy with the pointers moved to the run's first head and
/// the workgroups cut to the run's heads. The same function serves the per-token program and the
/// chunked one, and the dispatches a verify pass and a commit build: their pointers are rows of
/// the same buffers.
pub(super) fn split_delta(
    rule: &Dispatch,
    heads: &HeadSplit,
    recurrence: &RecurrenceShape,
) -> Vec<Dispatch> {
    let state = recurrence.state as u64;
    heads
        .runs
        .iter()
        .enumerate()
        .map(|(index, run)| {
            let mut dispatch = rule.clone();
            let global = run.first as u64;
            let local = (run.first - heads.first) as u64;
            // the state's heads are the card's buffer's: every head's, or its own alone
            let held = (run.first - heads.state_first) as u64;
            // output rows and the gate stream's are this card's heads', compact
            shift_argument(&mut dispatch, 0, local * state * 4);
            shift_argument(&mut dispatch, 104, local * state * 4);
            // the half-precision form of the row, two bytes an element
            shift_argument(&mut dispatch, 112, local * state * 2);
            // the tile a walk that convolves writes: a head's columns are 32 bytes a column
            // further in every token's row (S22), below the run's token in the word's top bits
            shift_argument(
                &mut dispatch,
                crate::kernels::qwen::DELTA_CONV_ARGUMENT + 24,
                local * state * 32,
            );
            // the state is the held heads', a head after a head
            shift_argument(&mut dispatch, 8, held * state * state * 4);
            shift_argument(&mut dispatch, 136, held * state * state * 4);
            // the key and the query of the key head this run starts at; the value of its own head
            shift_argument(&mut dispatch, 16, run.key_shift as u64 * state * 4);
            shift_argument(&mut dispatch, 32, run.key_shift as u64 * state * 4);
            shift_argument(&mut dispatch, 40, global * state * 4);
            // the per-head coefficients, a word a head, at the stride the products wrote them
            for offset in [48, 56, 120, 128] {
                shift_argument(&mut dispatch, offset, global * 4);
            }
            replace_argument(&mut dispatch, 64, run.key_heads as u64);
            replace_argument(&mut dispatch, 76, heads.width(recurrence.state) as u64);
            dispatch.workgroups =
                u32::try_from(rule.workgroups as usize * run.heads / recurrence.value_heads)
                    .unwrap_or(u32::MAX);
            // the runs are independent of one another: only the first waits for what came before
            dispatch.barrier = rule.barrier && index == 0;
            dispatch
        })
        .collect()
}

impl ScheduleEngine {
    /// **Cuts this card's shards and buffers** and answers the addresses the other cards need.
    /// `rank` is this card's place in the group; `cards` are every card of the group in rank order,
    /// this card's own at `rank`. This card's arena holds its shards alone (ADR-0049 slice S24-4,
    /// [`shard_window`]): each share — its rows of the gate and up products (rule 1), its heads'
    /// rows and steps of a split recurrence and attention, its steps of the down projection — is
    /// a run of it or its runs packed together, answered as a plane at an address of its own;
    /// nothing is copied.
    ///
    /// # Errors
    ///
    /// Refused for a pipeline stage that is not the whole model, a plane that is not `Q4_K`,
    /// `Q6_K` or MXFP4, or a feed-forward that does not divide into a share a card (more cards than
    /// its units, or a pair's odd unit count), by name.
    pub fn tensor_prepare(
        &mut self,
        rank: usize,
        cards: &[&crate::submit::NativeContext],
    ) -> io::Result<TensorPeer> {
        self.tensor_prepare_in(rank, &GroupCards::local(cards))
    }

    /// [`Self::tensor_prepare`] over a group whose ranks may run in other plugin instances (ABI 25
    /// group 27, ADR-0049 slice S24-13a): a remote rank's slots, signals and buffer of logits rows
    /// are stood in for by the member link's host-memory regions ([`RemoteSide`]), and this card's
    /// buffer of whole logits rows lives in host memory the link writes remote shares into.
    pub(crate) fn tensor_prepare_in(
        &mut self,
        rank: usize,
        cards: &GroupCards<'_>,
    ) -> io::Result<TensorPeer> {
        let group = TensorRank::new(rank, cards.len())?;
        admit_cards(self.runner.context(), group, cards)?;
        if self
            .stage
            .as_ref()
            .is_some_and(|port| !(port.first() && port.last()))
        {
            return Err(refused_input(
                "a pipeline stage does not run tensor-parallel",
            ));
        }
        let hidden = self.shape.hidden;
        let context = self.runner.context().clone();
        // **What this card holds and computes is the residency rule's** (ADR-0049 slice S24-4),
        // read off the planes it reads: the cut narrowed its arena to the same shares.
        let model = shard_model(
            &self.layers,
            &self.shape,
            &self.recurrence,
            self.weights.window().map_or(0, |window| window.arena),
            self.stream.as_deref(),
        )?;
        let residency =
            |error: tenta_tensor_parallel::TensorParallelError| refused_input(error.to_string());
        // **The recurrence is split by heads only when every recurrent layer can be**: the share of
        // the state a card does not walk is stale or not held, so a layer that kept the whole mixer would read
        // it. All or none (`ShardModel::recurrence_share`).
        let mut heads = model
            .recurrence_share(group.rank(), group.ranks())
            .and_then(|_| HeadSplit::of(group.rank(), group.ranks(), &self.recurrence));
        // **The heads the cut held the state of are the heads this card walks** (TF-P02-099): the
        // cut decided the split from the same rule before it allocated, and a card that held its
        // own heads' state alone cannot walk any other head's. A cut that held every head keeps the
        // whole state's addresses.
        match (self.state_heads, heads.as_mut()) {
            (None, _) => {}
            (Some((first, count)), Some(split)) if split.first == first && split.heads == count => {
                split.state_first = first;
            }
            (Some((first, count)), _) => {
                return Err(refused_input(format!(
                    "this card's state was cut for value heads {first}..{} and its passes would \
                     walk {:?}",
                    first + count,
                    heads
                        .as_ref()
                        .map(|split| split.first..split.first + split.heads)
                )));
            }
        }
        // Every layer's share of the feed-forward width: its rows of the gate and up products and
        // the same columns, whole steps, of the down product's contraction. MXFP4 (TF-P02-095 S9,
        // ADR-0049 S24-3): its down share sums the canonical leaves it holds as the one-card product
        // cuts its sum (`product::cut_sum`), so the pair answers what one card does.
        let shares = model
            .layers
            .iter()
            .map(|layer| model.feed_forward_rows(layer, group.rank(), group.ranks()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(residency)?;
        let steps_of = |rows: &Range<usize>| rows.start / BLOCK_COLUMNS..rows.end / BLOCK_COLUMNS;
        // **A shard is an address of its own, read from a base of zero**: a row share is one run of
        // this card's arena, and a contraction share its runs packed one after another — the plane
        // a product over its steps reads (`residency::ShardTensor::step_runs`). Refused, by name,
        // when the arena does not hold the run whole or the runs are not packed together: the cut
        // narrowed it by the same rule, so that is a defect, not a model.
        let weights = &self.weights;
        let absolute = |plane: Plane| -> io::Result<Plane> {
            Ok(Plane {
                offset: weights.run_address(plane.offset, plane.bytes as u64)?,
                // an FP8 row share names its scales' run, which the cut packed apart from its codes
                scales: if plane.kind == Kind::Fp8 && plane.scales != 0 {
                    weights.run_address(plane.scales, 4 * plane.rows as u64)?
                } else {
                    plane.scales
                },
                ..plane
            })
        };
        let contraction = |plane: &Plane, steps: Range<usize>| -> io::Result<Plane> {
            let runs = shard_tensor(plane).step_runs(&steps).map_err(residency)?;
            let first = runs
                .first()
                .ok_or_else(|| refused_input("a contraction share of no runs"))?;
            let start = weights.run_address(first.0, first.1 - first.0)?;
            let mut packed = start;
            for (from, to) in &runs {
                if weights.run_address(*from, to - from)? != packed {
                    return Err(refused_input(format!(
                        "steps {steps:?} of the plane at {} are not one packed run on this card",
                        plane.offset
                    )));
                }
                packed += to - from;
            }
            let kept = usize::try_from(packed - start)
                .map_err(|_| refused_input("a contraction share past a word"))?;
            Ok(Plane {
                offset: start,
                columns: steps.len() * BLOCK_COLUMNS,
                bytes: kept,
                ..*plane
            })
        };
        let canonical_depth = crate::kernels::product::canonical_depth;
        // the word a share's product is told its pieces by, for an MXFP4 plane; no other encoding
        // has a cut
        let canonical = |plane: &Plane, steps: &Range<usize>, depth: u32| -> io::Result<u64> {
            if plane.kind == crate::kernels::resident::Kind::Mxfp4 {
                crate::kernels::product::canonical_word(plane.columns / BLOCK_COLUMNS, steps, depth)
            } else {
                Ok(0)
            }
        };
        let mut cut = Vec::with_capacity(self.layers.len());
        let mut mixers = Vec::with_capacity(self.layers.len());
        // **A routed layer's share of every expert** (ADR-0049 amendment of 2026-12-07): its rows of
        // each expert's gate and up planes and its steps of each down plane, each expert's share
        // packed after the one before (the residency rule kept them in plane order), so the share is
        // a tensor of experts at the stride of one share, the stride the expert products read
        let experts_share = |plane: &Plane,
                             experts: usize,
                             share: &dyn Fn(&Plane) -> io::Result<Plane>|
         -> io::Result<(Plane, usize)> {
            let one = plane.bytes / experts;
            let mut first: Option<Plane> = None;
            for expert in 0..experts {
                let kept = share(&Plane {
                    offset: plane.offset + (expert * one) as u64,
                    bytes: one,
                    ..*plane
                })?;
                match first {
                    None => first = Some(kept),
                    Some(head)
                        if kept.offset == head.offset + (expert * head.bytes) as u64
                            && kept.bytes == head.bytes => {}
                    Some(_) => {
                        return Err(refused_input(format!(
                            "expert {expert}'s share of the expert tensor at {} is not packed after \
                             the one before on this card",
                            plane.offset
                        )));
                    }
                }
            }
            let head = first.ok_or_else(|| refused_input("an expert tensor of no experts"))?;
            Ok((
                Plane {
                    bytes: head.bytes * experts,
                    ..head
                },
                head.bytes,
            ))
        };
        for (index, (layer, rows)) in self.layers.iter().zip(&shares).enumerate() {
            // a routed stream's shared expert, by its own width (`ShardModel::shared_rows`)
            let shared = match (
                self.stream
                    .as_deref()
                    .and_then(|parts| parts.layers.get(index)),
                model.layers.get(index),
            ) {
                (Some(parts), Some(facts)) => {
                    let rows = model
                        .shared_rows(facts, group.rank(), group.ranks())
                        .map_err(residency)?;
                    let [gate, up, down] = parts.shared;
                    Some([
                        absolute(rows_share(&gate, rows.clone())?)?,
                        absolute(rows_share(&up, rows.clone())?)?,
                        contraction(&down, steps_of(&rows))?,
                    ])
                }
                _ => None,
            };
            let (gate, up, down, routed) = match layer.routed {
                Some(routed) => {
                    let experts = routed.experts;
                    let (gate, gate_bytes) = experts_share(&layer.ffn_gate, experts, &|plane| {
                        absolute(rows_share(plane, rows.clone())?)
                    })?;
                    let (up, up_bytes) = experts_share(&layer.ffn_up, experts, &|plane| {
                        absolute(rows_share(plane, rows.clone())?)
                    })?;
                    let (down, down_bytes) = experts_share(&layer.ffn_down, experts, &|plane| {
                        contraction(plane, steps_of(rows))
                    })?;
                    let share = tenta_schedule::mixed::RoutedLayer {
                        width: rows.len(),
                        gate_plane_bytes: gate_bytes,
                        up_plane_bytes: up_bytes,
                        down_plane_bytes: down_bytes,
                        ..routed
                    };
                    super::routed::admit_routed_layer(&self.shape, &share, [&gate, &up, &down])?;
                    (gate, up, down, Some(share))
                }
                None => (
                    absolute(rows_share(&layer.ffn_gate, rows.clone())?)?,
                    absolute(rows_share(&layer.ffn_up, rows.clone())?)?,
                    contraction(&layer.ffn_down, steps_of(rows))?,
                    None,
                ),
            };
            // **The canonical pieces of each contraction share** (ADR-0049 S24-3): a card of a
            // group of 2, 4 or 8 holds whole leaves of the cut one card sums, by the shared rule
            // (an expert plane is `Q4_K` or `Q6_K`, which has no cut)
            let down_cut = canonical(&layer.ffn_down, &steps_of(rows), canonical_depth())?;
            cut.push(FfnShard {
                gate,
                up,
                down,
                down_cut,
                routed,
                shared,
            });
            mixers.push(
                match (heads.as_ref(), layer.qkv, layer.gate, layer.ssm_out) {
                    (Some(split), Some(qkv), Some(gate), Some(out)) => {
                        let state = self.recurrence.state;
                        let key = self.recurrence.key_heads * state;
                        let mine = split.width(state);
                        Some(MixerShard {
                            qk: absolute(rows_of(&qkv, 0, 2 * key)?)?,
                            value: absolute(rows_of(&qkv, 2 * key + split.first * state, mine)?)?,
                            gate: absolute(rows_of(&gate, split.first * state, mine)?)?,
                            out: contraction(&out, split.steps(state))?,
                            out_cut: canonical(&out, &split.steps(state), canonical_depth())?,
                        })
                    }
                    _ => None,
                },
            );
        }
        // **Attention is split by key heads when every full-attention layer can be** (TF-P02-095
        // S13; ADR-0049 slice S24-7): a card then holds only its key heads of the cache, so all or
        // none. This card's key heads are its share (ADR-0049 rule 1 over the key heads) and its
        // query heads the ones that read them; the six- and twelve-head programs exist for the
        // half-precision or FP8 cache of gated heads of 256, six query heads a key head.
        let shape = self.shape;
        // The cut decided it (`splits_cache_by_key_heads`): this card's cache row holds its key
        // heads alone, so its passes must split, and every shard must cut.
        let splits_attention = self.cache_split;
        // **Past a pair the output projection splits by its contraction**: each card projects its
        // heads' columns, and the rank tree adds the partials (`residency::layered_output_splits`, which
        // the shape answers); on a grid (ADR-0049 S24-8) always — each card projects its slice's share
        // of its key-head group's heads, whose slices' records it merged
        let place = self.attention_place.clone();
        let sliced = place.as_ref().is_some_and(|place| place.sliced());
        let output_splits = sliced
            || tenta_tensor_parallel::residency::layered_output_splits(
                &shape_facts(&shape, &self.recurrence),
                group.ranks(),
            );
        let attention: Vec<Option<AttentionShard>> = if splits_attention {
            let share = place
                .clone()
                .ok_or_else(|| refused_input("a split attention with no place"))?;
            let columns = share.output.start * shape.head_dim..share.output.end * shape.head_dim;
            if !columns.start.is_multiple_of(BLOCK_COLUMNS)
                || !columns.end.is_multiple_of(BLOCK_COLUMNS)
            {
                return Err(refused_input(format!(
                    "query columns {columns:?} of a split attention are not whole steps"
                )));
            }
            self.layers
                .iter()
                .map(|layer| match (layer.query, layer.key, layer.value) {
                    (Some(query), Some(key), Some(value)) => {
                        // **the routed engine's query and key are whole on every card** (OLMoE): each is normed over
                        // the whole projection before a head is turned, so the card projects both whole and takes
                        // its own heads' columns after the norm (`Program::CopyColumns`); its values are its heads'
                        let routed = shape_facts(&shape, &self.recurrence).routed();
                        // a query head's rows beside its gate's (a routed head and the reranker's have no gate)
                        let query_rows =
                            if routed || shape_facts(&shape, &self.recurrence).plain_grouped() {
                                shape.head_dim
                            } else {
                                shape.head_dim * 2
                            };
                        let kv_rows = shape.head_dim;
                        let steps = columns.start / BLOCK_COLUMNS..columns.end / BLOCK_COLUMNS;
                        let output_cut = match (output_splits, layer.output.as_ref()) {
                            (true, Some(plane)) => canonical(
                                plane,
                                &steps,
                                crate::kernels::product::attention_output_depth(),
                            )?,
                            _ => 0,
                        };
                        let output = match (output_splits, layer.output.as_ref()) {
                            (false, _) => None,
                            (true, Some(plane)) => Some(contraction(plane, steps.clone())?),
                            (true, None) => {
                                return Err(refused_input(
                                    "a split attention past a pair with no output projection",
                                ));
                            }
                        };
                        // a grid card's projected heads' query and gate rows, a run of its own
                        let gate = if sliced {
                            Some(absolute(rows_of(
                                &query,
                                share.output.start * query_rows,
                                share.output.len() * query_rows,
                            )?)?)
                        } else {
                            None
                        };
                        Ok(Some(AttentionShard {
                            heads: SplitHeads {
                                first_query: share.query.start,
                                query: share.query.len(),
                                key: share.key.len(),
                                first_output: share.output.start,
                                output: share.output.len(),
                                slice: share.slice,
                                slices: share.slices,
                            },
                            query: if routed {
                                absolute(query)?
                            } else {
                                absolute(rows_of(
                                    &query,
                                    share.query.start * query_rows,
                                    share.query.len() * query_rows,
                                )?)?
                            },
                            key: if routed {
                                absolute(key)?
                            } else {
                                absolute(rows_of(
                                    &key,
                                    share.key.start * kv_rows,
                                    share.key.len() * kv_rows,
                                )?)?
                            },
                            value: absolute(rows_of(
                                &value,
                                share.key.start * kv_rows,
                                share.key.len() * kv_rows,
                            )?)?,
                            output,
                            output_cut,
                            gate,
                        }))
                    }
                    _ => Ok(None),
                })
                .collect::<io::Result<_>>()?
        } else {
            Vec::new()
        };
        // the W4A8 prompt mode's tile for the gathered output projection input, which only a
        // pair's split attention gathers into (a prototype); a larger group gathers nothing
        let splits_gather = self.cache_split && !output_splits;
        if let Some(w4a8) = self.w4a8.as_mut().filter(|_| splits_gather) {
            w4a8.allocate_gather(&context)?;
        }
        if let Some(decode) = self.w4a8_decode.as_mut().filter(|_| splits_gather) {
            decode.allocate_gather(&context)?;
        }
        let exchange = exchange_slot_bytes(self.group_width(), hidden);
        // **A grid's merge exchange moves through the same slots** (ADR-0049 S24-8): a card sends
        // each peer of its key-head group the records of the heads that peer projects, for the
        // widest pass its records are cut for; refused by name when they would not fit a slot
        let grid = match place.as_ref().filter(|place| place.sliced()) {
            Some(place) => {
                let places = tenta_tensor_parallel::partition::grid_places(
                    shape.query_heads,
                    shape.kv_heads,
                    shape.head_dim,
                    group.ranks(),
                    place.slices,
                )
                .map_err(|error| refused_input(error.to_string()))?;
                let rows = self.grid.as_ref().map_or(0, |buffers| buffers.rows);
                let outputs: Vec<Range<usize>> = place
                    .group
                    .clone()
                    .map(|rank| places[rank].output.clone())
                    .collect();
                let widest = outputs.iter().map(Range::len).max().unwrap_or(0);
                if (widest * rows * super::GRID_RECORD_BYTES + GRAIN) as u64 > exchange {
                    return Err(refused_input(format!(
                        "a grid card merges {widest} heads of {rows} rows of records and a slot \
                         holds {exchange} bytes"
                    )));
                }
                Some(GridExchange {
                    first_rank: place.group.start,
                    slice: place.slice,
                    query_start: place.query.start,
                    outputs,
                })
            }
            None => None,
        };
        let partial = MemoryBuffer::allocate(&context, exchange, MemoryKind::DeviceData)?;
        let zeros = if self.layers.iter().any(|layer| layer.routed.is_some()) {
            let mut zeros = MemoryBuffer::allocate(&context, exchange, MemoryKind::DeviceData)?;
            zeros.zero()?;
            Some(zeros)
        } else {
            None
        };
        let received = ReceiveSlots::open(&context, group, cards, exchange)?;
        // **The rank tree's adds and intermediate sums** (ADR-0049 rule 2), a group past the pair's
        // alone: `N − 2` sums one exchange wide, the root's two operands added to the stream
        let residency_error =
            |error: tenta_tensor_parallel::TensorParallelError| refused_input(error.to_string());
        let adds: Arc<[TreeAdd]> = rank_tree_adds(group.ranks())
            .map_err(residency_error)?
            .into();
        let tree = match group.ranks() {
            2 => None,
            ranks => Some(MemoryBuffer::allocate(
                &context,
                exchange * (ranks as u64 - 2),
                MemoryKind::DeviceData,
            )?),
        };
        // **The head is split by its rows when it is a tiled `Q4_K`, `Q6_K`, BF16 or FP8 plane whose
        // shares are whole tiles** (FP8 since TF-P02-139: a row's logit is its codes times its own
        // scale over the token's codes, and every card quantizes the same whole normalized row) (ADR-0049 rule 1 over the head's tiles; halves on a pair): each
        // card computes its share of a row of logits, writes it into its own buffer of whole rows
        // and every other card's, and the argmax and the host copy read the whole row as they
        // always did. A row of the head depends on its own weights alone, so every logit is the
        // one a card computing the whole head writes, whatever the group's size.
        let splits_head = head_splits(&self.head, self.vocabulary, group.ranks());
        let logits_bytes = head_logits_bytes(self.vocabulary);
        let head = splits_head
            .then(|| -> io::Result<_> {
                let rows = head_share(&self.head, group)?;
                let plane = rows_share(&self.head, rows.clone())?;
                // every other card writes its share into this buffer: mapped into each other card
                // of this process once, however many of its ranks run there (emulated ranks); a
                // rank in another plugin instance writes it through the member's link, into host
                // memory the link holds (ABI 25)
                let (logits, held) = match cards.link() {
                    Some(link) if cards.any_remote() => {
                        let remote: Vec<usize> = link.remote_ranks();
                        let others = other_cards(&context, group, cards);
                        (
                            link.receive_region(
                                group.rank(),
                                &remote,
                                LOGITS_REGION,
                                logits_bytes,
                                &others,
                            )?,
                            None,
                        )
                    }
                    _ => {
                        let logits = ManuallyDrop::new(MemoryBuffer::allocate(
                            &context,
                            logits_bytes,
                            MemoryKind::DeviceData,
                        )?);
                        for card in other_cards(&context, group, cards) {
                            crate::kernels::group::map_into_card(&logits, &context, card)?;
                        }
                        (logits.va(), Some(logits))
                    }
                };
                let half = HeadHalf {
                    plane,
                    start: (rows.start * 4) as u64,
                    bytes: rows.len() * 4,
                    logits,
                    peer_logits: [0; HEAD_PEERS],
                    peers: 0,
                };
                Ok((half, held))
            })
            .transpose()?;
        // A pass's handoffs, then the two a split draft makes (`DraftLink`); a page of them a chained
        // greedy pass in flight (ABI 44 group 41)
        let signals = signal_bank(
            &context,
            CHAIN_BANKS * bank_signals(self.layers.len(), grid.is_some(), true),
            group,
            cards,
        )?;
        // **the in-kernel handoff's block** (`tenta_tensor_parallel::flags`), mapped into every card of the group this
        // process runs; a group with a remote rank hands off through the link
        let flag_block = if cards.any_remote() {
            None
        } else {
            Some(Arc::new(FlagBlock::open(&context, group, cards)?))
        };
        let answer = TensorPeer {
            rank: group.rank(),
            signals: signals.va(),
            // the routed block's exchange hands off through the flags inside the persistent program; every other
            // through its signals (the flags launched alone measured no faster here)
            flags: flag_block.as_ref().map_or(0, |block| block.va()),
            received: received.addresses(),
            roads: received.roads(),
            logits: head.as_ref().map_or(0, |(half, _)| half.logits),
        };
        // **The remote road** (ABI 25): an outbox a remote rank and its proxy bank, cut over the
        // same bank this card's own signals are
        let remote = match cards.link() {
            Some(link) if cards.any_remote() => Some(RemoteSide::cut(
                link,
                group.rank(),
                exchange,
                head.is_some().then_some(logits_bytes),
                bank_signals(self.layers.len(), grid.is_some(), true),
            )?),
            _ => None,
        };
        let answers = cards
            .link()
            .map_or(group.rank() == 0, |link| link.local().start == group.rank());
        let trace_gate = if segment_trace() {
            let mut gate = MemoryBuffer::allocate(&context, 64, MemoryKind::HostData)?;
            gate.zero()?;
            gate.write_u64_volatile(0, SIGNAL_KIND_USER)?;
            Some(gate)
        } else {
            None
        };
        self.tensor = Some(TensorState {
            group,
            layers: cut,
            mixers,
            heads,
            attention,
            head,
            partial,
            zeros,
            _received: received,
            signals,
            map: None,
            chain_map: None,
            peer_logits: [0; HEAD_PEERS],
            peers: 0,
            tree,
            adds,
            exchange_bytes: exchange,
            meeting: None,
            trace_gate,
            frames: 0,
            grid,
            exchange: ExchangeChoice::unmeasured(group.ranks()),
            remote,
            answers,
            flag_block,
        });
        // **a group over a grid reads the host store in place**; a member of a group across plugin
        // instances keeps its ring: a copy into a reused bank waits on this card's own handoff
        // signal (its bank, lowered by this card's queue when the attention segment that read the
        // bank retires, before the link's sender forwards it), never on a remote rank's proxy
        if self
            .tensor
            .as_ref()
            .is_some_and(|state| state.grid.is_some())
        {
            self.drop_kv_ring();
        }
        Ok(answer)
    }

    /// **Sets the group's handoff signals a failed streamed pass's copies poll to the ring's released
    /// value** (`kv_stream::RING_RELEASED`): the copy queue's not-equal poll goes on, and no peer's gate
    /// on them opens. A signal outside this card's bank is left alone.
    pub(super) fn release_kv_handoffs(&mut self, signals: &[u64]) {
        let Some(state) = self.tensor.as_mut() else {
            return;
        };
        let base = state.signals.va();
        for signal in signals {
            if let Some(offset) = signal
                .checked_sub(base)
                .and_then(|at| usize::try_from(at).ok())
            {
                let _ = state
                    .signals
                    .write_u64_volatile(offset + 8, super::kv_stream::RING_RELEASED);
            }
        }
    }

    /// **Whether this card's passes may stream through the KV ring** (`kv_stream`): one whole card,
    /// or a rank of a tensor group (in this process or a member of one across plugin instances)
    /// that holds no grid.
    pub(super) fn tensor_streams_kv(&self) -> bool {
        self.tensor
            .as_ref()
            .is_none_or(|state| state.grid.is_none())
    }

    /// This card's rank in a tensor-parallel group, if it is in one.
    #[must_use]
    pub fn tensor_rank(&self) -> Option<usize> {
        self.tensor.as_ref().map(|state| state.group.rank())
    }

    /// The size of this card's tensor-parallel group, if it is in one.
    #[must_use]
    pub fn tensor_ranks(&self) -> Option<usize> {
        self.tensor.as_ref().map(|state| state.group.ranks())
    }

    /// **This card's part of a draft split over the group**, when the group is connected and its
    /// head is split (see [`DraftLink`]; a pair since TF-P02-095 S12, any group since ADR-0049
    /// slice S24-10). The drafter's own tile signal is raised when its tile has landed on every
    /// helper; each helper's head signal when its share of the logits has landed on the drafter.
    pub(super) fn draft_link(&self) -> Option<DraftLink> {
        let state = self.tensor.as_ref()?;
        // a split draft across plugin instances is not written (ADR-0049 S24-13b): a remote rank's
        // draft tiles and head shares would need their own transfers; the drafter attaches to no
        // member (refused by name in the plugin)
        if state.remote.is_some() {
            return None;
        }
        let (map, _) = (state.map.as_ref()?, state.meeting.as_ref()?);
        let (half, _) = state.head.as_ref()?;
        let (rank, ranks) = (state.group.rank(), state.group.ranks());
        let peer_logits = &state.peer_logits[..state.peers.min(HEAD_PEERS)];
        if state.peers + 1 != ranks || ranks > MAX_GROUP_CARDS || peer_logits.contains(&0) {
            return None;
        }
        let first = ((state.layers.len() * EXCHANGES + 1) * SIGNAL_STRIDE) as u64;
        let mut banks = [0; MAX_GROUP_CARDS];
        for (at, bank) in banks.iter_mut().zip(map.banks.iter()) {
            *at = bank + first;
        }
        banks[rank] = state.signals.va() + first;
        DraftLink::of(
            (rank, ranks),
            HeadHalf {
                peer_logits: state.peer_logits,
                peers: state.peers,
                ..*half
            },
            (&map.slot_from, &map.slot_on),
            banks,
        )
    }

    /// **Whether a split DSpine draft of `compact` proposal rows fits this card's buffers** (TF-P02-104
    /// S4): a helper's logits of its share of the rows in its buffer of whole rows of a split pass, and
    /// the drafter's two tiles and a helper's scratch in a tile slot.
    pub(super) fn dspine_split_fits(&self, compact: usize, share_rows: usize) -> bool {
        self.tensor.as_ref().is_some_and(|state| {
            compact * share_rows <= HEAD_SPLIT_SELECTED * self.vocabulary
                && crate::kernels::dspine::split_slot_bytes(self.shape.hidden)
                    <= state.exchange_bytes
        })
    }

    /// **Whether a draft's head is split over this card's group** ([`Self::draft_link`]), for the
    /// line the plugin prints when a drafter attaches.
    #[must_use]
    pub fn draft_splits_head(&self) -> bool {
        self.draft_link().is_some()
    }

    /// **Arms this card's draft signals and meets the other cards**, so no card waits on a signal
    /// another has not yet armed for this draft.
    pub(super) fn draft_meet(&mut self, link: &DraftLink) -> io::Result<()> {
        let state = self
            .tensor
            .as_mut()
            .ok_or_else(|| refused_input("a split draft on an engine that is no tensor group"))?;
        let first =
            usize::try_from(link.raise(0) - state.signals.va()).map_err(io::Error::other)?;
        for signal in 0..DRAFT_SIGNALS {
            if link.raises(signal) {
                state
                    .signals
                    .write_u64_volatile(first + signal * SIGNAL_STRIDE + 8, 1)?;
            }
        }
        state
            .meeting
            .as_ref()
            .ok_or_else(|| refused_input("a split draft on an unconnected tensor group"))?
            .wait()
    }

    /// Lowers this card's draft signals, so a card waiting on one moves on after a failed draft.
    pub(super) fn draft_release(&mut self, link: &DraftLink) {
        if let Some(state) = self.tensor.as_mut()
            && let Ok(first) = usize::try_from(link.raise(0) - state.signals.va())
        {
            for signal in 0..DRAFT_SIGNALS {
                if link.raises(signal) {
                    let _ = state
                        .signals
                        .write_u64_volatile(first + signal * SIGNAL_STRIDE + 8, 0);
                }
            }
        }
    }

    /// **A helper's share of a split draft's head** (see [`DraftLink`]): once the drafter's tile
    /// has landed, this card's share of the head over its `compact` rows, and its share of each of
    /// the first `scanned` rows copied into the drafter's buffer of whole rows. Rank zero also runs
    /// its half of every drafter layer's feed-forward first, when `mlp_rows` names the split.
    pub fn draft_assist(
        &mut self,
        scanned: usize,
        compact: usize,
        mlp_rows: Option<usize>,
        walks: bool,
    ) -> io::Result<()> {
        self.draft_assist_on(None, scanned, compact, mlp_rows, walks, false)
    }

    /// **[`Self::draft_assist`], run ahead or not** (TF-P02-095 S17): run ahead, its plan is left
    /// on the card for the next submission to wait for.
    ///
    /// **On a rank of a DSpine drafter split over the group** (TF-P02-104 S4) `draft` names the
    /// draft's requests and the proposals asked: the card runs its own layers first (its key heads,
    /// its rings and its share of the MLP, cut at each of a layer's two sums, where it raises the
    /// exchange's signal and waits for every other card's), then its share of the head as before.
    pub(crate) fn draft_assist_on(
        &mut self,
        draft: Option<(&[crate::kernels::dflash::DraftRequest], usize)>,
        scanned: usize,
        compact: usize,
        mlp_rows: Option<usize>,
        walks: bool,
        ahead: bool,
    ) -> io::Result<()> {
        // **The helper admits what the drafter's card chose** (`draft_split_rows`): a DSpine share by
        // the DSpine split's own bound (window a49-dspine-accept2: four whole blocks are 64 rows,
        // past a DFlash split's tile of 32, and the refusal fenced the group), a DFlash share by
        // its tile
        let link = self
            .draft_link()
            .filter(|link| {
                !link.drafts()
                    && split_assist_admits(scanned, compact, link.rows, walks)
                    && (!walks || self.dspine_split_fits(compact, link.head.plane.rows))
            })
            .ok_or_else(|| refused_input("a split draft's helper without its link"))?;
        if mlp_rows.is_some() && (self.drafter_mlp.is_none() || link.mlp.is_none()) {
            return Err(refused_input(
                "a split feed-forward on a card that holds no halves of it",
            ));
        }
        // Everything that can refuse is asked before the meeting: once this card has met the
        // other, every way out releases the signals the other waits on.
        let head_base = self.weights.base_for(self.head.offset)?;
        // **A rank of a split DSpine drafter plans its layers before the meeting**, so a refusal
        // leaves the other cards unawaited; a plan that refuses leaves the seats without a drafter
        // context, as any failed draft does
        let layers = if self.drafts_split_only() {
            let Some((requests, want)) = draft.filter(|_| walks) else {
                return Err(refused_input(
                    "a rank of a split DSpine drafter helps a draft without its requests",
                ));
            };
            let embed = self.draft_embed()?;
            let planned = self
                .drafter
                .as_deref_mut()
                .and_then(crate::kernels::drafter::Drafter::dspine_mut)
                .ok_or_else(|| refused_input("a split DSpine rank without its drafter"))
                .and_then(|spine| spine.draft_plan(requests, want, embed, None, None));
            match planned {
                Ok(planned) => Some((planned, requests)),
                Err(error) => {
                    self.draft_forget(requests);
                    return Err(error);
                }
            }
        } else {
            None
        };
        let forget = |engine: &mut Self| {
            if let Some((_, requests)) = layers.as_ref() {
                engine.draft_forget(requests);
            }
        };
        crate::kernels::round_clock::mark("engine.assist.enter", 100 + link.rank);
        self.draft_meet(&link)?;
        crate::kernels::round_clock::mark("engine.assist.met", 100 + link.rank);
        let half = link.head;
        // **A DSpine draft's share** (TF-P02-104 S4): this card's share of the head over the
        // drafter's two tiles, its slices' candidates and their base logits, into its region of the
        // drafter's buffer; one segment, waiting for the tiles and raising the head's signal
        let walk_share = walks
            .then(|| {
                let region = link.drafter_logits()
                    + (link.rank * crate::kernels::dspine::DSPINE_SHARE_REGION) as u64;
                // the head in two stages where this card holds the MXFP4 copy of its share
                let (copy, copy_base) = self.draft_head_plane(&half.plane, head_base);
                let coarse =
                    crate::kernels::dspine::CoarseHead::covering(&half.plane, copy, copy_base);
                crate::kernels::dspine::assist_plan(
                    &half.plane,
                    head_base,
                    coarse.as_ref(),
                    link.tile,
                    half.logits,
                    region,
                    (scanned, compact),
                    self.shape.hidden,
                )
            })
            .transpose();
        let walk_share = match walk_share {
            Ok(share) => share,
            Err(error) => {
                self.draft_release(&link);
                forget(self);
                return Err(error);
            }
        };
        // **The first card's halves of every layer's feed-forward**, each layer two segments: the
        // gate and up halves and the gated activation into both cards' tiles once the second
        // card's input tile has landed, then the down projection's first rows into the second
        // card's output once the second card's half of the activation has landed.
        // the plans of the segments, in `dflash::helper_segment_signals`' order (review L1)
        let mut segments: Vec<Vec<Dispatch>> = Vec::new();
        let mut mlp_layers = 0;
        if let (Some(rows), Some(shard), Some(mlp)) =
            (mlp_rows, self.drafter_mlp.as_ref(), link.mlp)
        {
            let (base, layers) = shard.planes();
            mlp_layers = layers.len();
            let feed = (self.working.core.feed_a.va(), self.working.core.feed_b.va());
            let hidden = self.shape.hidden;
            for [gate, up, down] in layers {
                let mut up_product = gemm(up, feed.1, mlp.input, base, rows);
                up_product.barrier = false;
                // each half at the whole tile's group stride (S20: drafts of several groups)
                let tile_width = 2 * shard.half;
                let mut mirrored = crate::kernels::dflash::silu_into_tile(
                    mlp.peer_silu,
                    feed.0,
                    feed.1,
                    shard.half,
                    rows,
                    tile_width,
                );
                mirrored.barrier = false;
                segments.push(vec![
                    gemm(gate, feed.0, mlp.input, base, rows),
                    up_product,
                    crate::kernels::dflash::silu_into_tile(
                        mlp.silu, feed.0, feed.1, shard.half, rows, tile_width,
                    ),
                    mirrored,
                ]);
                segments.push(vec![with_output_stride(
                    gemm(down, mlp.projected, mlp.silu, base, rows),
                    hidden,
                )]);
            }
        }
        if let Some(share) = walk_share {
            segments.push(share);
        } else {
            let (plane, base) = self.draft_head_plane(&half.plane, head_base);
            let mut plan = vec![with_output_stride(
                gemm(&plane, half.logits + half.start, link.tile, base, compact),
                self.vocabulary,
            )];
            // the lossy decode mode reranks this card's half of the rows read (TF-P02-095 S19)
            let reranked = self
                .rerank_head(&half.plane, head_base)
                .and_then(|rerank| rerank.plan(half.logits + half.start, link.tile, scanned));
            // **Without a rerank the product writes this card's share into the drafter's rows as it
            // writes its own** (TF-P02-095 S22; one mirror, the drafter's, in a group of any size), and
            // the copies after it go
            let drafter_logits = link.drafter_logits();
            let rows: Vec<usize> = (0..scanned).collect();
            let mirrored = reranked.is_none() && head_mirrors(plan[0].program, &rows);
            if mirrored {
                mirror_rows(&mut plan[0], drafter_logits + half.start, scanned);
            }
            if let Some(reranked) = reranked {
                plan.extend(reranked);
            }
            for row in (0..scanned).filter(|_| !mirrored) {
                let at = (row * self.vocabulary * 4) as u64 + half.start;
                plan.push(Dispatch {
                    program: Program::CopyFlat,
                    barrier: row == 0 || row + 1 == scanned,
                    workgroups: (half.bytes / COPY_QUAD_BYTES).div_ceil(COPY_QUADS_PER_WORKGROUP)
                        as u32,
                    arguments: vec![
                        (0, drafter_logits + at),
                        (8, half.logits + at),
                        (16, (half.bytes / COPY_QUAD_BYTES) as u64),
                    ],
                });
            }
            segments.push(plan);
        }
        let signals = crate::kernels::dflash::helper_segment_signals(mlp_layers, mlp_layers > 0);
        // **The split DSpine rank's layers first**, a segment between each two of its exchange cuts
        // (each raising this card's signal of the exchange and the next waiting for every other
        // card's), as the drafter's card enqueues its own (`submit_draft`)
        let mut linked: Vec<(Vec<Dispatch>, Option<usize>, Option<usize>)> = Vec::new();
        if let Some(((plan, cuts), _)) = layers.as_ref() {
            let mut start = 0;
            let mut wait = None;
            for cut in cuts {
                if cut.at > start {
                    linked.push((plan[start..cut.at].to_vec(), wait, cut.raise));
                }
                start = cut.at;
                wait = cut.wait;
            }
            linked.push((plan[start..].to_vec(), wait, None));
        }
        for (mut plan, (wait, raise)) in segments.into_iter().zip(signals) {
            // the gated activations' slices widened as a verify pass's are (S22)
            super::widen_single_group_tiles(&mut plan);
            linked.push((plan, wait, raise));
        }
        let last = linked.len() - 1;
        let mut block = 0;
        let mut submitted = Ok(0);
        for (index, (plan, wait, raise)) in linked.iter().enumerate() {
            submitted = self.runner.enqueue_linked(
                plan,
                block,
                &wait.map(|signal| link.wait(signal)).unwrap_or_default(),
                raise.map(|signal| link.raise(signal)).as_slice(),
                index == last,
            );
            if submitted.is_err() {
                break;
            }
            block += plan.len();
        }
        let submitted = submitted.and_then(|submitted| {
            if ahead {
                self.runner.leave_pending(submitted);
                Ok(())
            } else {
                self.runner
                    .wait_enqueued(submitted, Duration::from_secs(120))
            }
        });
        if submitted.is_err() {
            // The drafter waits for this card's share: release it so its queue moves on.
            self.draft_release(&link);
            forget(self);
        }
        submitted
    }

    /// **Whether this card's group lets a packed prompt pass answer what each chunk's own pass
    /// answers** (TF-P02-100; every group size, TF-P02-104): one card; or a group in one process,
    /// with no grid, no remote rank and no compressed exchange — every group sums its partials by
    /// the rank tree in one order whatever the pass's width (two-shot, chosen by the width, answers
    /// one-shot's bits), and the E4M3 exchange, which is chosen by the pass's width, would quantize a
    /// packed run's partials otherwise than its own pass did.
    pub(super) fn tensor_packs_prompts(&self) -> bool {
        let exchange_fp8 = self.precision.config().decode_level() >= 2;
        self.tensor
            .as_ref()
            .is_none_or(|state| state.grid.is_none() && state.remote.is_none() && !exchange_fp8)
    }

    /// **Whether a rank of this card's group runs in another plugin instance** (ABI 25 group 27):
    /// a member of a group across processes, whose other ranks' hosts a call's staged image rows
    /// never reach (ABI 38). `false` for one card and for a group whose every rank is this
    /// process's.
    pub(super) fn tensor_crosses_processes(&self) -> bool {
        self.tensor
            .as_ref()
            .is_some_and(|state| state.remote.is_some())
    }

    /// **Whether this card answers the rows a step selects** (TF-P02-095 S12): one card alone does,
    /// and of a tensor-parallel group only the first, whose rows the plugin hands back; the other
    /// computes the same rows and leaves them on the card.
    #[must_use]
    pub fn answers_rows(&self) -> bool {
        self.tensor.as_ref().is_none_or(|state| state.answers)
    }

    /// **Connects this card to the others** with the addresses every card answered (in rank
    /// order, this card's own included) and the meeting every card crosses.
    ///
    /// # Errors
    ///
    /// Refused when [`Self::tensor_prepare`] has not run, or the answers or the meeting are not of
    /// this card's group.
    pub fn tensor_connect(
        &mut self,
        peers: &[TensorPeer],
        meeting: Arc<TensorMeeting>,
    ) -> io::Result<()> {
        let state = self
            .tensor
            .as_mut()
            .ok_or_else(|| refused_input("tensor_prepare has not run on this engine"))?;
        if meeting.parties() != state.group.ranks() {
            return Err(refused_input("a meeting of another number of cards"));
        }
        // a pass's handoffs, the head's last; a split draft's follow them in the bank (`DraftLink`),
        // and a grid's merges follow those (ADR-0049 S24-8): the map names every signal the bank
        // holds, and the draft's are never cut
        // and the two-shot gathers follow those (S24-9; a pair's too, used only when a two-shot is
        // forced on it)
        let gathers = true;
        // a rank in another plugin instance is this card's view of it (ABI 25)
        let overlaid;
        let peers = match state.remote.as_ref() {
            Some(remote) => {
                overlaid = remote.overlay(peers);
                overlaid.as_slice()
            }
            None => peers,
        };
        let map = ExchangeMap::of(
            state.group,
            peers,
            if state.grid.is_some() || gathers {
                bank_signals(state.layers.len(), state.grid.is_some(), gathers)
            } else {
                state.layers.len() * EXCHANGES + 1
            },
        )?;
        // every other card's buffer of whole logits rows, in rank order
        let mut peer_logits = [0; HEAD_PEERS];
        let mut count = 0;
        for (slot, peer) in peer_logits.iter_mut().zip(state.group.peers()) {
            *slot = peers[peer].logits;
            count += 1;
        }
        state.peer_logits = peer_logits;
        state.peers = count;
        // **A group's chained passes on the bank's second page** (ABI 44 group 41; every group size,
        // TF-P02-104): every card's answer with its bank one page on, the same slots; a page is the
        // whole bank's signals, a two-shot all-gather's past a pair included
        state.chain_map = if state.grid.is_some() || state.remote.is_some() {
            None
        } else {
            let page = (bank_signals(state.layers.len(), false, gathers) * SIGNAL_STRIDE) as u64;
            let shifted: Vec<TensorPeer> = peers
                .iter()
                .map(|peer| TensorPeer {
                    signals: peer.signals + page,
                    ..peer.clone()
                })
                .collect();
            Some(Arc::new(ExchangeMap::of(
                state.group,
                &shifted,
                if gathers {
                    bank_signals(state.layers.len(), false, gathers)
                } else {
                    state.layers.len() * EXCHANGES + 1
                },
            )?))
        };
        // the peers' flag blocks into this card's table, where every card answered one on the peer road
        if let (Some(block), Some(road)) = (state.flag_block.as_ref(), map.flags()) {
            block.set_peers(road);
        }
        state.map = Some(Arc::new(map));
        state.meeting = Some(meeting);
        Ok(())
    }

    /// **The group's fence by name where a flag wait of this card failed** (`tenta_tensor_parallel::flags`): a wait
    /// that outlasted its budget or read a failed peer's record; `None` while none stands.
    pub(super) fn tensor_flag_refusal(&self) -> Option<io::Error> {
        let state = self.tensor.as_ref()?;
        state
            .flag_block
            .as_ref()?
            .refusal(state.group.rank())
            .map(io::Error::other)
    }

    /// **Why this card cannot run a chained greedy pass of its group now** (ABI 44 group 41);
    /// `None` when it can: a connected group of any size in one process, with no grid, no remote
    /// rank and no diagnostic that reads the signals between passes.
    pub(super) fn tensor_chain_refusal(&self) -> Option<&'static str> {
        let state = self.tensor.as_ref()?;
        if state.chain_map.is_none() || state.map.is_none() || state.meeting.is_none() {
            return Some(
                "this tensor group chains no greedy step (a group in one process without a grid only)",
            );
        }
        if state.trace_gate.is_some()
            || crate::diagnostics::on(crate::diagnostics::Instrument::TpCensus)
        {
            return Some("a tensor diagnostic reads the signals between passes");
        }
        None
    }

    /// **The startup measurement's view of this card** (ADR-0049 slice S24-9): its runner, bank,
    /// addresses, meeting, partial and tree scratch, once the group is connected.
    fn probe_card(&mut self) -> io::Result<crate::kernels::group::ProbeCard<'_>> {
        let runner = &mut self.runner;
        let state = self
            .tensor
            .as_mut()
            .ok_or_else(|| refused_input("tensor_prepare has not run on this engine"))?;
        let (Some(map), Some(meeting)) = (state.map.as_deref(), state.meeting.as_deref()) else {
            return Err(refused_input("a probe of a group that is not connected"));
        };
        let layers = state.layers.len();
        Ok(crate::kernels::group::ProbeCard {
            runner,
            signals: &mut state.signals,
            map,
            meeting,
            partial: state.partial.va(),
            tree: state.tree.as_ref().map_or(0, MemoryBuffer::va),
            stride: state.exchange_bytes,
            adds: &state.adds,
            exchanges: layers * EXCHANGES,
            gathers: Some(gather_exchange(layers, state.grid.is_some())),
            slot_bytes: state.exchange_bytes,
            // a member's all-reduces cross to its remote ranks (ABI 25, ADR-0049 slice S24-13b)
            remote: state
                .remote
                .as_ref()
                .map(|remote| remote.cuts(state.group.rank())),
        })
    }

    /// **The rows of a prompt chunk's pass this card runs tensor-parallel**: what the startup
    /// measurement times a prompt chunk's exchange at (ADR-0049 S24-9); a routed stream's wider passes
    /// ([`Self::group_width`]) take the same choice.
    #[must_use]
    pub fn tensor_widest_rows(&self) -> usize {
        max_tensor_width(self.chunk())
    }

    /// **The widest pass this card runs tensor-parallel** ([`group_width`]): a routed stream's engine pass, else a
    /// chunk's.
    pub(super) fn group_width(&self) -> usize {
        group_width(
            self.chunk(),
            self.shape.stream.is_some().then_some(self.pass),
        )
    }

    /// **`rounds` all-reduces of `rows` rows by `algorithm`, timed on this card** (ADR-0049 S24-9,
    /// the startup measurement): every card of the group calls it alike. `None` when two-shot
    /// cannot cut the width.
    ///
    /// # Errors
    ///
    /// A group that is not connected, a width past the slots, a broken meeting, the device's own
    /// failure.
    pub fn tensor_probe_exchange(
        &mut self,
        rows: usize,
        algorithm: ExchangeAlgorithm,
        rounds: usize,
    ) -> io::Result<Option<Duration>> {
        let elements = rows * self.shape.hidden;
        self.probe_card()?
            .time_all_reduces(elements, algorithm, rounds)
    }

    /// **A timed ping-pong of `rows` rows between ranks `pair`** (ADR-0049 S24-9, the startup link
    /// measurement): every card of the group calls it alike; the pair's first rank answers the
    /// bytes a hop carried and the time.
    ///
    /// # Errors
    ///
    /// As [`Self::tensor_probe_exchange`], or ranks that are not two of the group.
    pub fn tensor_probe_round_trips(
        &mut self,
        pair: (usize, usize),
        rows: usize,
        trips: usize,
        meeting: Option<&TensorMeeting>,
    ) -> io::Result<Option<(usize, Duration)>> {
        let bytes = rows * self.shape.hidden * 4;
        let mut card = self.probe_card()?;
        // **A member's cards meet alone for a pair of its own** (ADR-0049 slice S24-13b): no
        // remote rank takes part in it
        if let Some(meeting) = meeting {
            card.meeting = meeting;
        }
        Ok(card
            .time_round_trips(pair, bytes, trips)?
            .map(|time| (bytes, time)))
    }

    /// **Whether two-shot can cut a pass of `rows` rows on this card's group** (S24-9 review L5):
    /// what the startup line's choice is narrowed by, so it names what runs.
    #[must_use]
    pub fn tensor_two_shot_cuts(&self, rows: usize) -> bool {
        self.tensor.as_ref().is_some_and(|state| {
            TwoShot::of(state.group, rows * self.shape.hidden).is_ok_and(|two| two.is_some())
        })
    }

    /// **Whether this card's group sends the lossy decode mode's partials as E4M3** (S19 for a pair,
    /// ADR-0049 S24-9 past it): the plan's `tensor-parallel-exchange` row runs on this group's size
    /// — what the composition's exchange precision answers (ABI 24 group 26).
    #[must_use]
    pub fn tensor_exchange_compressed(&self) -> bool {
        self.tensor.as_ref().is_some_and(|state| {
            self.precision
                .config()
                .exchange_runs_on(state.group.ranks())
        })
    }

    /// **Whether this card's group sends its partials as BF16** (TF-P02-104, the pair's default
    /// since the owner decision of 2026-11-08): the plan's wire on a pair that does not run the
    /// E4M3 exchange, which the composition's exchange precision answers (ABI 24 group 26).
    #[must_use]
    pub fn tensor_exchange_bf16(&self) -> bool {
        self.tensor.as_ref().is_some_and(|state| {
            self.precision
                .config()
                .exchange_bf16_runs_on(state.group.ranks())
        })
    }

    /// **Sets the exchange algorithm of each pass width** the host chose for every card of the
    /// group (ADR-0049 S24-9).
    ///
    /// # Errors
    ///
    /// Refused for a choice made for another group size, or before `tensor_prepare`.
    pub fn tensor_set_exchange(&mut self, choice: ExchangeChoice) -> io::Result<()> {
        let state = self
            .tensor
            .as_mut()
            .ok_or_else(|| refused_input("tensor_prepare has not run on this engine"))?;
        if choice.ranks() != state.group.ranks() {
            return Err(refused_input(format!(
                "an exchange chosen for {} cards on a group of {}",
                choice.ranks(),
                state.group.ranks()
            )));
        }
        state.exchange = choice;
        Ok(())
    }

    /// **Breaks this card's meeting with the other and releases the signals the other waits on**, so
    /// that a card that failed a pass does not leave the other's queue stopped at a gate for good.
    pub fn tensor_break_up(&mut self) {
        // **every turn to the host lowered first** (ABI 79): a rank held at a turn its rows will never reach goes on
        self.let_go_every_turn();
        if let Some(state) = self.tensor.as_mut() {
            // every page of the bank, a chained pass's included (ABI 44 group 41)
            crate::kernels::group::release_bank(
                &mut state.signals,
                CHAIN_BANKS * bank_signals(state.layers.len(), state.grid.is_some(), true),
                state.meeting.as_deref(),
            );
            // **every peer's flag wait ends on this card's failure record** (`tenta_tensor_parallel::flags`)
            if let Some(block) = state.flag_block.as_ref() {
                block.break_up(state.group.rank());
            }
            // **A member releases every remote peer too** (ABI 25): its own proxies lowered, every
            // remote rank told, the link broken, so no queue or thread anywhere waits on this card
            if let Some(remote) = state.remote.as_ref() {
                remote.link.release(&format!(
                    "rank {} of the tensor-parallel group failed a word",
                    state.group.rank()
                ));
            }
        }
    }

    /// **The bytes one row of a partial takes** (`f32` of the hidden width): what a startup ping of a
    /// pair across plugin instances carries a row (ABI 25).
    pub(crate) const fn tensor_row_bytes(&self) -> usize {
        self.shape.hidden * 4
    }

    /// **This card's bank of handoff signals' first signal**, which a member's sender reads its
    /// cuts' signals at (ABI 25); `None` before the group is prepared.
    pub(crate) fn tensor_bank(&self) -> Option<u64> {
        self.tensor.as_ref().map(|state| state.signals.va())
    }

    /// **The query and key heads this card attends**, when the model runs tensor-parallel and
    /// attention is split by key heads (TF-P02-095 S13): what every plan that reads or writes the
    /// attention's staging or the cache has to agree on.
    pub(super) fn attention_heads(&self) -> Option<(usize, usize)> {
        self.tensor
            .as_ref()
            .filter(|state| state.map.is_some() && state.meeting.is_some())
            .and_then(|state| state.attention.iter().flatten().next())
            .map(|shard| (shard.heads.query, shard.heads.key))
    }

    /// **The value heads this card owns of the state, whether or not a pass is armed** (ADR-0053):
    /// what a recurrent snapshot of a seat copies on this card. `None` when the card walks every
    /// head (one card, or a recurrence kept whole on every card).
    pub(super) fn owned_heads(&self) -> Option<(usize, usize)> {
        self.tensor
            .as_ref()
            .and_then(|state| state.heads.as_ref())
            .map(|split| (split.first, split.heads))
    }

    /// The value heads this card walks, when the model runs tensor-parallel and the recurrence is
    /// split by heads: what every plan that reads or writes the recurrent output has to agree on.
    pub(super) fn head_split(&self) -> Option<HeadSplit> {
        self.tensor
            .as_ref()
            .filter(|state| state.map.is_some() && state.meeting.is_some())
            .and_then(|state| state.heads.clone())
    }

    /// **Whether a pass of `width` rows runs tensor-parallel**, asked without arming anything: what
    /// a card that holds its shards alone (`sharded`, ADR-0049 slice S24-4) needs of every pass
    /// before a token is uploaded.
    pub(super) fn runs_tensor_parallel(&self, width: usize) -> bool {
        self.tensor.as_ref().is_some_and(|state| {
            state.map.is_some() && state.meeting.is_some() && width <= self.group_width()
        })
    }

    /// **Whether this card's attention output projection splits by its contraction in a group of `ranks`**, as the
    /// residency's one answer reads this engine's shape (`residency::layered_output_splits`).
    #[must_use]
    pub fn output_splits(&self, ranks: usize) -> bool {
        tenta_tensor_parallel::residency::layered_output_splits(
            &shape_facts(&self.shape, &self.recurrence),
            ranks,
        )
    }

    /// **How this card of a group of `ranks` lays its attention out**, as the startup line names it
    /// (ADR-0049 slices S24-7, S24-8): `Ok((key heads, slices))` when it caches its share of the key
    /// heads alone (one slice) or its key-head group's for a grid's slice, or
    /// the reason the residency rule keeps it whole on every card — `attention-form` when the rule
    /// would split a shape whose attention form this engine has no split program for (the cut
    /// keeps it whole, and the host's charge follows the cut).
    pub fn attention_layout(&self, ranks: usize) -> Result<(usize, usize), &'static str> {
        if let Some((_, key_heads)) = self.attention_heads() {
            let slices = self
                .attention_place
                .as_ref()
                .map_or(1, |place| place.slices);
            return Ok((key_heads, slices));
        }
        let inputs = residency_inputs(self.cache, self.vector_attention, self.one_kv_head);
        match tenta_tensor_parallel::residency::attention_split(
            &shape_facts(&self.shape, &self.recurrence),
            ranks,
            inputs,
        ) {
            tenta_tensor_parallel::residency::AttentionSplit::Whole(why) => Err(why.reason()),
            tenta_tensor_parallel::residency::AttentionSplit::KeyHeads(_)
            | tenta_tensor_parallel::residency::AttentionSplit::Grid(_) => Err("attention-form"),
        }
    }

    /// Whether this engine runs its passes tensor-parallel.
    #[must_use]
    pub fn is_tensor_parallel(&self) -> bool {
        self.tensor
            .as_ref()
            .is_some_and(|state| state.meeting.is_some())
    }

    /// **Whether a pass of `width` rows runs tensor-parallel with every attention layer split by
    /// key heads**, asked without arming anything: what a card whose cache holds its key heads
    /// alone (`cache_split`) needs of every pass before a token is uploaded.
    pub(super) fn splits_every_attention_layer(&self, width: usize) -> bool {
        self.tensor.as_ref().is_some_and(|state| {
            state.map.is_some()
                && state.meeting.is_some()
                && width <= self.group_width()
                && state.attention.len() == self.layers.len()
                && self
                    .layers
                    .iter()
                    .zip(&state.attention)
                    .all(|(layer, shard)| {
                        shard.is_some()
                            || (layer.query.is_none()
                                && layer.key.is_none()
                                && layer.value.is_none())
                    })
        })
    }

    /// **The pass's view of the state**, or `None` on an engine that is not tensor-parallel or for a
    /// pass that is not one token tile wide. Arms this card's signals and meets the other cards.
    ///
    /// **A chained greedy pass names its bank page** (`chain`, ABI 44 group 41): it arms that page
    /// and its segments hand off through it, so the pass before it may still wait on the other.
    /// **Whether [`Self::tensor_frame`] runs a pass of `width` rows tensor-parallel** (and so meets
    /// the other cards), asked before anything of the pass is written: the same conditions it answers
    /// `None` by, so a chained pass a group would not run at this width is refused before its seats
    /// are cleared.
    pub(super) fn tensor_frames(&self, width: usize, chain: Option<usize>) -> bool {
        let Some(state) = self.tensor.as_ref() else {
            return false;
        };
        let map = match chain {
            Some(page) if page > 0 => state.chain_map.is_some(),
            _ => state.map.is_some(),
        };
        map && state.meeting.is_some() && width <= self.group_width()
    }

    pub(super) fn tensor_frame(
        &mut self,
        width: usize,
        chain: Option<usize>,
    ) -> io::Result<Option<TensorStep>> {
        let widest = self.group_width();
        // the lossy decode mode's second level sends a pair's partials as E4M3 (S19; ABI 22's
        // `tensor-parallel-exchange` role of this model's plan), and a larger group's where the
        // plan names its size (ADR-0049 S24-9)
        let precision = *self.precision.config();
        let fp8_scratch = self.fp8_scratch();
        let Some(state) = self.tensor.as_mut() else {
            return Ok(None);
        };
        let exchange_fp8 = precision.exchange_runs_on(state.group.ranks());
        // the gather buffer is the output projection's input when attention is split
        let w4a8 = self
            .w4a8
            .as_ref()
            .zip(state.map.as_ref())
            .map(|(w4a8, map)| w4a8.targets_gathering(&map.gather_slots()))
            .unwrap_or_default();
        // **the narrow W4A8 products' activations** (TF-P02-104 S2-4), the gather's included; a
        // compressed exchange keeps the option emulated (its E4M3 partial is the half-precision
        // sixteen-token product's alone)
        let fp8_narrow = self
            .w4a8_decode
            .as_ref()
            .zip(state.map.as_ref())
            .filter(|_| !exchange_fp8)
            .map(|(decode, map)| decode.targets(&map.gather_slots()))
            .unwrap_or_default();
        let map = match chain {
            Some(page) if page > 0 => state.chain_map.clone(),
            _ => state.map.clone(),
        };
        let (Some(map), Some(meeting)) = (map, state.meeting.clone()) else {
            return Ok(None);
        };
        if width > widest {
            return Ok(None);
        }
        let count = state.layers.len() * EXCHANGES + 1;
        // a chained pass on the second page arms that page's handoffs alone
        let page =
            chain.unwrap_or(0) * bank_signals(state.layers.len(), state.grid.is_some(), true);
        let mut armed = Vec::with_capacity(3);
        armed.push(page..page + count);
        // a grid's merge signals, past the split draft's (ADR-0049 S24-8)
        if state.grid.is_some() {
            let first = merge_exchange(state.layers.len());
            armed.push(first..first + state.layers.len());
        }
        // the two-shot all-gathers' signals, past those (S24-9; every group size, a pair's only when
        // a two-shot is forced on it)
        let gathers = Some(gather_exchange(state.layers.len(), state.grid.is_some()));
        // (a chained pass's on its own page, as its handoffs)
        if let Some(first) = gathers.filter(|_| state.exchange.any_two_shot()) {
            armed.push(page + first..page + first + state.layers.len() * EXCHANGES);
        }
        for slot in armed.iter().cloned().flatten() {
            state
                .signals
                .write_u64_volatile(slot * SIGNAL_STRIDE + 8, 1)?;
        }
        // **A member arms every remote rank's proxies of the same signals** (ABI 25), before it
        // meets: a remote rank's frames of this pass come only after the meeting
        if let Some(remote) = state.remote.as_ref() {
            remote
                .link
                .arm(&armed.iter().cloned().flatten().collect::<Vec<usize>>())?;
        }
        let algorithm = state.exchange.algorithm(width);
        let trace_gate = match state.trace_gate.as_mut() {
            Some(gate) => {
                gate.write_u64_volatile(8, 1)?;
                Some(gate.va())
            }
            None => None,
        };
        // a flag wait that failed fenced the group: no pass meets behind it
        if let Some(refusal) = state
            .flag_block
            .as_ref()
            .and_then(|block| block.refusal(state.group.rank()))
        {
            return Err(io::Error::other(refusal));
        }
        // **the in-kernel handoff** (`tenta_tensor_parallel::flags`): every rank decides it alike from the group's
        // choices, and each segment alike from its plan (`TensorStep::cut`)
        let compress = compresses_exchange(width, exchange_fp8);
        let flag_block = state.flag_block.clone().filter(|_| {
            map.flags().is_some()
                && algorithm == ExchangeAlgorithm::OneShot
                && !compress
                && state.grid.is_none()
                && state.remote.is_none()
                && trace_gate.is_none()
        });
        // every member runs this pass at this width: a member that would run another is refused
        meeting.wait_word(pass_word(width))?;
        crate::kernels::group::count_frame(state.group.rank(), &mut state.frames)?;
        let (peer_logits, peers) = (state.peer_logits, state.peers);
        let ranks = state.group.ranks();
        Ok(Some(TensorStep {
            head_exchange: state.layers.len() * EXCHANGES,
            merges: merge_exchange(state.layers.len()),
            grid: state.grid.clone(),
            rank: state.group.rank(),
            layers: state.layers.clone(),
            mixers: state.mixers.clone(),
            heads: state.heads.clone(),
            attention: state.attention.clone(),
            pending: None,
            fold_next: None,
            folded: None,
            turn: None,
            head: state
                .head
                .as_ref()
                .map(|(half, _)| HeadHalf {
                    peer_logits,
                    peers,
                    ..*half
                })
                .filter(|half| half.connected(ranks)),
            partial: state.partial.va(),
            zeros: state.zeros.as_ref().map_or(0, MemoryBuffer::va),
            tree: state.tree.as_ref().map_or(0, MemoryBuffer::va),
            tree_stride: state.exchange_bytes,
            adds: Arc::clone(&state.adds),
            map,
            next_block: 0,
            pending_gate: trace_gate.map(Gate::Signal),
            pending_wait: None,
            meeting,
            begun: Instant::now(),
            segments: 0,
            slot_cuts: 0,
            head_cut: false,
            width,
            live: width,
            computed: width,
            flat_rows: 0,
            fp8_rows: false,
            fp8_tail: 0,
            fp8_narrow,
            fp8_scratch,
            census: crate::diagnostics::on(crate::diagnostics::Instrument::TpCensus)
                .then(std::collections::BTreeMap::new),
            w4a8: {
                if plan_dump() {
                    for target in &w4a8 {
                        eprintln!("plan-dump w4a8-target half={:#x}", target.half);
                    }
                }
                w4a8
            },
            compress,
            bf16: precision.exchange_bf16_runs_on(ranks),
            cuts: trace_gate.map(|_| Vec::new()),
            algorithm,
            gathers,
            remote: state
                .remote
                .as_ref()
                .map(|remote| remote.cuts(state.group.rank())),
            ring_ready: None,
            ring_cuts: None,
            raw: false,
            flag_block,
            flags_cut: 0,
        }))
    }
}

impl TensorState {
    /// How many cards the group holds.
    pub(super) const fn ranks(&self) -> usize {
        self.group.ranks()
    }
}

impl TensorState {
    /// The rows of the vocabulary head this card computes, when the head is split.
    pub(super) fn head_plane(&self) -> Option<Plane> {
        self.head.as_ref().map(|(half, _)| half.plane)
    }
}

impl TensorStep {
    /// **The head's half this pass computes**, when `selected` rows ask for logits and the head is
    /// split: at most [`HEAD_SPLIT_SELECTED`] rows, over a tile the exchange buffer holds.
    pub(super) fn head_half(&self, selected: usize, width: usize) -> Option<HeadHalf> {
        let half = self.head?;
        let tile = covering_tokens(half.plane, width);
        (selected > 0
            && selected <= HEAD_SPLIT_SELECTED
            && (selected == 1 || tile <= HEAD_SPLIT_ROWS))
            .then_some(half)
    }

    /// **Lets the normalization of the stream take the last all-reduce's sum in itself.** When the
    /// plan ends with that addition and `norm` is the normalization that reads the same stream, the
    /// addition is dropped and the normalization is handed the two partials: it adds `residual +
    /// (partial + received)` as the addition did, writes the stream back and normalizes it, in one
    /// dispatch instead of two. A plan that something else has been pushed to since keeps both.
    pub(super) fn fold_sum(&mut self, plan: &mut Vec<Dispatch>, norm: &mut Dispatch) {
        let Some(sum) = self.pending.take() else {
            return;
        };
        let reads = |dispatch: &Dispatch, offset: usize| {
            dispatch
                .arguments
                .iter()
                .find(|(at, _)| *at == offset)
                .map(|(_, value)| *value)
        };
        let adds = plan.len() == sum.end
            && plan.last().is_some_and(|last| {
                last.program == Program::Elementwise
                    && reads(last, 0) == Some(sum.residual)
                    && reads(last, 8) == Some(sum.partial)
                    && reads(last, 16) == Some(sum.received)
                    && [ElementwiseOp::AddAdd, ElementwiseOp::AddAddCompressed]
                        .iter()
                        .any(|op| reads(last, 28) == Some(*op as u64))
            });
        let norm_reads_the_sum = norm.program == Program::RmsRow
            && reads(norm, 8) == Some(sum.residual)
            && (norm.workgroups as usize) >= sum.rows;
        if !adds
            || !tenta_tensor_parallel::exchange::split_end(false, false, norm_reads_the_sum)
                .summed_in_norm
        {
            return;
        }
        plan.pop();
        norm.arguments.push((80, sum.partial));
        norm.arguments.push((88, sum.received));
        // the row count, and above it the scales' offset of a compressed exchange (S19) or the
        // BF16 exchange's operand forms (TF-P02-104)
        let exchange = if sum.forms != 0 {
            crate::kernels::qwen::RMS_EXCHANGE_FORMS | sum.forms
        } else {
            sum.compressed
        };
        norm.arguments
            .push((96, folded_rows_word(sum.rows, exchange)));
    }

    /// **Ends the pass's segment at the head's exchange**: the plan so far and the head's dispatches
    /// before `at` are published behind the gate the last cut left, and the dispatches after `at`
    /// are answered for the next segment, which opens behind the other card's signal.
    pub(super) fn cut_head(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        mut selection: Vec<Dispatch>,
        at: usize,
        (rows, vocabulary): (&[usize], usize),
    ) -> io::Result<Vec<Dispatch>> {
        // **The head's shares a member sends** (ABI 25): this card's share of every row it wrote
        // into each peer's buffer of whole rows — the tile's rows the selection names, or row zero
        // for one row, which the single-row head writes at the buffer's start
        if self.remote.is_some()
            && let Some(half) = self.head
        {
            let written: Vec<usize> = if rows.len() == 1 {
                vec![0]
            } else {
                rows.to_vec()
            };
            for buffer in half.peer_buffers().to_vec() {
                for row in &written {
                    self.wrote(
                        buffer + (row * vocabulary * 4) as u64 + half.start,
                        (half.bytes, 0, 1),
                    )?;
                }
            }
        }
        let rest = selection.split_off(at);
        plan.extend(selection);
        self.cut(runner, plan, self.head_exchange)?;
        Ok(rest)
    }

    /// **Shapes a segment before it is published**: the W4A8 rewrite where it is on, the folds, the
    /// narrowed products, and the plan dump and census where a trace asks for them.
    fn shape_segment(&mut self, plan: &mut Vec<Dispatch>) -> io::Result<()> {
        if self.raw {
            return Ok(());
        }
        if !self.w4a8.is_empty() {
            super::w4a8_rewrite(plan, &self.w4a8);
        }
        // the FP8 planes' activations, quantized before their products (TF-P02-139)
        crate::kernels::fp8_channel::rewrite(plan, &self.fp8_scratch)?;
        if self.fp8_rows {
            super::fp8_activation_rewrite(plan, self.fp8_tail, &self.fp8_narrow);
        }
        super::fold_half_quantization(plan);
        super::fold_norm_quantization(plan);
        super::fold_norm_rows(plan);
        super::fold_gated_tiles(plan);
        super::widen_single_group_tiles(plan);
        super::narrow_products(plan, self.live);
        // a pair's attention output projection takes the residual addition after it (S22)
        super::fold_product_residuals(plan);
        super::flat_row_products(plan, self.flat_rows);
        if self.computed < self.width {
            super::split_padded_products(plan, self.computed);
        }
        if plan_dump() {
            for dispatch in plan.iter() {
                let rows = dispatch
                    .arguments
                    .iter()
                    .find(|(at, _)| *at == 28)
                    .map_or(0, |(_, v)| *v);
                let arguments: Vec<String> = dispatch
                    .arguments
                    .iter()
                    .map(|(at, value)| format!("{at:#x}={value:#x}"))
                    .collect();
                eprintln!(
                    "plan-dump width={} program={} workgroups={} barrier={} rows={rows} {}",
                    self.width,
                    dispatch.program.name(),
                    dispatch.workgroups,
                    dispatch.barrier,
                    arguments.join(" ")
                );
            }
            eprintln!("plan-dump segment-end");
        }
        if let Some(census) = self.census.as_mut() {
            for dispatch in plan.iter() {
                *census.entry(dispatch.program.name()).or_insert(0) += 1;
            }
        }
        Ok(())
    }

    /// **Ends a segment**: publishes the plan behind the gate the last cut left, with this layer's
    /// handoff signal, and opens the next segment behind the other card's signal.
    fn cut(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        exchange: usize,
    ) -> io::Result<()> {
        self.shape_segment(plan)?;
        self.open_behind_the_wait(plan);
        self.place_turn(runner, plan)?;
        runner.set_real_rows(self.live);
        // **the in-kernel handoff** (`tenta_tensor_parallel::flags`): a segment that ends in a run the runner folds
        // into the persistent program ends with the dispatch that raises this card's count on every peer, the
        // persistent dispatch's last phase, and the next segment opens with the wait until every peer's has landed
        // here, behind no gate (stage 2: its launch runs while the raises cross); the handoff signal is lowered still
        // where the KV ring's copy queue waits on it
        let flagged = self
            .flag_road()
            .filter(|_| {
                crate::kernels::phases::ends_in_a_fold(
                    plan,
                    self.live,
                    self.flag_block.as_ref().and_then(|block| block.grid()),
                )
            })
            .map(|road| {
                let count = self.flag_block.as_ref().map_or(0, |block| {
                    block.issued().wrapping_add(self.flags_cut).wrapping_add(1)
                });
                (
                    road.dispatch(count, FLAGS_RAISE),
                    road.dispatch(count, FLAGS_WAIT),
                )
            });
        let in_kernel = flagged.is_some();
        if let Some((raise, wait)) = flagged {
            plan.push(raise);
            self.pending_wait = Some(wait);
            self.flags_cut += 1;
            #[cfg(test)]
            crate::kernels::phases::HANDED_OFF.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let (gate, handoff) = (
            self.pending_gate.take(),
            (!in_kernel || self.ring_cuts.is_some()).then(|| self.map.out_signals[exchange]),
        );
        if let Some(cuts) = self.cuts.as_mut() {
            let mut names: Vec<String> = plan.iter().map(|d| d.program.name()).collect();
            names.dedup();
            cuts.push((exchange, names.join("+")));
        }
        // the KV ring's ready signal of the attention this segment ends, beside the peers' (a pass
        // that streams nothing gates on the peers' alone, as it always did)
        let ready = self.ring_gate_of(exchange)?;
        let map = Arc::clone(&self.map);
        let peers = match gate.as_ref() {
            Some(gate) => map.gate(gate)?,
            None => &[],
        };
        let joined: Vec<u64>;
        let gate = match ready {
            Some(ready) => {
                joined = peers
                    .iter()
                    .copied()
                    .chain(std::iter::once(ready))
                    .collect();
                joined.as_slice()
            }
            None => peers,
        };
        crate::kernels::group::admit_pass_blocks(
            self.next_block,
            plan.len(),
            self.map.group().ranks(),
            self.width,
        )?;
        // **A member's cut crosses to every remote rank** (ABI 25): what the segment wrote for
        // them, held to its dispatches, queued before the segment can lower its signal
        if let Some(remote) = self.remote.as_mut() {
            remote.check(plan)?;
            remote.cut(exchange)?;
        }
        runner.enqueue_linked(plan, self.next_block, gate, handoff.as_slice(), false)?;
        self.next_block += plan.len();
        self.segments += 1;
        self.slot_cuts += 1;
        self.head_cut |= exchange == self.head_exchange;
        plan.clear();
        self.pending_gate = (!in_kernel).then_some(Gate::Exchange(exchange));
        Ok(())
    }

    /// **Opens a shaped segment with the last handoff's wait**, where the segment before raised alone: the wait is the
    /// segment's first dispatch, beside it the load-only prefetch of the planes its first products read
    /// ([`prefetch_beside_the_wait`]), and its first level waits for both (a first dispatch that ran beside the
    /// segment's start now runs behind the wait).
    fn open_behind_the_wait(&mut self, plan: &mut Vec<Dispatch>) {
        let Some(wait) = self.pending_wait.take() else {
            return;
        };
        let prefetch = prefetch_beside_the_wait(plan);
        if let Some(first) = plan.first_mut() {
            first.barrier = true;
        }
        let mut opened = Vec::with_capacity(plan.len() + 1 + prefetch.len());
        opened.push(wait);
        opened.extend(prefetch);
        opened.append(plan);
        *plan = opened;
    }

    /// **The in-kernel handoff of this pass**: the map's flag road where the pass hands off through the flags.
    fn flag_road(&self) -> Option<&FlagRoad> {
        self.flag_block.as_ref().and(self.map.flags())
    }

    /// **Commits the exchanges this pass handed off in the kernel** once its last segment is published: a pass cut
    /// but discarded commits none, so no count runs ahead of the peers'.
    fn commit_flags(&mut self) {
        if let Some(block) = self.flag_block.as_ref() {
            block.commit(std::mem::take(&mut self.flags_cut));
        }
    }

    /// **Whether this card's pass may run in the flat form** ([`super::FLAT_ROWS_MOST`]): its
    /// exchange is not compressed (the E4M3 exchange is the sixteen-token product's alone), no rank of
    /// the group runs in another process (the remote road's writes are recorded as the tile's runs),
    /// and the card holds no grid (whose merges read the tile).
    pub(super) const fn takes_flat_rows(&self) -> bool {
        !self.compress && self.remote.is_none() && self.grid.is_none()
    }

    /// **Records a write into a peer's memory** for the remote road (ABI 25): `runs` runs of `run`
    /// bytes, `stride` apart, from `address`, as the dispatch beside it writes them. An address of
    /// an in-process peer records nothing.
    pub(super) fn wrote(
        &mut self,
        address: u64,
        (run, stride, runs): (usize, usize, usize),
    ) -> io::Result<()> {
        match self.remote.as_mut() {
            Some(remote) => remote.wrote(address, (run, stride, runs)),
            None => Ok(()),
        }
    }

    /// [`Self::wrote`] for every range of a list of copies.
    fn wrote_ranges(&mut self, ranges: &[(u64, u64, usize)]) -> io::Result<()> {
        match self.remote.as_mut() {
            Some(remote) => remote.wrote_ranges(ranges),
            None => Ok(()),
        }
    }

    /// **The feed-forward of layer `index`, all-reduced**: this card's halves of the gate and up
    /// products, the gated activation over them, the down projection over the same half of the
    /// width, the partial copied to the other card, and the two partials summed into the block's
    /// contribution once the other's has landed.
    // The pass's own figures, one parameter each: they are read at one call site, in the layer loop,
    // where bundling them would only rename them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ffn(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        index: usize,
        buffers: &FfnBuffers,
        hidden: usize,
        count: usize,
        real: usize,
    ) -> io::Result<()> {
        let shard = self.layers[index];
        // the W4A4 profile quantizes a product's input before it (TF-P02-095): the whole row
        // before the gate and up halves, which read all of it, and this card's half of the gated
        // activation before the down half, whose 32-element blocks never straddle the cut
        // every shard is an address of its own (S24-4)
        // a flat pass converts and quantizes its real rows alone (its products read no other)
        let flat = self.flat_rows > 0;
        let rows = if flat { self.flat_rows } else { count };
        quantize_rows(plan, &shard.gate, buffers.half_hidden, rows, flat);
        plan.push(gemm_into(
            &shard.gate,
            buffers.feed_a,
            buffers.half_hidden,
            0,
            count,
            false,
            false,
        ));
        let mut up = gemm_into(
            &shard.up,
            buffers.feed_b,
            buffers.half_hidden,
            0,
            count,
            false,
            false,
        );
        up.barrier = false;
        plan.push(up);
        plan.push(silu_rows(
            buffers.half_feed,
            buffers.feed_a,
            buffers.feed_b,
            shard.gate.rows,
            rows,
            flat,
        ));
        quantize_rows(plan, &shard.down, buffers.half_feed, rows, flat);
        let maxima = self.gather_maxima(
            runner,
            plan,
            index * EXCHANGES + FFN_MAXIMA_EXCHANGE,
            (&shard.down, buffers.half_feed),
            count,
        )?;
        let mut down = gemm_into_mirrored(&shard.down, self.partial, buffers.half_feed, count);
        crate::kernels::product::cut(&mut down, &shard.down, shard.down_cut, buffers.cut_levels)?;
        name_maxima(&mut down, maxima);
        plan.push(down);
        self.all_reduce(
            runner,
            plan,
            index * EXCHANGES + 1,
            buffers.hidden,
            hidden,
            real,
        )
    }

    /// **The routed feed-forward of layer `index`, all-reduced** (ADR-0049 amendment of
    /// 2026-12-07): the routed block over this card's share of every expert's width — the route
    /// and the sort of the whole layer, the same on every card — its combine writing this card's
    /// experts over a residual of zeros into the partial, which is all-reduced into the stream as a
    /// down projection's is. `normed` holds the normalized rows the router and the gather read, `rows` of which run
    /// experts and `real` are summed. Answers whether the layer is routed (nothing is planned for a dense one).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn routed_ffn(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        index: usize,
        (shape, router, normed, hidden): (&ModelShape, u64, u64, u64),
        buffers: super::routed::RoutedBufferAddresses,
        (rows, real): (usize, usize),
    ) -> io::Result<bool> {
        let shard = self.layers[index];
        let Some(routed) = shard.routed else {
            return Ok(false);
        };
        if self.zeros == 0 {
            return Err(refused_input("a routed layer on a group cut with no zeros"));
        }
        plan.extend(super::routed::routed_block(
            shape,
            &routed,
            [&shard.gate, &shard.up, &shard.down],
            buffers,
            super::routed::RoutedAddresses {
                shared_logit: None,
                normed,
                hidden: self.partial,
                residual: Some(self.zeros),
                flat_half: None,
                pair_tiles: false,
                router,
                // every share is an address of its own, read from a base of zero
                planes: [shard.gate.offset, shard.up.offset, shard.down.offset],
            },
            rows,
        ));
        self.all_reduce(
            runner,
            plan,
            index * EXCHANGES + 1,
            hidden,
            shape.hidden,
            real,
        )?;
        Ok(true)
    }

    /// **A routed stream layer's shares** (ADR-0068 beside ADR-0049): this card's share of every expert's width
    /// (`gate`, `up`, `down` and the route over them) and of its shared expert, each an address of its own read from a
    /// base of zero; `None` for a layer whose shard holds no routed share or no shared expert.
    pub(super) fn stream_shares(
        &self,
        index: usize,
    ) -> Option<([Plane; 3], tenta_schedule::mixed::RoutedLayer, [Plane; 3])> {
        let shard = self.layers.get(index)?;
        Some((
            [shard.gate, shard.up, shard.down],
            shard.routed?,
            shard.shared?,
        ))
    }

    /// **Where a routed stream layer's combine writes this card's partial**: the exchange's own partial, which
    /// [`Self::stream_sum`] all-reduces into the stream's `hidden`.
    pub(super) const fn stream_partial(&self) -> u64 {
        self.partial
    }

    /// **The stream's `hidden` cleared from the exchange slot of zeros**, the residual an all-reduce then adds the
    /// group's partials to (a routed stream's block writes its output alone into `hidden`, `stream_layer`, so the
    /// row held the last block's output, already read).
    ///
    /// # Errors
    ///
    /// A group cut with no slot of zeros.
    pub(super) fn clear_from_zeros(
        &self,
        plan: &mut Vec<Dispatch>,
        hidden: u64,
        bytes: usize,
    ) -> io::Result<()> {
        if self.zeros == 0 {
            return Err(refused_input(
                "a routed stream on a group cut with no zeros",
            ));
        }
        plan.push(copy_dispatch(hidden, self.zeros, bytes, true));
        Ok(())
    }

    /// **A routed stream layer's feed-forward summed over the group** (ADR-0068 beside ADR-0049): the combine wrote
    /// this card's shared expert and experts into [`Self::stream_partial`]; `hidden` is cleared and the group's
    /// partials all-reduced into it, the layer's one feed-forward exchange, so `hidden` holds the block's output alone
    /// as on one card.
    ///
    /// # Errors
    ///
    /// What the clear and the all-reduce refuse.
    pub(super) fn stream_sum(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        index: usize,
        (hidden, width): (u64, usize),
        count: usize,
        real: usize,
    ) -> io::Result<()> {
        if self.fold_next.is_none() {
            self.clear_from_zeros(plan, hidden, count * width * 4)?;
        }
        self.all_reduce(runner, plan, index * EXCHANGES + 1, hidden, width, real)
    }

    /// **This frame runs a split drafter's pass** (the drafter split over the group by key heads): its segments are
    /// published as planned, and its sums are [`Self::draft_sum`]'s.
    pub(super) fn draft_frame(&mut self) {
        self.raw = true;
    }

    /// **A split drafter's layer sum** (the drafter split by key heads, as vLLM sums a DFlash drafter's row-parallel
    /// output and down projections over the group): the drafter wrote this card's partial of `count` rows of `width` into
    /// [`Self::stream_partial`]; `into` (its projected rows) is cleared and the group's partials all-reduced into it as
    /// exchange `exchange` of the frame, in the group's order and exchange precision, so every rank holds the same sum.
    ///
    /// # Errors
    ///
    /// What the clear and the all-reduce refuse.
    pub(super) fn draft_sum(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        exchange: usize,
        (into, width): (u64, usize),
        count: usize,
    ) -> io::Result<()> {
        self.clear_from_zeros(plan, into, count * width * 4)?;
        self.all_reduce(runner, plan, exchange, into, width, count)
    }

    /// **Holds this chained pass at a turn to the host before its first dispatch reading `reads`** (ABI 79,
    /// `side-rows-behind` on a tensor group): every rank's pass waits there until the host has staged its side rows and
    /// lowered `done` ([`ScheduleEngine::land_side_rows_behind`] on each rank).
    pub(super) fn turn_before_reading(&mut self, reads: u64, (posted, done): (u64, u64)) {
        self.turn = Some((reads, posted, done));
    }

    /// **Places the pass's turn to the host in `plan`, the segment about to be published**, where it holds the first
    /// dispatch naming the turn's address: after the dispatch before it. Nothing where no turn waits or the segment
    /// does not name the address. A dispatch that only wrote the address would be held too, never let past: no
    /// dispatch of a pass whose rows land behind it writes them (the host stages them), so the first that names them
    /// reads them.
    fn place_turn(&mut self, runner: &mut DispatchRunner, plan: &[Dispatch]) -> io::Result<()> {
        let Some((reads, posted, done)) = self.turn else {
            return Ok(());
        };
        let Some(first) = plan
            .iter()
            .position(|dispatch| dispatch.arguments.iter().any(|(_, value)| *value == reads))
        else {
            return Ok(());
        };
        if first == 0 {
            return Err(refused_input(
                "a turn to the host before a segment's first dispatch",
            ));
        }
        runner.turn_to_host_after(first - 1, posted, done)?;
        self.turn = None;
        Ok(())
    }

    /// **Asks the next all-reduce to leave its sum to the stream's next norm** (the pair scaling series of
    /// 2026-12-12, the mixed engine's [`Self::fold_sum`] on the routed stream's road): a one-shot pair cuts the
    /// exchange and adds nothing, and the norm that writes the block into the stream adds `0 + (own + received)`
    /// itself ([`Self::take_folded`]); any other exchange clears the residual row of `bytes` and sums into it as
    /// before. The residual is not cleared by the caller.
    pub(super) fn fold_next_into_stream(&mut self, bytes: usize) {
        self.fold_next = Some(bytes);
    }

    /// **The partials the last all-reduce left to the stream's norm**: this card's own and the received one with its
    /// forms, `None` where the exchange summed into the residual.
    pub(super) fn take_folded(&mut self) -> Option<(u64, (u64, u32))> {
        self.folded
            .take()
            .map(|(received, forms)| (self.partial, (received, forms)))
    }

    /// **The token maxima of a row-parallel FP8 product's input, gathered on every card**
    /// (TF-P02-139, owner decision of 2026-11-13, "one shared maximum between the cards"): where
    /// `plane` is an FP8 contraction share, each card writes the maximum `|x|` of every token over its
    /// share of the row (`activation`, the halves its product reads) into its own slot of the next
    /// cut's parity and into the other card's, at its rank's place, and the segment is cut as the
    /// exchange `exchange`; behind it both cards hold every card's maxima, whose largest is the whole
    /// row's maximum exactly (a maximum is exact and order-free), so the token's scale and this card's
    /// codes are one card's. Answers where the maxima are (`None` for any other plane). A pair only;
    /// a larger group is refused by name.
    fn gather_maxima(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        exchange: usize,
        (plane, activation): (&Plane, u64),
        count: usize,
    ) -> io::Result<Option<(u64, u32, u32)>> {
        if plane.kind != Kind::Fp8 {
            return Ok(None);
        }
        let ranks = self.map.group().ranks();
        if ranks != 2 {
            return Err(refused_input(format!(
                "an FP8 row-parallel product gathers its token maxima over a pair, and this group is \
                 {ranks} cards"
            )));
        }
        let tokens = if count == 1 { 1 } else { count.max(16) };
        let stride = (tokens * 4).next_multiple_of(GRAIN);
        let (own, peer) = self.gather_buffers();
        let at = (self.rank * stride) as u64;
        plan.push(crate::kernels::fp8_channel::maximum(
            activation,
            tokens,
            plane.columns,
            tokens > 1,
            own + at,
            peer + at,
        ));
        self.wrote(peer + at, (tokens * 4, 0, 1))?;
        self.cut(runner, plan, exchange)?;
        Ok(Some((
            own,
            ranks as u32,
            u32::try_from(stride).map_err(|_| refused_input("a maxima stride past a word"))?,
        )))
    }

    /// This layer's mixer shards, when the recurrence is split by heads and the layer is recurrent.
    pub(super) fn mixer_of(&self, index: usize) -> Option<MixerShard> {
        self.mixers[index]
    }

    /// **This layer's attention shards and the heads they are**, when attention is split by key
    /// heads and the layer is a full-attention one.
    pub(super) fn attention_of(&self, index: usize) -> Option<(AttentionShard, SplitHeads)> {
        self.attention
            .get(index)
            .copied()
            .flatten()
            .map(|shard| (shard, shard.heads))
    }

    /// **The slot parity of the exchange about to be cut**: [`slot_parity`] of the cuts so far.
    fn next_parity(&self) -> usize {
        slot_parity(self.slot_cuts)
    }

    /// **This pass streams through the KV ring** (`kv_stream`): from here every exchange it cuts is
    /// recorded, and one cut twice is refused before it is published.
    pub(super) fn stream_through_ring(&mut self) {
        self.ring_cuts = Some(vec![false; self.map.out_signals.len()]);
    }

    /// **The handoff signal of full-attention layer `index`'s attention segment**: the one the
    /// layer's first exchange lowers once the segment that read its bank has retired.
    pub(super) fn attention_handoff(&self, index: usize) -> io::Result<u64> {
        self.map
            .out_signals
            .get(index * EXCHANGES)
            .copied()
            .ok_or_else(|| io::Error::other(format!("no handoff of attention layer {index}")))
    }

    /// **Gates the segment holding full-attention layer `index`'s attention on `ready`** (the KV
    /// ring's signal of its bank): the segment its first exchange ends.
    pub(super) fn ring_gate(&mut self, ready: u64, index: usize) {
        self.ring_ready = Some((ready, index * EXCHANGES));
    }

    /// **The ring's part of a cut's gate**: the ready signal of the attention this segment ends, if
    /// any, and the record of the exchange, refused where a streamed pass cuts one twice.
    fn ring_gate_of(&mut self, exchange: usize) -> io::Result<Option<u64>> {
        if let Some(cuts) = self.ring_cuts.as_mut() {
            match cuts.get_mut(exchange) {
                Some(cut) if !*cut => *cut = true,
                _ => {
                    return Err(io::Error::other(format!(
                        "a streamed pass cut exchange {exchange} twice, or past its handoffs: the \
                         copy queue waits on each handoff once"
                    )));
                }
            }
        }
        match self.ring_ready {
            Some((ready, at)) if at == exchange => {
                self.ring_ready = None;
                Ok(Some(ready))
            }
            _ => Ok(None),
        }
    }

    /// **Where the whole attended rows of the layer being cut are gathered**: this card's buffer, and the
    /// other card's of the pair, which this card writes its heads' half into — the slots of the
    /// next cut's parity ([`slot_parity`]), asked before the gather is cut.
    pub(super) fn gather_buffers(&self) -> (u64, u64) {
        let parity = self.next_parity();
        (self.map.pair_from(parity), self.map.pair_on(parity))
    }

    /// **Ends the segment that wrote this card's half of layer `index`'s attended rows into both
    /// cards' gather buffers**, behind the layer's first handoff signal, and opens the next behind
    /// the other card's: from there both cards hold the whole rows.
    pub(super) fn gather(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        index: usize,
    ) -> io::Result<()> {
        self.cut(runner, plan, index * EXCHANGES)
    }

    /// The value heads this card walks, when the recurrence is split by heads.
    pub(super) const fn heads(&self) -> Option<&HeadSplit> {
        self.heads.as_ref()
    }

    /// **All-reduces `self.partial` into the residual stream `residual`** (ADR-0049 rule 2, one road
    /// for every group size, TF-P02-104): the partial goes to every other card behind this
    /// exchange's handoff signal, and once every other card's has landed every card adds every
    /// card's partial by the rank tree, its own at its rank's leaf — `N − 2` two-operand adds into
    /// the tree's scratch, then the root's two operands added to the stream as `residual + (left +
    /// right)`, which the normalization that reads the stream next may fold. A pair is the tree of
    /// two: one add, `residual + (P0 + P1)`. Every card runs the same adds over the same values, so
    /// every card holds the same bits.
    ///
    /// **Under the BF16 exchange** each leaf is BF16: a card rounds its own partial where it reads it
    /// (`OPERAND_ROUNDED`) and reads every peer's stored BF16 values (`OPERAND_STORED`), the inner
    /// sums `f32`. **How the partial travels** is the only thing the group's size changes, never a
    /// bit: with one peer a pipelined MXFP4 product stores it into the peer's slot as it writes its
    /// own (TF-P02-095 S12; its E4M3 codes under the lossy decode mode, S19), else it is packed or
    /// copied there; with more peers it is packed once into this card's staging (BF16) and copied
    /// into every peer's slot in list copies, or copied as it stands (`f32`, the E4M3 codes past a
    /// pair, S24-9).
    fn all_reduce(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        exchange: usize,
        residual: u64,
        hidden: usize,
        real: usize,
    ) -> io::Result<()> {
        let count = real * hidden;
        let pair = self.map.group().ranks() == 2;
        let fold = self.fold_next.take();
        self.folded = None;
        // **The BF16 exchange** (TF-P02-104), except for the 256-token product the FP8 prompt mode
        // rewrites into its W4A8 product (`w4a8_rewrite`), whose exchange is that mode's own
        let rewritten = !self.w4a8.is_empty()
            && plan
                .last()
                .is_some_and(|last| last.program == crate::kernels::product::MXFP4_PROMPT_PRODUCT);
        let bf16 = self.bf16 && !rewritten;
        // **The lossy decode mode's E4M3 exchange past a pair** (ADR-0049 S24-9): the
        // sixteen-token product writes its codes and scales into the partial instead of its rows,
        // every card decodes every card's, its own included, and sums the rank tree over the
        // values; any other product's partial stays `f32`
        // a width of whole blocks only: the codes are copied in whole quads (S24-9 review L2)
        let compressed = if !pair
            && !bf16
            && self.compress
            && count.is_multiple_of(tenta_tensor_parallel::exchange::SLICE_BLOCK)
        {
            compress_partial(plan, self.partial, (EXCHANGE_TOKENS * hidden) as u64)
        } else {
            None
        };
        if self.algorithm == ExchangeAlgorithm::TwoShot
            && let (Some(first), Some(two)) = (self.gathers, TwoShot::of(self.map.group(), count)?)
        {
            if let Some(bytes) = fold {
                self.clear_from_zeros(plan, residual, bytes)?;
            }
            return self.two_shot_reduce(
                runner,
                plan,
                (exchange, first + exchange),
                residual,
                (&two, compressed, bf16),
            );
        }
        // the slots of this cut's parity, the other parity's still being read by the cut before
        let parity = self.next_parity();
        // the scales' offset of a pair's E4M3 exchange, which its sum decodes as it adds (S19)
        let mut scales = 0;
        if pair {
            let peer = self.map.slot_on[1 - self.rank][parity];
            // the scales of a compressed exchange sit past the codes of a whole tile of tokens
            let compress = (self.compress && !bf16).then_some((EXCHANGE_TOKENS * hidden) as u64);
            match mirror_partial(plan, self.partial, peer, real, compress, bf16) {
                // the product's real rows as BF16 values, two bytes each, mirrored as it writes
                // its own `f32` rows
                Some(_) if bf16 => self.wrote(peer, (count * 2, 0, 1))?,
                // the E4M3 codes of the real rows at each value's index, their scales four bytes a
                // sixteen from the offset on (TF-P02-095 S19)
                Some(offset) if offset != 0 => {
                    self.wrote(peer, (count, 0, 1))?;
                    self.wrote(peer + offset, (count / 4, 0, 1))?;
                    scales = offset;
                }
                // the product's real rows, mirrored as it writes its own
                Some(_) => self.wrote(peer, (count * 4, 0, 1))?,
                None if bf16 => {
                    plan.push(pack_bf16(peer, self.partial, count));
                    self.wrote(peer, (count * 2, 0, 1))?;
                }
                None => {
                    plan.push(copy(peer, self.partial, grains(count * 4)));
                    self.wrote(peer, (grains(count * 4), 0, 1))?;
                }
            }
        } else {
            let ranges = if bf16 {
                // packed once into this card's staging, then copied into every peer's slot
                plan.push(pack_bf16(self.staging(), self.partial, count));
                self.bf16_copies(parity, count)
            } else {
                self.tree_copies(parity, hidden, real, compressed)
            };
            self.wrote_ranges(&ranges)?;
            plan.extend(copy_list(&ranges));
        }
        self.cut(runner, plan, exchange)?;
        if let Some(bytes) = fold {
            // **a one-shot pair's sum left to the stream's norm**: one add of two leaves, `0 + (own + received)`
            if pair && scales == 0 {
                self.pending = None;
                let forms = if bf16 { 0b11 } else { 0 };
                self.folded = Some((self.map.slot_from[1 - self.rank][parity], forms));
                return Ok(());
            }
            self.clear_from_zeros(plan, residual, bytes)?;
        }
        self.tree_sum(
            plan,
            parity,
            residual,
            (hidden, real),
            (compressed, scales, bf16),
        )
    }

    /// **Where a card past a pair packs its BF16 partial** for the copies into its peers: the
    /// tree's first intermediate sum, which no add writes before every copy out of it has run (the
    /// copies come first in this card's queue, the adds behind the exchange's gate).
    fn staging(&self) -> u64 {
        self.tree
    }

    /// **The copies of this card's packed BF16 partial into every peer's slot for its rank**, of
    /// slot parity `parity`, in rank order: two bytes a value.
    fn bf16_copies(&self, parity: usize, count: usize) -> Vec<(u64, u64, usize)> {
        self.map
            .group()
            .peers()
            .map(|peer| (self.map.slot_on[peer][parity], self.staging(), count * 2))
            .collect()
    }

    /// **The two-shot all-reduce of a group of more than two cards** (ADR-0049 decision 5, slice
    /// S24-9): this card copies slice `s` of its partial into card `s`'s slot for its rank and cuts
    /// the exchange; once every peer's slices have landed it adds its own slice of every card's
    /// partial by the rank tree — the inner adds into the tree's scratch at the slice's offset, the
    /// root's two operands added to its slice of the stream as `residual + (left + right)`, the
    /// one-shot's own last dispatch — copies its slice of the stream into every peer's slot of the
    /// next cut's parity and cuts the gather; once every owner's slice has landed it copies each
    /// into its stream. Every element is summed by the same adds over the same values as one-shot's,
    /// on the one card that owns it, so the two answer the same bits. The normalization does not
    /// fold this sum (the stream already holds it).
    fn two_shot_reduce(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        (exchange, gather): (usize, usize),
        residual: u64,
        (two, compressed, bf16): (&TwoShot, Option<Compressed>, bool),
    ) -> io::Result<()> {
        // the stream holds this sum itself: nothing is left for a normalization to fold
        self.pending = None;
        let parity = self.next_parity();
        let ranges = match compressed {
            Some(layout) => two.scatter_compressed_ranges(&self.map, parity, self.partial, layout),
            // **the BF16 exchange** (TF-P02-104): a pair packs the other card's slice straight into
            // its slot (a pair has no staging); a larger group packs the partial once into the
            // staging and copies each slice of the packed values, two bytes a value
            None if bf16 && self.map.group().ranks() == 2 => {
                let (slot, source, values) = two.pair_bf16_slice(&self.map, parity, self.partial);
                plan.push(pack_bf16(slot, source, values));
                self.wrote(slot, (values * 2, 0, 1))?;
                Vec::new()
            }
            None if bf16 => {
                plan.push(pack_bf16(self.staging(), self.partial, two.elements()));
                two.scatter_bf16_ranges(&self.map, parity, self.staging())
            }
            None => two.scatter_ranges(&self.map, parity, self.partial),
        };
        self.wrote_ranges(&ranges)?;
        plan.extend(copy_list(&ranges));
        self.cut(runner, plan, exchange)?;
        let gathered = self.next_parity();
        self.two_shot_sum(plan, (parity, gathered), residual, (two, compressed, bf16))?;
        self.cut(runner, plan, gather)?;
        plan.extend(two.gathered(&self.map, gathered, residual));
        Ok(())
    }

    /// **The owner's half of a two-shot all-reduce**, between its two cuts: the rank tree over this
    /// card's slice of every card's partial (read from the slots of `parity`), its root added to
    /// the slice of `residual` as the one-shot's last sum adds it, then that slice copied into every
    /// peer's slot of `gathered`.
    fn two_shot_sum(
        &mut self,
        plan: &mut Vec<Dispatch>,
        (parity, gathered): (usize, usize),
        residual: u64,
        (two, compressed, bf16): (&TwoShot, Option<Compressed>, bool),
    ) -> io::Result<()> {
        let mine = two.mine();
        let offset = (mine.start * 4) as u64;
        // a compressed exchange's slices are decoded first, every card's own included
        let leaves = match compressed {
            Some(layout) => {
                let (decodes, leaves) = two.decode_slices(&self.map, parity, self.partial, layout);
                plan.extend(decodes);
                leaves
            }
            None if bf16 => two.bf16_leaves(&self.map, parity, self.partial),
            None => two.leaves(&self.map, parity, self.partial),
        };
        let own = self.rank;
        let (inner_forms, root_forms) = tree_forms(&self.adds, |rank| leaf_form(bf16, rank == own))
            .ok_or_else(|| refused_input("a rank tree of no adds"))?;
        let (inner, (left, right)) =
            tree_addresses(&self.adds, &leaves, self.tree + offset, self.tree_stride)
                .ok_or_else(|| refused_input("a rank tree of no adds"))?;
        for ((output, a, b), forms) in inner.into_iter().zip(inner_forms) {
            plan.push(tree_add(output, (a, b), mine.len(), forms));
        }
        plan.push(Dispatch {
            program: Program::Elementwise,
            barrier: true,
            workgroups: mine.len().div_ceil(256) as u32,
            arguments: exchange_sum_arguments(
                residual + offset,
                left,
                right,
                mine.len(),
                (0, root_forms),
            ),
        });
        let ranges = two.gather_ranges(&self.map, gathered, residual);
        self.wrote_ranges(&ranges)?;
        plan.extend(copy_list(&ranges));
        Ok(())
    }

    /// **The copies of this card's partial into every peer's slot for its rank**, of slot parity
    /// `parity`, in rank order: its rows, or a compressed exchange's codes and scales.
    fn tree_copies(
        &self,
        parity: usize,
        hidden: usize,
        real: usize,
        compressed: Option<Compressed>,
    ) -> Vec<(u64, u64, usize)> {
        let count = real * hidden;
        let peers = self.map.group().peers();
        match compressed {
            // codes and scales of every peer in list copies, one dispatch for seven ranges: a
            // group of eight's pass would otherwise outgrow its argument arena (S24-9)
            Some(layout) => peers
                .flat_map(|peer| {
                    let slot = self.map.slot_on[peer][parity];
                    [
                        (slot, self.partial, count),
                        (
                            slot + layout.scales,
                            self.partial + layout.scales,
                            count / 4,
                        ),
                    ]
                })
                .collect(),
            // **Every peer's copy of the partial in list copies too** (ADR-0049 S24-12b): one
            // dispatch for seven peers rather than one a peer, so a group past eight cards keeps its
            // pass inside the argument arena. The copies are exact and every receiver reads only the
            // real rows, so the bits are the per-peer copies' (the emulated groups' answers).
            None => peers
                .map(|peer| (self.map.slot_on[peer][parity], self.partial, count * 4))
                .collect(),
        }
    }

    /// **The rank tree's sum of every card's partial of the exchange cut into slots of parity
    /// `parity`, added to `residual`**: the intermediate adds, then the root's two operands added
    /// to the stream (recorded for the fold). `compressed` is the E4M3 layout past a pair (every
    /// leaf decoded first), `scales` a pair's E4M3 scales' offset (decoded by the sum itself), and
    /// `bf16` reads every leaf as BF16: this card's own rounded, every peer's stored.
    fn tree_sum(
        &mut self,
        plan: &mut Vec<Dispatch>,
        parity: usize,
        residual: u64,
        (hidden, real): (usize, usize),
        (compressed, scales, bf16): (Option<Compressed>, u64, bool),
    ) -> io::Result<()> {
        let count = real * hidden;
        let mut leaves: Vec<u64> = (0..self.map.group().ranks())
            .map(|rank| {
                if rank == self.rank {
                    self.partial
                } else {
                    self.map.slot_from[rank][parity]
                }
            })
            .collect();
        // a compressed exchange: every card's codes decoded, its own included (S24-9)
        if let Some(layout) = compressed {
            for leaf in &mut leaves {
                plan.push(crate::kernels::group::decode(
                    *leaf + layout.decoded,
                    *leaf,
                    count,
                    layout.scales,
                ));
                *leaf += layout.decoded;
            }
        }
        let own = self.rank;
        let (inner_forms, root_forms) = tree_forms(&self.adds, |rank| leaf_form(bf16, rank == own))
            .ok_or_else(|| refused_input("a rank tree of no adds"))?;
        let (inner, root) = tree_addresses(&self.adds, &leaves, self.tree, self.tree_stride)
            .ok_or_else(|| refused_input("a rank tree of no adds"))?;
        for ((output, left, right), forms) in inner.into_iter().zip(inner_forms) {
            plan.push(tree_add(output, (left, right), count, forms));
        }
        self.pending_sum(plan, residual, root, count, real, (scales, root_forms));
        Ok(())
    }

    /// **Pushes the exchange's last sum** `residual + (left + right)` and records it for the
    /// normalization that may fold it ([`Self::fold_sum`]): `compressed` the scales' offset of a
    /// pair's E4M3 exchange, `forms` the operands' forms (zero for `f32`).
    fn pending_sum(
        &mut self,
        plan: &mut Vec<Dispatch>,
        residual: u64,
        (left, right): (u64, u64),
        count: usize,
        rows: usize,
        (compressed, forms): (u64, u64),
    ) {
        self.pending = Some(PendingSum {
            end: plan.len() + 1,
            residual,
            partial: left,
            received: right,
            rows,
            compressed,
            forms,
        });
        plan.push(Dispatch {
            program: Program::Elementwise,
            barrier: true,
            workgroups: count.div_ceil(256) as u32,
            arguments: exchange_sum_arguments(residual, left, right, count, (compressed, forms)),
        });
    }

    /// **The mixer's output projection of recurrent layer `index`, all-reduced**: this card's heads'
    /// columns of the contraction, then the sum of the two cards' partials added to the residual
    /// stream `residual`. `activation` is the converted recurrent output of this card's heads.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixer_out(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        index: usize,
        shard: &MixerShard,
        activation: u64,
        residual: u64,
        hidden: usize,
        count: usize,
        real: usize,
        levels: crate::kernels::product::CutLevels,
    ) -> io::Result<()> {
        let maxima = self.gather_maxima(
            runner,
            plan,
            index * EXCHANGES + MIXER_MAXIMA_EXCHANGE,
            (&shard.out, activation),
            count,
        )?;
        let mut out = gemm_into_mirrored(&shard.out, self.partial, activation, count);
        crate::kernels::product::cut(&mut out, &shard.out, shard.out_cut, levels)?;
        name_maxima(&mut out, maxima);
        plan.push(out);
        self.all_reduce(runner, plan, index * EXCHANGES, residual, hidden, real)
    }

    /// **The output projection of full-attention layer `index`, all-reduced** (ADR-0049 slice
    /// S24-7, a group of more than two cards): this card's query heads' columns of the
    /// contraction over its converted attended heads (`activation`, compact), then the rank tree's
    /// sum of every card's partial added to the residual stream `residual`, cut as the layer's
    /// first exchange — the one a pair's gather cuts, and a recurrent layer's mixer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_out(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        index: usize,
        output: &Plane,
        activation: u64,
        residual: u64,
        hidden: usize,
        count: usize,
        real: usize,
        cut: u64,
        levels: crate::kernels::product::CutLevels,
    ) -> io::Result<()> {
        let mut product = gemm_into_mirrored(output, self.partial, activation, count);
        crate::kernels::product::cut(&mut product, output, cut, levels)?;
        plan.push(product);
        self.all_reduce(runner, plan, index * EXCHANGES, residual, hidden, real)
    }

    /// **The merge exchange of attention layer `index` on a grid** (ADR-0049 slice S24-8): this
    /// card's slice left its records of every query head of its key-head group at `records`
    /// (head-major, `rows` rows a head); it copies each peer of its group the records of the heads
    /// that peer projects into the peer's slot for this card's rank, of the cut's parity, cuts the
    /// layer's merge exchange (every card of every group cuts it, so the slot parity alternates as
    /// every other cut's does), and once every peer's records have landed folds its own heads' records
    /// of every slice, in slice order, into `attended` (`[row][head][256]`, compact over the heads it
    /// projects) — the same records in the same order on the one card that projects each head.
    /// `factor` is what a difference of maxima is multiplied by before the base-two exponential:
    /// `log2 e` for the prompt program's records, one for the decode program's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn grid_merge(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &mut Vec<Dispatch>,
        index: usize,
        records: u64,
        rows: usize,
        attended: u64,
        factor: f32,
    ) -> io::Result<()> {
        let grid = self
            .grid
            .clone()
            .ok_or_else(|| refused_input("a grid merge on a card of no grid"))?;
        admit_merge_sources(grid.outputs.len())?;
        let exchange = self.merges + index;
        let parity = self.next_parity();
        let head_bytes = (rows * super::GRID_RECORD_BYTES) as u64;
        let at =
            |heads: &Range<usize>| records + (heads.start - grid.query_start) as u64 * head_bytes;
        for (slice, heads) in grid.outputs.iter().enumerate() {
            if slice == grid.slice || heads.is_empty() {
                continue;
            }
            let slot = self.map.slot_on[grid.first_rank + slice][parity];
            let bytes = grains(heads.len() * rows * super::GRID_RECORD_BYTES);
            plan.push(copy(slot, at(heads), bytes));
            self.wrote(slot, (bytes, 0, 1))?;
        }
        self.cut(runner, plan, exchange)?;
        let own = grid.outputs[grid.slice].clone();
        let mut arguments = vec![(0, attended)];
        for slice in 0..grid.outputs.len() {
            let source = if slice == grid.slice {
                at(&own)
            } else {
                self.map.slot_from[grid.first_rank + slice][parity]
            };
            arguments.push((8 + 8 * slice, source));
        }
        arguments.push((0x48, grid.outputs.len() as u64));
        arguments.push((0x4c, rows as u64));
        arguments.push((0x50, own.len() as u64));
        arguments.push((0x54, u64::from(factor.to_bits())));
        plan.push(Dispatch {
            program: Program::AttentionGridMerge,
            barrier: true,
            workgroups: (rows * own.len()) as u32,
            arguments,
        });
        Ok(())
    }

    /// **Publishes a chained greedy pass's last segment with the completion signal and returns**
    /// (ABI 44 group 41): [`Self::finish`] without its wait and its meeting — the pass's collect
    /// waits for both cards one after the other. Answers the last packet's queue index and the slot
    /// exchanges the pass cut, which the pass behind it needs even ([`slot_parity`] restarts at
    /// every pass).
    pub(super) fn finish_chained(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &[Dispatch],
    ) -> io::Result<(u64, usize)> {
        let gate = self.pending_gate.take();
        let mut last: Vec<Dispatch> = plan.to_vec();
        self.shape_segment(&mut last)?;
        self.open_behind_the_wait(&mut last);
        self.place_turn(runner, &last)?;
        if self.turn.is_some() {
            return Err(refused_input(
                "a chained pass whose turn to the host no segment read",
            ));
        }
        let gate = match gate.as_ref() {
            Some(gate) => self.map.gate(gate)?,
            None => &[],
        };
        crate::kernels::group::admit_pass_blocks(
            self.next_block,
            last.len(),
            self.map.group().ranks(),
            self.width,
        )?;
        runner.set_real_rows(self.live);
        let submitted = runner.enqueue_linked(&last, self.next_block, gate, &[], true);
        runner.set_real_rows(0);
        let submitted = submitted?;
        // a lane is published on the card's one queue: its exchanges count on with the plain passes'
        self.commit_flags();
        self.next_block += last.len();
        Ok((submitted, slot_exchanges(self.slot_cuts, self.head_cut)))
    }

    /// **Publishes the pass's last segment with the completion signal and waits for it**, then meets
    /// the other card so neither starts the next pass's signals before both have finished this one.
    pub(super) fn finish(
        &mut self,
        runner: &mut DispatchRunner,
        plan: &[Dispatch],
        state: Option<&mut TensorState>,
    ) -> io::Result<()> {
        let gate = self.pending_gate.take();
        let mut last: Vec<Dispatch> = plan.to_vec();
        self.shape_segment(&mut last)?;
        self.open_behind_the_wait(&mut last);
        let map = Arc::clone(&self.map);
        let peers = match gate.as_ref() {
            Some(gate) => map.gate(gate)?,
            None => &[],
        };
        // an attention in the last segment reads its bank behind its ready signal too
        let joined: Vec<u64>;
        let gate = match self.ring_ready.take() {
            Some((ready, _)) => {
                joined = peers
                    .iter()
                    .copied()
                    .chain(std::iter::once(ready))
                    .collect();
                joined.as_slice()
            }
            None => peers,
        };
        crate::kernels::group::admit_pass_blocks(
            self.next_block,
            last.len(),
            self.map.group().ranks(),
            self.width,
        )?;
        // a last segment has no handoff: a write into a remote peer's outbox there would never
        // cross (ABI 25)
        if let Some(remote) = self.remote.as_ref() {
            remote.check(&last)?;
        }
        runner.set_real_rows(self.live);
        let submitted = runner.enqueue_linked(&last, self.next_block, gate, &[], true);
        runner.set_real_rows(0);
        let submitted = submitted?;
        self.commit_flags();
        // what was published, after the rewrites, as `cut` counts it
        self.next_block += last.len();
        let published = self.begun.elapsed();
        let traced = match (self.cuts.take(), state) {
            (Some(cuts), Some(state)) => Some(self.trace_segments(&cuts, state)?),
            _ => None,
        };
        runner.wait_enqueued(submitted, Duration::from_secs(120))?;
        // a wait that outlasted its budget or read a failed peer's record left this card's: the group is fenced
        if let Some(refusal) = self
            .flag_block
            .as_ref()
            .and_then(|block| block.refusal(self.rank))
        {
            return Err(io::Error::other(refusal));
        }
        if let Some(line) = traced {
            eprintln!(
                "{line} final_us={}",
                Instant::now().duration_since(trace_epoch()).as_micros()
            );
        }
        if let Some(census) = self.census.as_ref() {
            eprintln!("tp-census {census:?}");
        }
        if crate::diagnostics::on(crate::diagnostics::Instrument::TpTrace) {
            eprintln!(
                "tp-trace hybrid width={} segments={} dispatches={} publish_us={} total_us={}",
                self.width,
                self.segments + 1,
                self.next_block,
                published.as_micros(),
                self.begun.elapsed().as_micros()
            );
        }
        self.meeting.wait()?;
        Ok(())
    }
}

impl TensorStep {
    /// **Times a traced pass's segments** ([`segment_trace`]): every segment is published and the
    /// first waits on this card's host gate; once both cards have published, the gate opens and
    /// each handoff signal is read until it falls, in the order the segments were cut. One line a
    /// pass: the opening and each segment's end in microseconds from the process's trace epoch.
    fn trace_segments(
        &self,
        cuts: &[(usize, String)],
        state: &mut TensorState,
    ) -> io::Result<String> {
        let epoch = trace_epoch();
        self.meeting.wait()?;
        let gate = state
            .trace_gate
            .as_mut()
            .ok_or_else(|| io::Error::other("a traced pass without its gate"))?;
        gate.write_u64_volatile(8, 0)?;
        let opened = Instant::now();
        let deadline = opened + Duration::from_secs(60);
        let mut ends = Vec::with_capacity(cuts.len());
        for (slot, _) in cuts {
            loop {
                if state.signals.read_u64_volatile(slot * SIGNAL_STRIDE + 8)? == 0 {
                    break;
                }
                if Instant::now() > deadline {
                    return Err(io::Error::other("a traced segment did not end"));
                }
                std::hint::spin_loop();
            }
            ends.push(Instant::now().duration_since(epoch).as_micros());
        }
        let ends: Vec<String> = ends.iter().map(u128::to_string).collect();
        let line = format!(
            "tp-seg rank={} width={} open_us={} ends_us={}",
            self.rank,
            self.width,
            opened.duration_since(epoch).as_micros(),
            ends.join(",")
        );
        static MAPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if self.rank == 0 && !MAPPED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            for (index, (slot, names)) in cuts.iter().enumerate() {
                eprintln!("tp-seg-map seg={index} slot={slot} programs={names}");
            }
        }
        Ok(line)
    }
}

/// **Whether a pass of `width` tokens compresses the pair's exchange** (TF-P02-095 S19, the lossy
/// decode mode at level 2, `requested`): a pass of more than one token and at most
/// [`EXCHANGE_TOKENS`], whose sixteen-token products write the E4M3 codes.
const fn compresses_exchange(width: usize, requested: bool) -> bool {
    requested && width > 1 && width <= EXCHANGE_TOKENS
}

/// **The word at argument 96 of a normalization that folds the exchange's sum**: the rows in the
/// low half and, above it, the scales' offset of a compressed exchange (zero when it is not).
const fn folded_rows_word(rows: usize, compressed: u64) -> u64 {
    rows as u64 | (compressed << 32)
}

/// **The arguments of the exchange's sum** `residual + (left + right)` over `count` values:
/// `AddAdd` (its operands' `forms` at [`crate::kernels::qwen::ELEMENTWISE_EXCHANGE_ARGUMENT`]
/// under the BF16 exchange), or `AddAddCompressed` with the scales' offset there when the exchange
/// is compressed.
pub(super) fn exchange_sum_arguments(
    residual: u64,
    left: u64,
    right: u64,
    count: usize,
    (compressed, forms): (u64, u64),
) -> Vec<(usize, u64)> {
    let mut arguments = elementwise_flat(
        residual,
        left,
        right,
        residual,
        count,
        if compressed == 0 {
            ElementwiseOp::AddAdd
        } else {
            ElementwiseOp::AddAddCompressed
        },
    );
    let word = if compressed != 0 { compressed } else { forms };
    if word != 0 {
        arguments.push((crate::kernels::qwen::ELEMENTWISE_EXCHANGE_ARGUMENT, word));
    }
    arguments
}

/// **The most bytes a segment prefetches beside its flag wait**: the planes of its first products, read while the
/// peers' raises cross. A quarter of the narrow slots of one sweep (256 workgroups), well within the 72 MB of L2 and
/// MALL the products behind it read from.
const PREFETCH_BESIDE_A_WAIT: usize = 1 << 20;

/// Bytes `PrefetchLines` reads one dword of (`kernel-forge`'s `copy_flat::PREFETCH_SECTOR`).
const PREFETCHED_SECTOR: usize = 64;

/// Sectors one `PrefetchLines` workgroup reads: 64 threads, four each (`kernel-forge --check` holds it against the
/// program's own step).
const PREFETCHED_SECTORS_A_WORKGROUP: usize = 256;

/// Bytes one `PrefetchLines` workgroup brings into the caches.
const PREFETCHED_A_WORKGROUP: usize = PREFETCHED_SECTORS_A_WORKGROUP * PREFETCHED_SECTOR;

/// **The load-only prefetch beside a flag wait** (TF-P02-140 stage 2, the overlap): a `PrefetchLines` dispatch a
/// plane, beside the wait (no barrier), over the planes the segment's one-row `Q8_0` and BF16 products read in order,
/// [`PREFETCH_BESIDE_A_WAIT`] bytes at most. It writes nothing, so every row's bits are the segment's alone; the
/// planes stand in L2 and the MALL when the products behind the wait read them (the lines outlive the wait's
/// system-scope invalidate: `a_planes_lines_read_before_a_pairs_handoff_serve_the_product_after_it`).
fn prefetch_beside_the_wait(plan: &[Dispatch]) -> Vec<Dispatch> {
    let mut left = PREFETCH_BESIDE_A_WAIT;
    let mut prefetch = Vec::new();
    for dispatch in plan {
        if left == 0 {
            break;
        }
        if !matches!(
            dispatch.program,
            Program::Q8GemmF16T1 | Program::Bf16GemmF16T1
        ) {
            continue;
        }
        let bytes = plane_bytes(dispatch) as usize;
        let Some(&(_, weights)) = dispatch.arguments.iter().find(|(at, _)| *at == 8) else {
            continue;
        };
        let take = bytes.min(left);
        if take == 0 {
            continue;
        }
        left -= take;
        prefetch.push(Dispatch {
            program: Program::PrefetchLines,
            barrier: false,
            workgroups: take.div_ceil(PREFETCHED_A_WORKGROUP) as u32,
            arguments: vec![(0, weights), (8, take.div_ceil(PREFETCHED_SECTOR) as u64)],
        });
    }
    prefetch
}

/// **The bytes of the plane a one-token interleaved product reads** (the review's High 3): its own rows, a workgroup's
/// group of `1 << group_shift` a workgroup, times a row's steps, never the row count word, which a share of a split
/// plane carries as the whole plane's output stride ([`with_output_stride`]).
fn plane_bytes(dispatch: &Dispatch) -> u64 {
    let word = |offset: usize| {
        dispatch
            .arguments
            .iter()
            .find(|(at, _)| *at == offset)
            .map_or(0, |(_, value)| *value)
    };
    let stated = word(28);
    let rows = stated.min(u64::from(dispatch.workgroups) << word(120));
    (super::weight_bytes(dispatch) / stated.max(1)) * rows
}

/// Whether every pair plan is printed (`--diagnostics plan-dump`).
pub(super) fn plan_dump() -> bool {
    crate::diagnostics::on(crate::diagnostics::Instrument::PlanDump)
}

#[cfg(test)]
mod head_tests {
    use super::*;
    use crate::kernels::resident::kernel_block_bytes;

    /// **A helper admits every split the drafter's card chooses** (window a49-dspine-accept2: four
    /// whole DSpine blocks, 60 proposal rows over a tile of 64, past a DFlash split's tile of 32,
    /// were refused by the helper after the drafter had met it, and the group fenced): a DSpine
    /// draft of one to eight seats of fifteen proposals, a DFlash draft only within its tile.
    #[test]
    fn a_helper_admits_every_split_the_drafter_chooses() {
        for seats in 1..=8 {
            let scanned: usize = seats * 15;
            let compact = scanned.next_power_of_two().max(16);
            assert!(
                super::split_assist_admits(scanned, compact, HEAD_SPLIT_TILE, true),
                "{seats}"
            );
        }
        assert!(super::split_assist_admits(30, 32, HEAD_SPLIT_TILE, false));
        assert!(!super::split_assist_admits(60, 64, HEAD_SPLIT_TILE, false));
        assert!(!super::split_assist_admits(129, 256, HEAD_SPLIT_TILE, true));
    }

    /// **A pair's segment folds an unmirrored pipelined product's residual addition, and keeps a
    /// mirrored partial's** (TF-P02-095 S22): the attention output projection, which both cards
    /// compute whole over the gathered rows, takes the addition after it as one card does; a
    /// recurrence's or feed-forward's partial, mirrored to the other card for the all-reduce, does
    /// not. **Mutation caught:** dropping `fold_product_residuals` from `shape_segment` keeps the
    /// first plan's addition.
    #[test]
    fn a_pair_segment_folds_the_attention_outputs_residual() {
        use crate::kernels::qwen::{
            GEMM_MXFP4_ACCUMULATE_ARGUMENT, GEMM_MXFP4_MICRO_ROWS_PER_GROUP,
            GEMM_MXFP4_MIRROR_ARGUMENT,
        };
        let (projected, hidden, rows) = (0x40_0000_u64, 0x50_0000_u64, 5_120_usize);
        let product = |mirror: u64| {
            let mut arguments = vec![
                (0, projected),
                (8, 0x9000),
                (16, 0xa000),
                (28, rows as u64),
                (36, 0),
            ];
            if mirror != 0 {
                arguments.push((GEMM_MXFP4_MIRROR_ARGUMENT, mirror));
            }
            Dispatch {
                program: Program::Mxfp4GemmF16T16,
                barrier: true,
                workgroups: (rows / GEMM_MXFP4_MICRO_ROWS_PER_GROUP) as u32,
                arguments,
            }
        };
        let add = Dispatch {
            program: Program::Elementwise,
            barrier: true,
            workgroups: (16 * rows / 256) as u32,
            arguments: elementwise_flat(
                hidden,
                hidden,
                projected,
                0,
                16 * rows,
                ElementwiseOp::Add,
            ),
        };
        let mut step = step();
        let mut plan = vec![product(0), add.clone()];
        step.shape_segment(&mut plan).expect("shaped");
        assert_eq!(plan.len(), 1);
        let word = |at: usize| {
            plan[0]
                .arguments
                .iter()
                .rev()
                .find(|(o, _)| *o == at)
                .map(|(_, v)| *v)
        };
        assert_eq!(word(0), Some(hidden));
        assert_eq!(word(GEMM_MXFP4_ACCUMULATE_ARGUMENT), Some(1));
        let mut plan = vec![product(0x7000), add];
        step.shape_segment(&mut plan).expect("shaped");
        assert_eq!(plan.len(), 2);
    }

    /// **A streamed pass's ring gate**: the segment its attention's first exchange ends waits for the
    /// layer's ready signal, no other cut takes it, and an exchange cut twice in a streamed pass is
    /// refused (the copy queue waits on each attention handoff once); every attention handoff is a
    /// distinct signal of the pass, apart from every other exchange's and the head's.
    #[test]
    fn a_streamed_pass_gates_its_attention_segment_and_cuts_each_exchange_once() {
        let mut step = step();
        assert_eq!(
            step.ring_gate_of(7)
                .expect("an unstreamed pass records nothing"),
            None
        );
        assert_eq!(step.ring_gate_of(7).expect("nor refuses a repeat"), None);
        // the test map holds one layer's exchanges: attention layer 0's cut is exchange 0
        step.stream_through_ring();
        step.ring_gate(0xabc0, 0);
        assert_eq!(
            step.ring_gate_of(1).expect("a cut"),
            None,
            "the feed-forward's cut is not the attention's"
        );
        assert_eq!(
            step.ring_gate_of(0).expect("the attention's cut"),
            Some(0xabc0)
        );
        assert!(step.ring_gate_of(0).is_err(), "an exchange cut twice");
        assert!(
            step.ring_gate_of(99).is_err(),
            "an exchange past the handoffs"
        );
        let layers = 64;
        let attention: Vec<usize> = (0..layers)
            .filter(|i| i % 4 == 3)
            .map(|i| i * EXCHANGES)
            .collect();
        let others: Vec<usize> = (0..layers)
            .flat_map(|i| (0..EXCHANGES).map(move |k| i * EXCHANGES + k))
            .filter(|exchange| !attention.contains(exchange))
            .chain(std::iter::once(layers * EXCHANGES))
            .collect();
        assert!(attention.iter().all(|exchange| !others.contains(exchange)));
        assert_eq!(others.len() + attention.len(), layers * EXCHANGES + 1);
    }

    fn step() -> TensorStep {
        TensorStep {
            remote: None,
            raw: false,
            flag_block: None,
            flags_cut: 0,
            ring_ready: None,
            ring_cuts: None,
            head_exchange: 2,
            merges: 3 + DRAFT_SIGNALS,
            grid: None,
            rank: 0,
            layers: Vec::new(),
            mixers: Vec::new(),
            heads: None,
            attention: Vec::new(),
            head: None,
            pending: None,
            fold_next: None,
            folded: None,
            turn: None,
            partial: 0x1000,
            zeros: 0,
            tree: 0,
            tree_stride: 0,
            adds: rank_tree_adds(2).expect("a pair's tree").into(),
            map: Arc::new(pair_map([0x2000, 0x3000], [0, 0])),
            next_block: 0,
            pending_gate: None,
            pending_wait: None,
            meeting: TensorMeeting::new(2),
            begun: Instant::now(),
            segments: 0,
            slot_cuts: 0,
            head_cut: false,
            width: 16,
            live: 16,
            computed: 16,
            flat_rows: 0,
            fp8_rows: false,
            fp8_tail: 0,
            fp8_narrow: Vec::new(),
            fp8_scratch: [crate::kernels::fp8_channel::CodeRegion {
                address: 0,
                bytes: 0,
            }; 2],
            census: None,
            w4a8: Vec::new(),
            compress: false,
            bf16: false,
            cuts: None,
            algorithm: ExchangeAlgorithm::OneShot,
            gathers: None,
        }
    }

    /// Rank zero's map of a pair whose other card writes into `received` and reads from `peer`.
    fn pair_map(received: [u64; 2], peer: [u64; 2]) -> ExchangeMap {
        use crate::kernels::group::SlotRoad;
        let answer = |rank: usize, received: Vec<[u64; 2]>| TensorPeer {
            rank,
            signals: 0x10_0000 * (rank as u64 + 1),
            flags: 0,
            received,
            roads: vec![SlotRoad::Peer; 2],
            logits: 0,
        };
        let peers = [
            answer(0, vec![[0, 0], received]),
            answer(1, vec![peer, [0, 0]]),
        ];
        ExchangeMap::of(TensorRank::new(0, 2).expect("a pair"), &peers, 4).expect("the map")
    }

    fn sum(stream: u64) -> Dispatch {
        Dispatch {
            program: Program::Elementwise,
            barrier: true,
            workgroups: 20,
            arguments: elementwise_flat(
                stream,
                0x1000,
                0x2000,
                stream,
                5_120,
                ElementwiseOp::AddAdd,
            ),
        }
    }

    fn norm(stream: u64, rows: u32) -> Dispatch {
        Dispatch {
            program: Program::RmsRow,
            barrier: true,
            workgroups: rows,
            arguments: norm_arguments(
                0x9000,
                stream,
                0x8000,
                5_120,
                1e-6,
                1.0 / 5_120.0,
                0,
                0,
                0,
                0,
                0,
                0,
            ),
        }
    }

    fn pending(stream: u64) -> PendingSum {
        PendingSum {
            end: 1,
            residual: stream,
            partial: 0x1000,
            received: 0x2000,
            rows: 1,
            compressed: 0,
            forms: 0,
        }
    }

    fn argument_of(dispatch: &Dispatch, offset: usize) -> Option<u64> {
        dispatch
            .arguments
            .iter()
            .find(|(at, _)| *at == offset)
            .map(|(_, value)| *value)
    }

    /// **The normalization takes the sum when it is the next dispatch after it, and only then.**
    ///
    /// **Mutation caught:** the adjacency test dropped (a dispatch between the sum and the norm
    /// would be read before the sum landed), the norm's stream not compared with the sum's (the
    /// head's norm of another row would be handed the layer's partials), or the sum kept when it was
    /// folded (the partials added twice).
    #[test]
    fn a_norm_takes_the_sum_it_follows_and_nothing_else() {
        // adjacent, same stream: the sum is dropped and the norm carries the two partials
        let mut at = step();
        at.pending = Some(pending(0x7000));
        let mut plan = vec![sum(0x7000)];
        let mut folded = norm(0x7000, 16);
        at.fold_sum(&mut plan, &mut folded);
        assert!(plan.is_empty(), "the addition is folded away");
        assert_eq!(argument_of(&folded, 80), Some(0x1000));
        assert_eq!(argument_of(&folded, 88), Some(0x2000));
        assert_eq!(argument_of(&folded, 96), Some(1));

        // something between them: both stay
        let mut at = step();
        at.pending = Some(pending(0x7000));
        let mut plan = vec![sum(0x7000), sum(0x7000)];
        let mut kept = norm(0x7000, 16);
        at.fold_sum(&mut plan, &mut kept);
        assert_eq!(plan.len(), 2);
        assert_eq!(argument_of(&kept, 96), None);

        // a norm of another stream: both stay
        let mut at = step();
        at.pending = Some(pending(0x7000));
        let mut plan = vec![sum(0x7000)];
        let mut other = norm(0x7100, 16);
        at.fold_sum(&mut plan, &mut other);
        assert_eq!(plan.len(), 1);
        assert_eq!(argument_of(&other, 96), None);

        // a norm with fewer workgroups than the sum has rows would leave rows unsummed
        let mut at = step();
        at.pending = Some(PendingSum {
            rows: 4,
            ..pending(0x7000)
        });
        let mut plan = vec![sum(0x7000)];
        let mut narrow = norm(0x7000, 2);
        at.fold_sum(&mut plan, &mut narrow);
        assert_eq!(plan.len(), 1);
    }

    /// **The BF16 exchange's sum folds as the `f32` one does, and the norm is told the forms**
    /// (TF-P02-104): the addition `AddAdd` with its operands' forms folded away, the word at 96 the
    /// rows with `RMS_EXCHANGE_FORMS` and the same forms above them — the pair's first card's
    /// (its own partial rounded, the other's stored) and its second card's (the other way round).
    ///
    /// **Mutation caught:** a folded BF16 sum whose norm reads a stored partial as `f32` rows (the
    /// forms dropped or swapped), or a BF16 sum the fold does not recognise (left as an extra
    /// dispatch).
    #[test]
    fn a_norm_takes_the_bf16_sum_and_names_its_forms() {
        use crate::kernels::qwen::{OPERAND_B_SHIFT, OPERAND_ROUNDED, OPERAND_STORED};
        for forms in [
            OPERAND_ROUNDED | (OPERAND_STORED << OPERAND_B_SHIFT),
            OPERAND_STORED | (OPERAND_ROUNDED << OPERAND_B_SHIFT),
        ] {
            let mut at = step();
            at.pending = Some(PendingSum {
                rows: 3,
                forms,
                ..pending(0x7000)
            });
            let mut plan = vec![Dispatch {
                arguments: exchange_sum_arguments(0x7000, 0x1000, 0x2000, 3 * 5_120, (0, forms)),
                ..sum(0x7000)
            }];
            let mut folded = norm(0x7000, 16);
            at.fold_sum(&mut plan, &mut folded);
            assert!(plan.is_empty(), "the BF16 addition is folded away");
            assert_eq!(argument_of(&folded, 80), Some(0x1000));
            assert_eq!(argument_of(&folded, 88), Some(0x2000));
            assert_eq!(
                argument_of(&folded, 96),
                Some(3 | ((crate::kernels::qwen::RMS_EXCHANGE_FORMS | forms) << 32))
            );
        }
    }

    /// **The BF16 exchange's writes** (TF-P02-104): a mirrored product carries the mirror's tokens
    /// with `GEMM_MXFP4_MIRROR_BF16` above them and keeps its cut; a product that does not mirror
    /// is followed by `PackBf16` into the other card's slot, `count` values.
    ///
    /// **Mutation caught:** the bit set without the rows, the rows word written over the cut, or
    /// the copy road copying `f32` rows the sum then reads as BF16.
    #[test]
    fn the_bf16_exchange_marks_the_mirror_and_packs_the_copy_road() {
        use crate::kernels::qwen::{GEMM_MXFP4_MIRROR_ARGUMENT, GEMM_MXFP4_SPLIT_ARGUMENT};
        let mut plan = vec![Dispatch {
            program: Program::Mxfp4GemmF16T16,
            barrier: true,
            workgroups: 80,
            arguments: vec![(0, 0x1000), (GEMM_MXFP4_SPLIT_ARGUMENT, 0x0203_0004)],
        }];
        assert_eq!(
            mirror_partial(&mut plan, 0x1000, 0x5000, 5, None, true),
            Some(0)
        );
        assert_eq!(
            argument_of(&plan[0], GEMM_MXFP4_SPLIT_ARGUMENT),
            Some(0x0203_0004 | ((5 | crate::kernels::qwen::GEMM_MXFP4_MIRROR_BF16) << 32))
        );
        assert_eq!(
            argument_of(&plan[0], GEMM_MXFP4_MIRROR_ARGUMENT),
            Some(0x5000)
        );
        let pack = pack_bf16(0x5000, 0x1000, 3 * 5_120);
        assert_eq!(pack.program, Program::Elementwise);
        assert_eq!(argument_of(&pack, 0), Some(0x5000));
        assert_eq!(argument_of(&pack, 8), Some(0x1000));
        assert_eq!(argument_of(&pack, 24), Some(3 * 5_120));
        assert_eq!(argument_of(&pack, 28), Some(ElementwiseOp::PackBf16 as u64));
        assert_eq!(pack.workgroups, 60);
    }

    /// **The shares of a head are the head**: contiguous runs of the same bytes whose rows sum to
    /// the vocabulary, each starting where the one before it ends, so that the product over each
    /// writes the rows the others do not and the exchange of a share moves exactly that share. For a
    /// pair they are the halves the pair always cut.
    ///
    /// **Mutation caught:** `head_share` answering rank zero's run for every rank (the second card
    /// would write the first's share), or a share that does not end where the next begins.
    #[test]
    fn the_shares_of_a_head_tile_the_vocabulary() {
        for (rows, columns, kind) in [
            (248_320, 5_120, Kind::Q6),
            (248_320, 5_120, Kind::Q4),
            (32_128, 4_096, Kind::Q6),
            (248_320, 5_120, Kind::Bf16),
            // Qwen4-35B-A3B's head as the load re-lays it
            (248_320, 2_048, Kind::Q8),
        ] {
            let block_bytes = kernel_block_bytes(kind);
            let groups = rows / 32;
            let head = Plane {
                offset: 4_096,
                scales: 0,
                rows,
                groups,
                columns,
                kind,
                bytes: groups * 32 * (columns / 256) * block_bytes,
                block_bytes,
                group_shift: 2,
                tensor_scale: 1.0,
            };
            for ranks in 2..=4 {
                let mut next = (0, head.offset);
                let mut bytes = 0;
                for rank in 0..ranks {
                    let group = TensorRank::new(rank, ranks).unwrap();
                    let share = head_share(&head, group).expect("a share");
                    let cut = rows_share(&head, share.clone()).expect("a whole run");
                    assert_eq!(
                        (share.start, cut.offset),
                        next,
                        "{kind:?} rank {rank} of {ranks}"
                    );
                    assert_eq!(cut.rows, share.len());
                    assert_eq!(cut.columns, columns);
                    // a share of a row of logits is whole copy quads, which the copy's grid rounds up
                    assert_eq!((cut.rows * 4) % COPY_QUAD_BYTES, 0);
                    if ranks == 2 {
                        assert_eq!(share, rank * rows / 2..(rank + 1) * rows / 2);
                    }
                    next = (share.end, cut.offset + cut.bytes as u64);
                    bytes += cut.bytes;
                }
                assert_eq!(next.0, rows);
                assert_eq!(bytes, head.bytes);
            }
        }
        // **a `Q8_0` head is split in whole 128-row tiles of its products, or not at all** (the review of the split
        // head, its High): three ranks of a 248,320-row head take 646, 647 and 647 tiles, where groups of 32 left
        // shares of 82,752 and 82,784 rows whose tails the tiled products never wrote; a vocabulary with a tail past
        // its last tile is not split on any group
        let q8 = |rows: usize| {
            let block_bytes = kernel_block_bytes(Kind::Q8);
            Plane {
                offset: 0,
                scales: 0,
                rows,
                groups: rows / 32,
                columns: 2_048,
                kind: Kind::Q8,
                bytes: rows * (2_048 / 256) * block_bytes,
                block_bytes,
                group_shift: 5,
                tensor_scale: 1.0,
            }
        };
        let head = q8(248_320);
        let three: Vec<Range<usize>> = (0..3)
            .map(|rank| head_share(&head, TensorRank::new(rank, 3).unwrap()).unwrap())
            .collect();
        assert_eq!(three, [0..82_688, 82_688..165_504, 165_504..248_320]);
        for ranks in 2..=4 {
            assert!(head_splits(&head, 248_320, ranks), "{ranks} ranks");
            assert!(
                !head_splits(&q8(248_352), 248_352, ranks),
                "{ranks} ranks: a 32-row tail"
            );
        }
    }

    fn shape(key_heads: usize, value_heads: usize, state: usize) -> RecurrenceShape {
        RecurrenceShape {
            gdp: None,
            state,
            key_heads,
            value_heads,
            conv_kernel: 4,
            full_attention_interval: 4,
        }
    }

    /// **The pair's walk as it was cut before the partition core** (TF-P02-095 S9 to S27): half
    /// the value heads a card, `None` unless the halves are whole steps. Kept here only to hold
    /// [`HeadSplit::of`] to it for two cards.
    fn pair_walk(rank: usize, recurrence: &RecurrenceShape) -> Option<HeadSplit> {
        let (value_heads, key_heads, state) = (
            recurrence.value_heads,
            recurrence.key_heads,
            recurrence.state,
        );
        if rank >= 2
            || key_heads == 0
            || value_heads == 0
            || !value_heads.is_multiple_of(2)
            || !(value_heads / 2 * state).is_multiple_of(BLOCK_COLUMNS)
        {
            return None;
        }
        let heads = value_heads / 2;
        let first = rank * heads;
        let end = first + heads;
        let mut runs = Vec::new();
        let mut head = first;
        while head < end {
            let shift = head % key_heads;
            let take = if shift == 0 {
                end - head
            } else {
                (key_heads - shift).min(end - head)
            };
            runs.push(HeadRun {
                first: head,
                heads: take,
                key_shift: shift,
                key_heads: key_heads - shift,
            });
            head += take;
        }
        Some(HeadSplit {
            first,
            heads,
            runs,
            state_first: 0,
        })
    }

    /// **For two cards the walk is the pair's walk**, run for run where main split the heads and
    /// `None` wherever it refused (odd heads, odd units, a state that never makes a whole step):
    /// ADR-0049 S24-1, `N = 2` runs and offsets byte for byte today's.
    #[test]
    fn a_pairs_walk_is_the_walk_it_always_was() {
        let mut compared = 0;
        for key_heads in [1, 2, 4, 8, 16, 32] {
            for value_heads in 0..=96 {
                for state in [64, 128, 256, 384, 512] {
                    let recurrence = shape(key_heads, value_heads, state);
                    for rank in 0..2 {
                        let walk = pair_walk(rank, &recurrence);
                        compared += usize::from(walk.is_some());
                        assert_eq!(
                            HeadSplit::of(rank, 2, &recurrence),
                            walk,
                            "{key_heads}/{value_heads}/{state} rank {rank}"
                        );
                    }
                }
            }
        }
        assert!(compared > 200);
    }

    /// **The cards walk every value head once, and the key head the program computes for each is
    /// the key head the model gives it**, for groups of two to eight cards. The program takes a
    /// head's key head as the head's index in its dispatch modulo the key-head count it is told of;
    /// the run's pointers are moved by the key heads it starts past. Qwen 3.8's sixteen key heads
    /// tile its forty-eight value heads three times, so the second card's first run starts eight key
    /// heads in.
    #[test]
    fn the_cards_walk_every_head_once_with_the_key_head_the_model_gives_it() {
        for (key_heads, value_heads, state) in [
            (16, 48, 128),
            (16, 32, 128),
            (4, 8, 256),
            (8, 8, 128),
            (2, 6, 256),
            (16, 6, 128),
        ] {
            let recurrence = shape(key_heads, value_heads, state);
            for ranks in 2..=8 {
                let mut walked = vec![0usize; value_heads];
                let mut split_by = 0;
                for rank in 0..ranks {
                    let Some(split) = HeadSplit::of(rank, ranks, &recurrence) else {
                        continue;
                    };
                    split_by += 1;
                    assert!(split.width(state).is_multiple_of(BLOCK_COLUMNS));
                    let steps = split.steps(state);
                    assert_eq!(steps.len() * BLOCK_COLUMNS, split.width(state));
                    assert_eq!(
                        split.runs.iter().map(|run| run.heads).sum::<usize>(),
                        split.heads
                    );
                    for run in &split.runs {
                        assert!(run.key_shift < key_heads);
                        for local in 0..run.heads {
                            let global = run.first + local;
                            walked[global] += 1;
                            let program = local % run.key_heads + run.key_shift;
                            assert_eq!(
                                program,
                                global % key_heads,
                                "{key_heads}/{value_heads}: head {global} of rank {rank}'s run at {}",
                                run.first
                            );
                        }
                    }
                }
                assert!(split_by == 0 || split_by == ranks, "all ranks or none");
                if split_by == ranks {
                    assert!(walked.iter().all(|times| *times == 1), "{walked:?}");
                }
            }
        }
        // the shape this was written for
        let recurrence = shape(16, 48, 128);
        let first = HeadSplit::of(0, 2, &recurrence).expect("card zero");
        assert_eq!(
            first.runs,
            [HeadRun {
                first: 0,
                heads: 24,
                key_shift: 0,
                key_heads: 16
            }]
        );
        let second = HeadSplit::of(1, 2, &recurrence).expect("card one");
        assert_eq!(
            second.runs,
            [
                HeadRun {
                    first: 24,
                    heads: 8,
                    key_shift: 8,
                    key_heads: 8
                },
                HeadRun {
                    first: 32,
                    heads: 16,
                    key_shift: 0,
                    key_heads: 16
                },
            ]
        );
        // three cards: 24 two-head units, 8 a card
        let third = HeadSplit::of(2, 3, &recurrence).expect("card two of three");
        assert_eq!((third.first, third.heads), (32, 16));
    }

    /// **Qwen 3.8's recurrence splits by two-head units over every group of the span** (ADR-0049
    /// slice S24-6), numbers written out: 24 units of 2 heads of 128, so three cards walk 16 heads
    /// each, five `8, 10, 10, 10, 10`, seven `6, 6, 8, 6, 8, 6, 8`, eight 6 each, contiguous from
    /// head zero; each card's output-projection steps are its heads' columns. A recurrence of three
    /// units over four cards is not split, so it stays whole on every card.
    ///
    /// **Mutation caught:** heads cut one at a time (a card's columns would not be whole steps), or
    /// a card past the units given an empty walk.
    #[test]
    fn qwen38s_recurrence_splits_by_two_head_units_for_every_group() {
        let recurrence = shape(16, 48, 128);
        for (ranks, heads) in [
            (3, vec![16, 16, 16]),
            (4, vec![12; 4]),
            (5, vec![8, 10, 10, 10, 10]),
            (6, vec![8; 6]),
            (7, vec![6, 6, 8, 6, 8, 6, 8]),
            (8, vec![6; 8]),
        ] {
            let mut next = 0;
            for (rank, wanted) in heads.iter().enumerate() {
                let split = HeadSplit::of(rank, ranks, &recurrence).expect("a share");
                assert_eq!(
                    (split.first, split.heads),
                    (next, *wanted),
                    "{rank} of {ranks}"
                );
                assert_eq!(
                    split.steps(128),
                    next * 128 / 256..(next + wanted) * 128 / 256
                );
                next += wanted;
            }
            assert_eq!(next, 48);
        }
        for rank in 0..4 {
            assert_eq!(HeadSplit::of(rank, 4, &shape(2, 6, 128)), None);
        }
        assert!(HeadSplit::of(0, 3, &shape(2, 6, 128)).is_some());
    }

    /// **An MXFP4 or BF16 run that is not whole 128-row tiles is refused, a whole one is cut**
    /// (TF-P02-095 S9 review): the tiled products round their grid down, so a run of 75,968 rows
    /// (a pair's half of a vocabulary of 151,936) would leave 64 rows of every batched pass
    /// unwritten. A feed-forward of MXFP4 is cut in units of 256 rows, so 17,472 rows (68 units and
    /// a quarter) is refused, and the shares the partition core cuts are always whole tiles.
    ///
    /// **Mutation caught:** the check dropped, or applied to the `Q4_K` and `Q6_K` runs that never
    /// had it.
    #[test]
    fn a_run_that_is_not_whole_tiles_of_its_products_is_refused() {
        let plane = |rows: usize, kind: Kind| {
            let block_bytes = kernel_block_bytes(kind);
            let groups = rows / 32;
            Plane {
                offset: 0,
                scales: 0,
                rows,
                groups,
                columns: 5_120,
                kind,
                bytes: groups * 32 * 20 * block_bytes,
                block_bytes,
                group_shift: 5,
                tensor_scale: 1.0,
            }
        };
        for (rows, run, kind, admitted) in [
            (248_320, 124_160, Kind::Bf16, true),
            (151_936, 75_968, Kind::Bf16, false),
            (17_408, 8_704, Kind::Mxfp4, true),
            (17_472, 8_736, Kind::Mxfp4, false),
            (151_936, 75_968, Kind::Q6, true),
        ] {
            assert_eq!(
                rows_share(&plane(rows, kind), 0..run).is_ok(),
                admitted,
                "{rows} rows of {kind:?}"
            );
        }
        // a card's share of a feed-forward's rows, by rule 1 over units of `lcm(tile, 256)` rows
        let feed_forward_share = |plane: &Plane, group: TensorRank| {
            crate::kernels::split::feed_forward_rows(
                plane.rows,
                row_tile(plane.kind),
                group.rank(),
                group.ranks(),
            )
        };
        let pair = TensorRank::new(0, 2).unwrap();
        assert!(feed_forward_share(&plane(17_472, Kind::Mxfp4), pair).is_err());
        // a pair keeps main's head: 151,936 BF16 rows do not halve into whole tiles
        assert!(head_share(&plane(151_936, Kind::Bf16), pair).is_err());
        for ranks in 2..=8 {
            for rank in 0..ranks {
                let group = TensorRank::new(rank, ranks).unwrap();
                let head = plane(if ranks == 2 { 248_320 } else { 151_936 }, Kind::Bf16);
                let share = head_share(&head, group).unwrap();
                assert!(rows_share(&head, share).is_ok(), "rank {rank} of {ranks}");
                let feed = plane(17_408, Kind::Mxfp4);
                let share = feed_forward_share(&feed, group).unwrap();
                assert!(rows_share(&feed, share).is_ok(), "rank {rank} of {ranks}");
            }
        }
    }

    /// Heads that do not make whole contraction steps, are fewer units than cards, or (for a pair)
    /// are an odd count of units, are not split, as main refused them: three heads of 128 are 384
    /// columns, six are three two-head units.
    #[test]
    fn heads_that_do_not_split_into_whole_steps_are_not_split() {
        assert!(HeadSplit::of(0, 2, &shape(16, 47, 128)).is_none());
        assert!(HeadSplit::of(0, 2, &shape(16, 6, 128)).is_none());
        assert!(HeadSplit::of(1, 2, &shape(16, 6, 128)).is_none());
        assert!(
            HeadSplit::of(0, 2, &shape(16, 6, 384)).is_none(),
            "three units of two heads"
        );
        assert!(
            HeadSplit::of(2, 3, &shape(16, 6, 128)).is_some(),
            "three cards of one unit"
        );
        assert!(HeadSplit::of(2, 2, &shape(16, 48, 128)).is_none());
        assert!(HeadSplit::of(0, 2, &shape(0, 48, 128)).is_none());
        assert!(
            HeadSplit::of(0, 25, &shape(16, 48, 128)).is_none(),
            "24 units"
        );
    }

    fn word(dispatch: &Dispatch, offset: usize) -> u64 {
        dispatch
            .arguments
            .iter()
            .find(|(at, _)| *at == offset)
            .map(|(_, word)| *word)
            .unwrap_or_else(|| panic!("no word at {offset}"))
    }

    /// **A walk over the whole recurrence becomes a walk over a card's heads**: every pointer the
    /// run's first head moves, moves by that head's share and no other; the workgroups are the run's
    /// heads (times the rows folded over); only the first run waits.
    #[test]
    fn a_delta_dispatch_is_cut_to_the_cards_heads() {
        let recurrence = shape(16, 48, 128);
        let split = HeadSplit::of(1, 2, &recurrence).expect("card one");
        let (state, mine) = (128u64, split.width(128) as u64);
        let rule = Dispatch {
            program: Program::DeltaRule,
            // 48 heads folded over 4 rows
            workgroups: 48 << 2,
            barrier: true,
            arguments: delta_arguments(
                0x10_0000,
                0x20_0000,
                0x30_0000,
                128,
                0x30_0000 + 2048 * 4,
                0x30_0000 + 4096 * 4,
                0x40_0000,
                0x50_0000,
                16,
                1,
                10_240,
                mine as usize,
                48,
                1e-6,
                1.0 / 128.0,
                0x60_0000,
                0x70_0000,
                0x80_0000,
                0x90_0000,
                0xa0_0000,
            ),
        };
        let runs = split_delta(&rule, &split, &recurrence);
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].workgroups, 8 << 2);
        assert_eq!(runs[1].workgroups, 16 << 2);
        assert!(runs[0].barrier);
        assert!(!runs[1].barrier, "the runs are independent");
        for (run, spec) in runs.iter().zip(&split.runs) {
            let local = (spec.first - split.first) as u64;
            let global = spec.first as u64;
            assert_eq!(word(run, 0), 0x10_0000 + local * state * 4, "output");
            assert_eq!(word(run, 104), 0x70_0000 + local * state * 4, "gate");
            assert_eq!(word(run, 112), 0x80_0000 + local * state * 2, "half form");
            assert_eq!(
                word(run, 8),
                0x20_0000 + global * state * state * 4,
                "state"
            );
            let key = spec.key_shift as u64 * state * 4;
            assert_eq!(word(run, 16), 0x30_0000 + key, "query");
            assert_eq!(word(run, 32), 0x30_0000 + 2048 * 4 + key, "key");
            assert_eq!(
                word(run, 40),
                0x30_0000 + 4096 * 4 + global * state * 4,
                "value"
            );
            assert_eq!(word(run, 48), 0x40_0000 + global * 4, "decay");
            assert_eq!(word(run, 56), 0x50_0000 + global * 4, "strength");
            assert_eq!(word(run, 120), 0x90_0000 + global * 4, "dt_bias");
            assert_eq!(word(run, 128), 0xa0_0000 + global * 4, "ssm_a");
            assert_eq!(word(run, 64), spec.key_heads as u64, "key heads");
            assert_eq!(word(run, 76), mine, "output stride");
            assert_eq!(
                word(run, 72),
                10_240,
                "the source stride is the whole row's"
            );
            assert_eq!(word(run, 80), 48, "the coefficient stride is every head's");
            assert_eq!(word(run, 96), 0x60_0000, "the norm weight is shared");
        }
        // **A card that holds its own heads' state alone** (TF-P02-099): the state and the
        // shadow's source move by the run's head less the card's first, and nothing else moves
        let mut sourced = rule.clone();
        sourced.arguments.push((136, 0x28_0000));
        let whole = split_delta(&sourced, &split, &recurrence);
        let compact = HeadSplit {
            state_first: split.first,
            ..split.clone()
        };
        let held = split_delta(&sourced, &compact, &recurrence);
        assert_eq!(held.len(), whole.len());
        for ((run, old), spec) in held.iter().zip(&whole).zip(&split.runs) {
            let local = (spec.first - split.first) as u64;
            assert_eq!(word(run, 8), 0x20_0000 + local * state * state * 4, "state");
            assert_eq!(
                word(run, 136),
                0x28_0000 + local * state * state * 4,
                "source"
            );
            for (at, value) in &run.arguments {
                if *at != 8 && *at != 136 {
                    assert_eq!(
                        word(old, *at),
                        *value,
                        "word {at} moves only with the state"
                    );
                }
            }
            assert_eq!(run.workgroups, old.workgroups);
        }
    }
}

#[cfg(test)]
mod draft_split_tests {
    //! The host arithmetic of a split draft and of the mirrored partials (TF-P02-095 S12, review
    //! L3/L4): what each card raises and waits on, where, and what fits the exchange buffers.
    use super::*;
    use crate::kernels::dflash::{
        MLP_DOWN_FIRST, MLP_INPUT, MLP_SILU_FIRST, MLP_SILU_SECOND, SPLIT_MLP_LAYERS,
        SPLIT_SIGNAL_HEAD, SPLIT_SIGNAL_TILE, SPLIT_SIGNALS, split_mlp_signal, split_signal_kind,
    };
    use tenta_tensor_parallel::drafter::raisers;

    /// The one card of a pair that raises `signal`, by the shared rule.
    fn split_signal_rank(signal: usize) -> usize {
        match raisers(split_signal_kind(signal), 2)
            .expect("a pair's raisers")
            .iter()
            .collect::<Vec<_>>()
            .as_slice()
        {
            [rank] => *rank,
            other => panic!("signal {signal} raised by {other:?} on a pair"),
        }
    }
    use crate::kernels::qwen::{GEMM_MXFP4_MIRROR_ARGUMENT, GEMM_MXFP4_SPLIT_ARGUMENT};
    use crate::kernels::resident::kernel_block_bytes;

    fn product(program: Program, output: u64) -> Dispatch {
        Dispatch {
            program,
            barrier: true,
            workgroups: 40,
            arguments: vec![
                (0, output),
                (GEMM_MXFP4_SPLIT_ARGUMENT, 0x0000_0000_0000_0a00),
            ],
        }
    }

    fn argument(dispatch: &Dispatch, offset: usize) -> Option<u64> {
        dispatch
            .arguments
            .iter()
            .rev()
            .find(|(at, _)| *at == offset)
            .map(|(_, value)| *value)
    }

    /// **The lossy decode mode compresses only the sixteen-token product's exchange** (S19): it
    /// gains the scales' offset, a single token's product mirrors its `f32` rows.
    #[test]
    fn only_the_sixteen_token_product_compresses_its_exchange() {
        use crate::kernels::qwen::GEMM_MXFP4_EXCHANGE_ARGUMENT;
        let mut plan = vec![product(Program::Mxfp4GemmF16T16, 0x1000)];
        assert_eq!(
            mirror_partial(&mut plan, 0x1000, 0x5000, 8, Some(0x14000), false),
            Some(0x14000)
        );
        assert_eq!(
            argument(&plan[0], GEMM_MXFP4_EXCHANGE_ARGUMENT),
            Some(0x14000)
        );
        let mut plan = vec![product(Program::Mxfp4GemmF16T1, 0x1000)];
        assert_eq!(
            mirror_partial(&mut plan, 0x1000, 0x5000, 1, Some(0x14000), false),
            Some(0)
        );
        assert_eq!(argument(&plan[0], GEMM_MXFP4_EXCHANGE_ARGUMENT), None);
    }

    /// **Mutation caught.** The row count written into the low word (which is the product's cut),
    /// or the mirror pushed on a product that does not write the partial.
    #[test]
    fn a_pipelined_product_of_the_partial_mirrors_its_rows_and_keeps_its_cut() {
        for program in [
            Program::Mxfp4GemmF16T1,
            Program::Mxfp4GemmF16T16,
            Program::Mxfp4GemmF16T256,
        ] {
            let mut plan = vec![product(program, 0x1000)];
            assert_eq!(
                mirror_partial(&mut plan, 0x1000, 0xbeef_0000, 9, None, false),
                Some(0)
            );
            let last = &plan[0];
            assert_eq!(
                argument(last, GEMM_MXFP4_SPLIT_ARGUMENT),
                Some(0x0a00 | 9 << 32),
                "the cut stays in the low word and the rows go in the high word"
            );
            assert_eq!(
                argument(last, GEMM_MXFP4_MIRROR_ARGUMENT),
                Some(0xbeef_0000)
            );
        }
        // a product with no cut argument gains one holding only the rows
        let mut plan = vec![Dispatch {
            arguments: vec![(0, 0x1000)],
            ..product(Program::Mxfp4GemmF16T16, 0x1000)
        }];
        assert_eq!(
            mirror_partial(&mut plan, 0x1000, 0x5000, 16, None, false),
            Some(0)
        );
        assert_eq!(
            argument(&plan[0], GEMM_MXFP4_SPLIT_ARGUMENT),
            Some(16 << 32)
        );
        // another output, another program, or no plan: nothing changes
        for (mut plan, partial) in [
            (vec![product(Program::Mxfp4GemmF16T16, 0x2000)], 0x1000),
            (vec![product(Program::Mxfp4GemmF16, 0x1000)], 0x1000),
            (Vec::new(), 0x1000),
        ] {
            let before = plan.clone();
            assert_eq!(
                mirror_partial(&mut plan, partial, 0x5000, 4, Some(64), false),
                None
            );
            assert_eq!(
                plan.iter().map(|d| d.arguments.clone()).collect::<Vec<_>>(),
                before
                    .iter()
                    .map(|d| d.arguments.clone())
                    .collect::<Vec<_>>()
            );
        }
    }

    /// **Each signal has one raiser, and the cuts raise and wait on the right card's.** The
    /// second card raises the tile, every layer's input tile and its half of the activation; the
    /// first card raises its half of the head, of the activation and of the down rows.
    #[test]
    fn every_split_draft_signal_is_raised_by_the_card_that_produces_it() {
        assert_eq!(
            DRAFT_SIGNALS,
            SPLIT_SIGNALS + crate::kernels::dflash::DSPINE_EXCHANGE_SIGNALS
        );
        assert_eq!(split_signal_rank(SPLIT_SIGNAL_TILE), 1);
        assert_eq!(split_signal_rank(SPLIT_SIGNAL_HEAD), 0);
        let mut seen = vec![SPLIT_SIGNAL_TILE, SPLIT_SIGNAL_HEAD];
        for layer in 0..SPLIT_MLP_LAYERS {
            for (part, rank) in [
                (MLP_INPUT, 1),
                (MLP_SILU_FIRST, 0),
                (MLP_SILU_SECOND, 1),
                (MLP_DOWN_FIRST, 0),
            ] {
                let signal = split_mlp_signal(layer, part);
                assert!(signal < SPLIT_SIGNALS, "signal {signal} past the slots");
                assert_eq!(split_signal_rank(signal), rank, "layer {layer} part {part}");
                seen.push(signal);
            }
        }
        let count = seen.len();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), count, "two parts share a signal");
        assert_eq!(count, SPLIT_SIGNALS);
    }

    /// **A link raises its own slots and waits on the other cards'**, one line a signal, for a
    /// group of every size: a pair's two cards wait on each other's bank exactly as before
    /// (ADR-0049 slice S24-10 changes nothing of the pair's), and past a pair the drafter (the last
    /// rank) waits on every helper's head signal and on rank zero's feed-forward signals, a helper
    /// on the drafter's tile, and only the two feed-forward cards raise or wait on the
    /// feed-forward's.
    ///
    /// **Mutation caught:** the drafter's head wait narrowed to one helper (it would scan rows a
    /// later helper has not yet written), a middle rank arming the feed-forward's signals, the
    /// tile copied to the drafter's own buffer.
    #[test]
    fn a_draft_link_addresses_one_line_a_signal_on_each_card() {
        let block_bytes = kernel_block_bytes(Kind::Q6);
        let plane = Plane {
            offset: 0,
            scales: 0,
            rows: 32,
            groups: 1,
            columns: 256,
            kind: Kind::Q6,
            bytes: block_bytes * 32,
            block_bytes,
            group_shift: 2,
            tensor_scale: 1.0,
        };
        let bank = |rank: usize| 0x10_000 * (rank as u64 + 1);
        let at = |rank: usize, signal: usize| bank(rank) + (signal * SIGNAL_STRIDE) as u64;
        for ranks in 2..=MAX_GROUP_CARDS {
            let drafter = ranks - 1;
            for rank in 0..ranks {
                let mut banks = [0; MAX_GROUP_CARDS];
                for (index, slot) in banks.iter_mut().enumerate().take(ranks) {
                    *slot = bank(index);
                }
                let mut peer_logits = [0; HEAD_PEERS];
                for (slot, peer) in peer_logits
                    .iter_mut()
                    .zip((0..ranks).filter(|p| *p != rank))
                {
                    *slot = 0x100_0000 * (peer as u64 + 1);
                }
                let mut tiles = [0; crate::kernels::dflash::SPLIT_HELPERS];
                for (slot, peer) in tiles.iter_mut().zip((0..ranks).filter(|p| *p != rank)) {
                    *slot = 0x200_0000 * (peer as u64 + 1);
                }
                let link = DraftLink {
                    rank,
                    ranks,
                    head: HeadHalf {
                        plane,
                        start: 0,
                        bytes: 128,
                        logits: 0,
                        peer_logits,
                        peers: ranks - 1,
                    },
                    rows: HEAD_SPLIT_TILE,
                    tile: 0,
                    tiles,
                    banks,
                    mlp: None,
                };
                assert_eq!(link.drafts(), rank == drafter);
                if rank != drafter {
                    assert_eq!(link.drafter_logits(), 0x100_0000 * ranks as u64);
                } else {
                    assert_eq!(link.tiles().len(), ranks - 1);
                    assert!(!link.tiles().contains(&(0x200_0000 * ranks as u64)));
                }
                // a split DSpine drafter's exchange: every card raises its own and waits on every
                // other's, in rank order
                for signal in SPLIT_SIGNALS..DRAFT_SIGNALS {
                    assert_eq!(link.raise(signal), at(rank, signal));
                    assert!(
                        link.raises(signal),
                        "signal {signal}, rank {rank} of {ranks}"
                    );
                    let others: Vec<u64> = (0..ranks)
                        .filter(|peer| *peer != rank)
                        .map(|peer| at(peer, signal))
                        .collect();
                    assert_eq!(link.wait(signal).to_vec(), others, "signal {signal}");
                }
                for signal in 0..SPLIT_SIGNALS {
                    assert_eq!(link.raise(signal), at(rank, signal));
                    let feed_forward = signal >= 2;
                    let expected: Vec<u64> = match (signal, rank == drafter) {
                        (SPLIT_SIGNAL_TILE, true) | (SPLIT_SIGNAL_HEAD, false) => Vec::new(),
                        (SPLIT_SIGNAL_TILE, false) => vec![at(drafter, signal)],
                        (SPLIT_SIGNAL_HEAD, true) => {
                            (0..drafter).map(|helper| at(helper, signal)).collect()
                        }
                        // a feed-forward signal: between rank zero and the drafter alone
                        _ if rank != 0 && rank != drafter => Vec::new(),
                        _ if split_signal_rank(signal) == usize::from(rank == drafter) => {
                            Vec::new()
                        }
                        _ => vec![at(if rank == 0 { drafter } else { 0 }, signal)],
                    };
                    assert_eq!(
                        link.wait(signal).to_vec(),
                        expected,
                        "signal {signal}, rank {rank} of {ranks}"
                    );
                    let raises = match signal {
                        SPLIT_SIGNAL_TILE => rank == drafter,
                        SPLIT_SIGNAL_HEAD => rank != drafter,
                        _ => {
                            feed_forward
                                && if split_signal_rank(signal) == 1 {
                                    rank == drafter
                                } else {
                                    rank == 0
                                }
                        }
                    };
                    assert_eq!(
                        link.raises(signal),
                        raises,
                        "signal {signal}, rank {rank} of {ranks}"
                    );
                    if ranks == 2 {
                        // the pair's road as it was: one raiser, the other card waits on it
                        assert_eq!(raises, split_signal_rank(signal) == rank);
                        if !raises {
                            assert_eq!(link.wait(signal).to_vec(), vec![at(1 - rank, signal)]);
                        }
                    }
                }
            }
        }
    }

    /// **The real links of a split draft of every group size agree with each other and run to
    /// their end** (ADR-0049 S24-10 review L1): built by [`DraftLink::of`] — the constructor
    /// `draft_link` uses — from one group's slot and bank addresses, the drafter writes its tile
    /// into the slot each helper reads it from, the feed-forward's four buffers of rank zero and the
    /// drafter name the same memory from both sides, a middle rank holds none; and the segments the
    /// backend cuts — the drafter's in `dflash::drafter_cut_signals` order (which `draft_plan_cut`
    /// holds its cuts to), each helper's in `dflash::helper_segment_signals` order (which
    /// `draft_assist_on` builds) — run to their ends as queues gated on the link's `wait`
    /// addresses, every raise one this card `raises`.
    ///
    /// **Mutation caught:** the tile written to a helper's first slot (or read from another
    /// sender's), the drafter's activation read from its slot from another card than rank zero, a
    /// helper raising its head share before awaiting the tile out of order with the drafter's cut.
    #[test]
    fn a_split_draft_of_every_group_links_its_cards_and_runs_to_its_end() {
        use crate::kernels::dflash::{drafter_cut_signals, helper_segment_signals};
        let block_bytes = kernel_block_bytes(Kind::Q6);
        let plane = Plane {
            offset: 0,
            scales: 0,
            rows: 32,
            groups: 1,
            columns: 256,
            kind: Kind::Q6,
            bytes: block_bytes * 32,
            block_bytes,
            group_shift: 2,
            tensor_scale: 1.0,
        };
        // the slot on card `card` that `sender` writes, of parity `parity`
        let slot = |card: usize, sender: usize, parity: usize| {
            0x1_0000_0000 * (card as u64 + 1)
                + 0x100_0000 * (sender as u64 + 1)
                + 0x10 * parity as u64
        };
        let layers = 5;
        for ranks in 2..=MAX_GROUP_CARDS {
            let drafter = ranks - 1;
            let mut banks = [0; MAX_GROUP_CARDS];
            for (rank, bank) in banks.iter_mut().enumerate().take(ranks) {
                *bank = 0x10_000 * (rank as u64 + 1);
            }
            let links: Vec<DraftLink> = (0..ranks)
                .map(|rank| {
                    let slot_from: Vec<[u64; 2]> = (0..ranks)
                        .map(|sender| [slot(rank, sender, 0), slot(rank, sender, 1)])
                        .collect();
                    let slot_on: Vec<[u64; 2]> = (0..ranks)
                        .map(|peer| [slot(peer, rank, 0), slot(peer, rank, 1)])
                        .collect();
                    let mut peer_logits = [0; HEAD_PEERS];
                    for (at, peer) in peer_logits
                        .iter_mut()
                        .zip((0..ranks).filter(|p| *p != rank))
                    {
                        *at = 0x7000_0000 + peer as u64;
                    }
                    DraftLink::of(
                        (rank, ranks),
                        HeadHalf {
                            plane,
                            start: 0,
                            bytes: 128,
                            logits: 0x7000_0000 + rank as u64,
                            peer_logits,
                            peers: ranks - 1,
                        },
                        (&slot_from, &slot_on),
                        banks,
                    )
                    .expect("a link for every rank")
                })
                .collect();
            // the tile: the drafter writes into each helper's second slot from it
            let helpers: Vec<usize> = (0..drafter).collect();
            assert_eq!(links[drafter].tiles().len(), helpers.len());
            for (index, helper) in helpers.iter().enumerate() {
                assert_eq!(links[drafter].tiles()[index], slot(*helper, drafter, 1));
                assert_eq!(links[*helper].tile, links[drafter].tiles()[index]);
                assert_eq!(
                    links[*helper].drafter_logits(),
                    0x7000_0000 + drafter as u64
                );
            }
            // the feed-forward, between rank zero and the drafter alone, the same memory both ways
            let (zero, last) = (
                links[0].mlp.expect("rank zero's feed-forward"),
                links[drafter].mlp.expect("the drafter's feed-forward"),
            );
            assert_eq!(zero.input, slot(0, drafter, 0));
            assert_eq!(
                last.input, zero.input,
                "the drafter writes rank zero's input tile"
            );
            assert_eq!(zero.silu, slot(0, drafter, 1) + DRAFT_SILU_OFFSET);
            assert_eq!(last.peer_silu, zero.silu);
            assert_eq!(last.silu, slot(drafter, 0, 1));
            assert_eq!(zero.peer_silu, last.silu);
            assert_eq!(last.projected, slot(drafter, 0, 0));
            assert_eq!(zero.projected, last.projected);
            for (middle, link) in links.iter().enumerate().take(drafter).skip(1) {
                assert!(link.mlp.is_none(), "rank {middle} of {ranks}");
            }
            // every card's segments: (the addresses it waits on, the address it raises)
            let mut queues: Vec<Vec<(Vec<u64>, Option<u64>)>> = Vec::new();
            for (rank, link) in links.iter().enumerate() {
                let mut queue = Vec::new();
                if rank == drafter {
                    let mut wait = None;
                    for (raise, next) in drafter_cut_signals(layers, true) {
                        queue.push((
                            wait.map(|signal| link.wait(signal).to_vec())
                                .unwrap_or_default(),
                            raise.map(|signal| link.raise(signal)),
                        ));
                        wait = next;
                    }
                    queue.push((
                        wait.map(|signal| link.wait(signal).to_vec())
                            .unwrap_or_default(),
                        None,
                    ));
                } else {
                    let mlp = rank == 0;
                    for (wait, raise) in helper_segment_signals(if mlp { layers } else { 0 }, mlp) {
                        queue.push((
                            wait.map(|signal| link.wait(signal).to_vec())
                                .unwrap_or_default(),
                            raise.map(|signal| link.raise(signal)),
                        ));
                    }
                }
                for (_, raise) in &queue {
                    if let Some(address) = raise {
                        let signal = ((address - banks[rank]) as usize) / SIGNAL_STRIDE;
                        assert!(
                            link.raises(signal),
                            "rank {rank} of {ranks} raises {signal}"
                        );
                    }
                }
                queues.push(queue);
            }
            let mut raised: Vec<u64> = Vec::new();
            let mut at = vec![0; ranks];
            loop {
                let mut moved = false;
                for rank in 0..ranks {
                    while let Some((waits, raise)) = queues[rank].get(at[rank]) {
                        if !waits.iter().all(|wait| raised.contains(wait)) {
                            break;
                        }
                        raised.extend(raise.iter());
                        at[rank] += 1;
                        moved = true;
                    }
                }
                if !moved {
                    break;
                }
            }
            for rank in 0..ranks {
                assert_eq!(
                    at[rank],
                    queues[rank].len(),
                    "rank {rank} of {ranks} stopped"
                );
            }
            // the drafter's last segment waits on every helper's head share
            let head = links[drafter].wait(crate::kernels::dflash::SPLIT_SIGNAL_HEAD);
            assert_eq!(head.len(), helpers.len());
        }
    }

    /// **A drafter of another shape drafts alone rather than writing past a buffer** (review L3).
    #[test]
    fn a_split_draft_fits_its_exchange_buffers_or_is_not_split() {
        // Qwen 3.8 27B and its DFlash 2 drafter
        assert!(draft_split_fits(
            5_120,
            5_120,
            17_408,
            HEAD_SPLIT_TILE,
            None
        ));
        assert!(draft_split_fits(
            5_120,
            5_120,
            17_408,
            HEAD_SPLIT_TILE,
            Some(16)
        ));
        // a head tile past the activation's offset
        assert!(!draft_split_fits(5_120, 5_120, 17_408, 128, None));
        // a drafter narrower than the target: the first card's down rows would land at the wrong
        // stride
        assert!(draft_split_fits(
            5_120,
            4_096,
            17_408,
            HEAD_SPLIT_TILE,
            None
        ));
        assert!(!draft_split_fits(
            5_120,
            4_096,
            17_408,
            HEAD_SPLIT_TILE,
            Some(16)
        ));
        // an activation tile past the exchange buffer
        let exchange = MAX_TENSOR_WIDTH * 5_120 * 4;
        let rows = (exchange - DRAFT_SILU_OFFSET as usize) / (17_408 * 2) + 1;
        assert!(!draft_split_fits(
            5_120,
            5_120,
            17_408,
            HEAD_SPLIT_TILE,
            Some(rows)
        ));
        assert!(draft_split_fits(
            5_120,
            5_120,
            17_408,
            HEAD_SPLIT_TILE,
            Some(rows - 1)
        ));
    }
}

#[cfg(test)]
mod exchange_compression_tests {
    //! The lossy decode mode's compressed exchange (TF-P02-095 S19, S20 review M3): the gate, the
    //! sum's operation and scales word, and the folded normalization's word.
    use super::*;

    fn word(arguments: &[(usize, u64)], offset: usize) -> Option<u64> {
        arguments
            .iter()
            .rev()
            .find(|(at, _)| *at == offset)
            .map(|(_, value)| *value)
    }

    /// Only a requested pass of more than one token and at most two token tiles compresses.
    #[test]
    fn only_a_requested_tile_of_several_tokens_compresses() {
        assert!(compresses_exchange(8, true));
        assert!(compresses_exchange(EXCHANGE_TOKENS, true));
        assert!(!compresses_exchange(1, true));
        assert!(!compresses_exchange(EXCHANGE_TOKENS + 1, true));
        assert!(!compresses_exchange(8, false));
    }

    /// A compressed exchange's sum is `AddAddCompressed` with the scales' offset; a plain one is
    /// `AddAdd` with no exchange word.
    #[test]
    fn the_sum_names_its_operation_and_the_scales() {
        let plain = exchange_sum_arguments(0x100, 0x200, 0x300, 640, (0, 0));
        assert_eq!(word(&plain, 28), Some(ElementwiseOp::AddAdd as u64));
        assert_eq!(
            word(&plain, crate::kernels::qwen::ELEMENTWISE_EXCHANGE_ARGUMENT),
            None
        );
        // the BF16 exchange's sum is `AddAdd` with its operands' forms (TF-P02-104)
        let forms = crate::kernels::qwen::OPERAND_ROUNDED
            | (crate::kernels::qwen::OPERAND_STORED << crate::kernels::qwen::OPERAND_B_SHIFT);
        let bf16 = exchange_sum_arguments(0x100, 0x200, 0x300, 640, (0, forms));
        assert_eq!(word(&bf16, 28), Some(ElementwiseOp::AddAdd as u64));
        assert_eq!(
            word(&bf16, crate::kernels::qwen::ELEMENTWISE_EXCHANGE_ARGUMENT),
            Some(forms)
        );
        let compressed = exchange_sum_arguments(0x100, 0x200, 0x300, 640, (0x5000, 0));
        assert_eq!(
            word(&compressed, 28),
            Some(ElementwiseOp::AddAddCompressed as u64)
        );
        assert_eq!(
            word(
                &compressed,
                crate::kernels::qwen::ELEMENTWISE_EXCHANGE_ARGUMENT
            ),
            Some(0x5000)
        );
        assert_eq!(word(&compressed, 0), Some(0x100));
        assert_eq!(word(&compressed, 8), Some(0x200));
        assert_eq!(word(&compressed, 16), Some(0x300));
    }

    /// The folded normalization carries the rows low and the scales' offset high.
    #[test]
    fn the_folded_norm_carries_the_scales_offset_in_the_high_word() {
        assert_eq!(folded_rows_word(8, 0), 8);
        assert_eq!(folded_rows_word(8, 0x5_0000), 8 | (0x5_0000 << 32));
        assert_eq!(folded_rows_word(8, 0x5_0000) >> 32, 0x5_0000);
        assert_eq!(folded_rows_word(8, 0x5_0000) & 0xffff_ffff, 8);
    }
}

#[cfg(test)]
mod head_mirror_tests {
    //! A split head's rows written into the other card's buffer by the product (TF-P02-095 S22).
    use super::*;
    use crate::kernels::qwen::{GEMM_MXFP4_MIRROR_ARGUMENT, GEMM_MXFP4_SPLIT_ARGUMENT};

    /// **The BF16 products, the pipelined MXFP4 ones, the FP8 ones and (since 2026-12-12) the `Q8_0` ones mirror the
    /// tile's first rows; each guard
    /// refuses a case of its own**: a product that carries no mirror, no rows, and rows that are not
    /// the tile's first in order (the mirror takes a count of tokens from the first). The
    /// single-token BF16 form mirrors since TF-P02-104 (a flat pass's rows and the single row).
    /// Removing any guard mirrors its case.
    #[test]
    fn a_split_heads_product_mirrors_only_the_tiles_first_rows() {
        let rows: Vec<usize> = (0..8).collect();
        for program in [
            Program::Bf16GemmF16,
            Program::Bf16GemmF16T1,
            Program::Bf16GemmF16T16,
            Program::Bf16GemmF16T32,
            Program::Mxfp4GemmF16T16,
            Program::Fp8ChannelT256,
            Program::Fp8ChannelR32T16,
            Program::Fp8ChannelR64T16,
            Program::Fp8ChannelR64T64,
        ] {
            assert!(head_mirrors(program, &rows), "{program:?}");
        }
        assert!(!head_mirrors(Program::Q6GemmF16T16, &rows));
        assert!(head_mirrors(Program::Q8GemmF16T16, &rows));
        assert!(!head_mirrors(Program::Bf16GemmF16T16, &[]));
        assert!(!head_mirrors(Program::Bf16GemmF16T16, &[0, 2, 3]));
        assert!(!head_mirrors(Program::Bf16GemmF16T16, &[1, 2, 3]));
    }

    /// **The mirror's token count lands in the split word's high half and keeps its low half**, and
    /// the mirror's address is its own word, so the eight-byte stores in list order leave both.
    /// **Mutation caught:** the count pushed as its own word at the next four bytes (it would clear
    /// the address's low half), or the low half of a split word overwritten.
    #[test]
    fn the_mirrors_count_and_address_survive_the_argument_block() {
        let mut product = Dispatch {
            program: Program::Bf16GemmF16T16,
            barrier: true,
            workgroups: 970,
            arguments: vec![(0, 0x1000), (GEMM_MXFP4_SPLIT_ARGUMENT, 7)],
        };
        mirror_rows(&mut product, 0xdead_0000, 8);
        let mut block = [0u8; crate::kernels::program::KERNARG_BLOCK];
        for (offset, value) in &product.arguments {
            block[*offset..*offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        let word = |at: usize| u32::from_le_bytes(block[at..at + 4].try_into().unwrap());
        let pointer = |at: usize| u64::from_le_bytes(block[at..at + 8].try_into().unwrap());
        assert_eq!(word(GEMM_MXFP4_SPLIT_ARGUMENT), 7);
        assert_eq!(word(GEMM_MXFP4_SPLIT_ARGUMENT + 4), 8);
        assert_eq!(pointer(GEMM_MXFP4_MIRROR_ARGUMENT), 0xdead_0000);
        let mut plain = Dispatch {
            program: Program::Bf16GemmF16T16,
            barrier: true,
            workgroups: 970,
            arguments: vec![(0, 0x1000)],
        };
        mirror_rows(&mut plain, 0xbeef_0000, 3);
        let mut block = [0u8; crate::kernels::program::KERNARG_BLOCK];
        for (offset, value) in &plain.arguments {
            block[*offset..*offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(
            u32::from_le_bytes(
                block[GEMM_MXFP4_SPLIT_ARGUMENT + 4..][..4]
                    .try_into()
                    .unwrap()
            ),
            3
        );
        assert_eq!(
            u64::from_le_bytes(block[GEMM_MXFP4_MIRROR_ARGUMENT..][..8].try_into().unwrap()),
            0xbeef_0000
        );
    }
}

#[cfg(test)]
mod tree_tests {
    //! **The hybrid engine's sums for a group of more than two cards** (ADR-0049 rule 2, slice
    //! S24-6), run over a model of the card's memory: one value an address.
    use super::*;
    use crate::kernels::group::SlotRoad;
    use std::collections::BTreeMap;
    use tenta_tensor_parallel::partition::rank_tree_sum;

    /// The address of rank `receiver`'s slot of parity `parity` that `sender` writes into.
    fn slot(receiver: usize, sender: usize, parity: usize) -> u64 {
        // apart for every group up to thirty-two cards (S24-12b): a receiver's slots in a
        // 4 GiB window of their own, past every signal, partial, scratch and stream below
        0x1_0000_0000 * (receiver as u64 + 1)
            + 0x100_0000 * sender as u64
            + 0x80_0000 * parity as u64
    }

    /// Rank `rank`'s map of a group of `ranks`, every card's answer addressing every sender.
    fn group_map(rank: usize, ranks: usize, exchanges: usize) -> ExchangeMap {
        let answers: Vec<TensorPeer> = (0..ranks)
            .map(|receiver| TensorPeer {
                rank: receiver,
                signals: 0x100_0000 * (receiver as u64 + 1),
                flags: 0,
                received: (0..ranks)
                    .map(|sender| {
                        if sender == receiver {
                            [0, 0]
                        } else {
                            [slot(receiver, sender, 0), slot(receiver, sender, 1)]
                        }
                    })
                    .collect(),
                roads: vec![SlotRoad::Peer; ranks],
                logits: 0,
            })
            .collect();
        ExchangeMap::of(
            TensorRank::new(rank, ranks).expect("a group"),
            &answers,
            exchanges,
        )
        .expect("the map")
    }

    /// The partial and the tree's scratch of rank `rank`, apart from every slot.
    const fn partial(rank: usize) -> u64 {
        0x40_0000_0000 + 0x100_0000 * rank as u64
    }
    const fn scratch(rank: usize) -> u64 {
        0x50_0000_0000 + 0x100_0000 * rank as u64
    }
    const STRIDE: u64 = 0x1_0000;
    const STREAM: u64 = 0x60_0000_0000;

    fn group_step(rank: usize, ranks: usize) -> TensorStep {
        TensorStep {
            remote: None,
            raw: false,
            flag_block: None,
            flags_cut: 0,
            ring_ready: None,
            ring_cuts: None,
            head_exchange: 2,
            merges: 3 + DRAFT_SIGNALS,
            grid: None,
            rank,
            layers: Vec::new(),
            mixers: Vec::new(),
            heads: None,
            attention: Vec::new(),
            head: None,
            pending: None,
            fold_next: None,
            folded: None,
            turn: None,
            partial: partial(rank),
            zeros: 0,
            tree: scratch(rank),
            tree_stride: STRIDE,
            adds: rank_tree_adds(ranks).expect("a tree").into(),
            map: Arc::new(group_map(rank, ranks, 4)),
            next_block: 0,
            pending_gate: None,
            pending_wait: None,
            meeting: TensorMeeting::new(ranks),
            begun: Instant::now(),
            segments: 0,
            slot_cuts: 0,
            head_cut: false,
            width: 1,
            live: 1,
            computed: 1,
            flat_rows: 0,
            fp8_rows: false,
            fp8_tail: 0,
            fp8_narrow: Vec::new(),
            fp8_scratch: [crate::kernels::fp8_channel::CodeRegion {
                address: 0,
                bytes: 0,
            }; 2],
            census: None,
            w4a8: Vec::new(),
            compress: false,
            bf16: false,
            cuts: None,
            algorithm: ExchangeAlgorithm::OneShot,
            gathers: Some(4),
        }
    }

    fn word(dispatch: &Dispatch, offset: usize) -> u64 {
        dispatch
            .arguments
            .iter()
            .rev()
            .find(|(at, _)| *at == offset)
            .map_or(0, |(_, value)| *value)
    }

    /// Runs a plan of elementwise adds as a device would, one after another, over one value an
    /// address (`Add`: `a + b`; `AddAdd`: `c + (a + b)`).
    fn run(plan: &[Dispatch], memory: &mut BTreeMap<u64, f32>) {
        for dispatch in plan {
            assert_eq!(dispatch.program, Program::Elementwise);
            let read = |memory: &BTreeMap<u64, f32>, at: u64| {
                *memory
                    .get(&at)
                    .unwrap_or_else(|| panic!("{at:#x} is read before it is written"))
            };
            let (a, b) = (
                read(memory, word(dispatch, 8)),
                read(memory, word(dispatch, 16)),
            );
            let value = match word(dispatch, 28) {
                op if op == ElementwiseOp::Add as u64 => a + b,
                op if op == ElementwiseOp::AddAdd as u64 => {
                    read(memory, word(dispatch, 32)) + (a + b)
                }
                op => panic!("operation {op}"),
            };
            memory.insert(word(dispatch, 0), value);
        }
    }

    /// Partials of mixed magnitudes, the first of a fixed sequence whose rank-tree sum and
    /// left-to-right sum round apart (from four cards on, where the two orders differ): the order
    /// shows in the bits.
    fn partials(ranks: usize) -> Vec<f32> {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        loop {
            let values: Vec<f32> = (0..ranks)
                .map(|rank| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
                    (unit + 0.5) * 10f32.powi(rank as i32 % 3 * 2 - 2)
                })
                .collect();
            let sequential = values.iter().copied().reduce(|a, b| a + b).unwrap_or(0.0);
            if ranks < 4 || rank_tree_sum(&values).to_bits() != sequential.to_bits() {
                return values;
            }
        }
    }

    /// **Every card of a group of three to thirty-two adds every card's partial by the rank tree and
    /// holds the same residual**, bit for bit `residual + rank_tree_sum(partials)`: its own partial
    /// at its rank's leaf, every peer's from that peer's slot of the exchange's parity, `N − 2`
    /// adds into its scratch and the root's operands added to the stream; and its copies go to
    /// every peer's slot for its rank of the same parity.
    ///
    /// **Mutation caught:** a card's own partial first (rather than at its leaf: the cards would
    /// hold different bits), a peer read from the other parity's slot, the tree left-to-right
    /// (`((p0 + p1) + p2) + p3` for four), the root's operands swapped with the stream, or a copy
    /// to the wrong peer's slot.
    #[test]
    fn every_card_of_a_group_sums_by_the_rank_tree() {
        let residual = 0.875_f32;
        for ranks in 3..=crate::kernels::group::MAX_GROUP_CARDS {
            let values = partials(ranks);
            let expected = residual + rank_tree_sum(&values);
            for exchange in [2, 3] {
                for rank in 0..ranks {
                    let mut step = group_step(rank, ranks);
                    // the copies of this card's partial: one into every peer's slot for its rank,
                    // seven peers a list copy (S24-12b)
                    let copies = copy_list(&step.tree_copies(exchange & 1, 8, 1, None));
                    assert_eq!(copies.len(), (ranks - 1).div_ceil(7), "{ranks}");
                    let targets: Vec<(u64, u64)> = copies
                        .iter()
                        .flat_map(list_ranges)
                        .map(|(destination, source, quads)| {
                            assert_eq!(quads, 2, "eight values, two quads");
                            (destination, source)
                        })
                        .collect();
                    let wanted: Vec<(u64, u64)> = (0..ranks)
                        .filter(|peer| *peer != rank)
                        .map(|peer| (slot(peer, rank, exchange & 1), partial(rank)))
                        .collect();
                    assert_eq!(targets, wanted, "{ranks} rank {rank}");
                    let mut plan = Vec::new();
                    step.tree_sum(&mut plan, exchange & 1, STREAM, (8, 1), (None, 0, false))
                        .unwrap();
                    assert_eq!(plan.len(), ranks - 1, "N − 2 adds and the stream's");
                    let mut memory = BTreeMap::new();
                    memory.insert(STREAM, residual);
                    memory.insert(partial(rank), values[rank]);
                    for sender in (0..ranks).filter(|sender| *sender != rank) {
                        memory.insert(slot(rank, sender, exchange & 1), values[sender]);
                        // the other parity's slot holds a stale partial nobody may read
                        memory.insert(slot(rank, sender, 1 - (exchange & 1)), f32::NAN);
                    }
                    run(&plan, &mut memory);
                    assert_eq!(
                        memory[&STREAM].to_bits(),
                        expected.to_bits(),
                        "{ranks} rank {rank} exchange {exchange}"
                    );
                    // the last sum is the pair's form, folded as the pair's is
                    let pending = step.pending.expect("the sum is pending");
                    assert_eq!((pending.end, pending.residual), (plan.len(), STREAM));
                    assert_eq!(pending.compressed, 0, "a larger group's exchange is f32");
                }
            }
        }
    }

    /// **The ranges of a list copy**, `(destination, source, quads)`, as the program reads them: the
    /// count in the low word at `0x0`, each range at `0x8 + 24 r`; every range is given the same
    /// workgroups, the high word, which must cover its quads.
    fn list_ranges(dispatch: &Dispatch) -> Vec<(u64, u64, u64)> {
        let head = word(dispatch, 0);
        let (count, reach) = (head & 0xffff_ffff, head >> 32);
        assert!(count as usize <= crate::kernels::stage::COPY_LIST_RANGES);
        assert_eq!(u64::from(dispatch.workgroups), count * reach);
        (0..count as usize)
            .map(|range| {
                let at = 8 + 24 * range;
                let quads = word(dispatch, at + 16);
                assert!(quads <= reach * 512, "a range past its workgroups");
                (word(dispatch, at), word(dispatch, at + 8), quads)
            })
            .collect()
    }

    /// Runs a plan of copies and elementwise adds as a device would, value by value: a copy moves
    /// `4 · quads` values of four bytes, an add runs over its count.
    fn run_values(plan: &[Dispatch], memory: &mut BTreeMap<u64, f32>) {
        let read = |memory: &BTreeMap<u64, f32>, at: u64| {
            *memory
                .get(&at)
                .unwrap_or_else(|| panic!("{at:#x} is read before it is written"))
        };
        for dispatch in plan {
            match dispatch.program {
                Program::CopyFlat => {
                    let (to, from) = (word(dispatch, 0), word(dispatch, 8));
                    for value in 0..word(dispatch, 16) * 4 {
                        let moved = read(memory, from + 4 * value);
                        memory.insert(to + 4 * value, moved);
                    }
                }
                Program::CopyList => {
                    for (to, from, quads) in list_ranges(dispatch) {
                        for value in 0..quads * 4 {
                            let moved = read(memory, from + 4 * value);
                            memory.insert(to + 4 * value, moved);
                        }
                    }
                }
                Program::Elementwise => {
                    for value in 0..word(dispatch, 24) {
                        let at = |offset: usize| word(dispatch, offset) + 4 * value;
                        let (a, b) = (read(memory, at(8)), read(memory, at(16)));
                        let sum = match word(dispatch, 28) {
                            op if op == ElementwiseOp::Add as u64 => a + b,
                            op if op == ElementwiseOp::AddAdd as u64 => {
                                read(memory, at(32)) + (a + b)
                            }
                            op => panic!("operation {op}"),
                        };
                        memory.insert(at(0), sum);
                    }
                }
                program => panic!("{program:?}"),
            }
        }
    }

    /// **Two-shot answers one-shot's bits on every card** (ADR-0049 decision 5, slice S24-9): for
    /// every group of three to eight, each card's stream after the reduce-scatter, its own slice's
    /// rank tree and the all-gather holds, element by element, `residual + rank_tree_sum` of the
    /// cards' partials — what one-shot's adds leave there — and every card the same stream. Run
    /// phase by phase over a model of every card's memory: the copies each card sends before its
    /// first cut, the owners' sums and gathers behind the first gate, the gathered copies behind
    /// the second; every other slot of each parity holds NaN until written, so a read of an
    /// unwritten slice or the wrong parity fails.
    ///
    /// **Mutation caught:** an owner summing its slice out of rank order (its own partial first), a
    /// slice copied to another rank's slot or at another offset, the gather into the reduce's
    /// parity, the root's operands swapped with the stream, or a slice cut off a block.
    #[test]
    fn two_shot_answers_one_shots_bits_on_every_card() {
        const HIDDEN: usize = 400;
        let stream = |rank: usize| 0xd000_0000 + 0x100_0000 * rank as u64;
        for ranks in 3..=8 {
            for rows in [1, 3] {
                let elements = rows * HIDDEN;
                let mut generator = 0x9e37_79b9_7f4a_7c15_u64;
                let mut next = || {
                    generator ^= generator << 13;
                    generator ^= generator >> 7;
                    generator ^= generator << 17;
                    let exponent = (generator % 21) as i32 - 10;
                    let mantissa = 1.0 + (generator >> 20) as f32 / (1_u64 << 44) as f32;
                    let sign = if generator & 1 == 0 { 1.0 } else { -1.0 };
                    sign * mantissa * 2.0_f32.powi(exponent)
                };
                let values: Vec<Vec<f32>> = (0..ranks)
                    .map(|_| (0..elements).map(|_| next()).collect())
                    .collect();
                let residual: Vec<f32> = (0..elements).map(|_| next()).collect();
                let mut memory = BTreeMap::new();
                for (rank, card) in values.iter().enumerate() {
                    for (at, (value, stream_value)) in card.iter().zip(&residual).enumerate() {
                        memory.insert(partial(rank) + 4 * at as u64, *value);
                        memory.insert(stream(rank) + 4 * at as u64, *stream_value);
                    }
                }
                let (parity, gathered) = (0, 1);
                let mut steps: Vec<(TensorStep, TwoShot)> = (0..ranks)
                    .map(|rank| {
                        let step = group_step(rank, ranks);
                        let two = TwoShot::of(step.map.group(), elements)
                            .unwrap()
                            .expect("every slice holds a block");
                        (step, two)
                    })
                    .collect();
                for (step, two) in &steps {
                    run_values(&two.scatter(&step.map, parity, step.partial), &mut memory);
                }
                for (step, two) in &mut steps {
                    let mut plan = Vec::new();
                    step.two_shot_sum(
                        &mut plan,
                        (parity, gathered),
                        stream(step.rank),
                        (two, None, false),
                    )
                    .unwrap();
                    run_values(&plan, &mut memory);
                }
                for (step, two) in &steps {
                    run_values(
                        &two.gathered(&step.map, gathered, stream(step.rank)),
                        &mut memory,
                    );
                }
                for rank in 0..ranks {
                    for at in 0..elements {
                        let partials: Vec<f32> = values.iter().map(|card| card[at]).collect();
                        let expected = residual[at] + rank_tree_sum(&partials);
                        assert_eq!(
                            memory[&(stream(rank) + 4 * at as u64)].to_bits(),
                            expected.to_bits(),
                            "{ranks} cards, {rows} rows, rank {rank}, element {at}"
                        );
                    }
                }
            }
        }
    }

    /// **A byte-addressed model of every card's memory**, for the compressed exchange, whose codes
    /// are bytes: `f32` values stored little-endian, a copy moving bytes, the elementwise pass's
    /// `Add`, `AddAdd` and `Decode` run value by value with the program's own addressing.
    #[derive(Default)]
    struct Bytes(BTreeMap<u64, u8>);

    impl Bytes {
        fn byte(&self, at: u64) -> u8 {
            *self
                .0
                .get(&at)
                .unwrap_or_else(|| panic!("{at:#x} is read before it is written"))
        }
        fn f32(&self, at: u64) -> f32 {
            f32::from_le_bytes(std::array::from_fn(|index| self.byte(at + index as u64)))
        }
        fn set_f32(&mut self, at: u64, value: f32) {
            for (index, byte) in value.to_le_bytes().into_iter().enumerate() {
                self.0.insert(at + index as u64, byte);
            }
        }
        /// **An addition's operand** at argument `offset`, element `value`, in the form the
        /// exchange word's field at `shift` names (TF-P02-104): `f32`, `f32` rounded to BF16, or a
        /// stored BF16 value two bytes at the element's index.
        fn operand(
            &self,
            dispatch: &Dispatch,
            offset: usize,
            forms: u64,
            shift: u64,
            value: u64,
        ) -> f32 {
            use crate::kernels::qwen::{OPERAND_ROUNDED, OPERAND_STORED};
            let base = word(dispatch, offset);
            match (forms >> shift) & 3 {
                0 => self.f32(base + 4 * value),
                OPERAND_ROUNDED => bf16_value(self.f32(base + 4 * value)),
                OPERAND_STORED => {
                    let at = base + 2 * value;
                    let half = u16::from_le_bytes([self.byte(at), self.byte(at + 1)]);
                    f32::from_bits(u32::from(half) << 16)
                }
                form => panic!("form {form}"),
            }
        }

        fn run(&mut self, plan: &[Dispatch]) {
            use tenta_tensor_parallel::partition::e4m3_decode;
            for dispatch in plan {
                match dispatch.program {
                    Program::CopyFlat => {
                        let (to, from) = (word(dispatch, 0), word(dispatch, 8));
                        for byte in 0..word(dispatch, 16) * 16 {
                            let moved = self.byte(from + byte);
                            self.0.insert(to + byte, moved);
                        }
                    }
                    Program::CopyList => {
                        for (to, from, quads) in list_ranges(dispatch) {
                            for byte in 0..quads * 16 {
                                let moved = self.byte(from + byte);
                                self.0.insert(to + byte, moved);
                            }
                        }
                    }
                    Program::Elementwise => {
                        let scales = word(
                            dispatch,
                            crate::kernels::qwen::ELEMENTWISE_EXCHANGE_ARGUMENT,
                        );
                        for value in 0..word(dispatch, 24) {
                            let at = |offset: usize| word(dispatch, offset) + 4 * value;
                            let result = match word(dispatch, 28) {
                                op if op == ElementwiseOp::Decode as u64 => {
                                    let codes = word(dispatch, 8);
                                    let code = self.byte(codes + value);
                                    let scale = self.f32(codes + scales + value / 16 * 4);
                                    e4m3_decode(&[code], &[scale])[0]
                                }
                                op if op == ElementwiseOp::Add as u64 => {
                                    self.operand(dispatch, 8, scales, 0, value)
                                        + self.operand(dispatch, 16, scales, 2, value)
                                }
                                op if op == ElementwiseOp::AddAdd as u64 => {
                                    self.f32(at(32))
                                        + (self.operand(dispatch, 8, scales, 0, value)
                                            + self.operand(dispatch, 16, scales, 2, value))
                                }
                                // **the BF16 pack** (TF-P02-104): two bytes a value
                                op if op == ElementwiseOp::PackBf16 as u64 => {
                                    let half = bf16_bits(self.f32(at(8)));
                                    let to = word(dispatch, 0) + 2 * value;
                                    for (index, byte) in half.to_le_bytes().into_iter().enumerate()
                                    {
                                        self.0.insert(to + index as u64, byte);
                                    }
                                    continue;
                                }
                                op => panic!("operation {op}"),
                            };
                            self.set_f32(at(0), result);
                        }
                    }
                    program => panic!("{program:?}"),
                }
            }
        }
    }

    /// **The W4A8 narrow products' gather targets on every group size** (TF-P02-104): a pair's are
    /// the two slots the other card writes its heads into (what `pair_from` named before), and a group
    /// past a pair gathers no attended row (each card projects its own heads), so it hands none, not
    /// the zero address twice.
    ///
    /// **Mutation caught:** a group past a pair handed `pair_from`'s zeros as gather targets.
    #[test]
    fn a_groups_gather_targets_are_the_pairs_slots_or_none() {
        for rank in 0..2 {
            let map = group_map(rank, 2, 4);
            assert_eq!(map.gather_slots(), vec![map.pair_from(0), map.pair_from(1)]);
            assert!(map.gather_slots().iter().all(|slot| *slot != 0));
        }
        for ranks in [3, 4, 8] {
            assert!(group_map(0, ranks, 4).gather_slots().is_empty(), "{ranks}");
        }
    }

    /// The BF16 exchange's rounding restated (TF-P02-104): the BF16 nearest `value`, ties to even,
    /// `0x7fc0` for every NaN.
    fn bf16_bits(value: f32) -> u16 {
        if value.is_nan() {
            return 0x7fc0;
        }
        let bits = value.to_bits();
        (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }

    fn bf16_value(value: f32) -> f32 {
        f32::from_bits(u32::from(bf16_bits(value)) << 16)
    }

    /// **The pair is the rank tree of two, with its sum's bits unchanged** (TF-P02-104, the one
    /// exchange road): each card's sum is one dispatch, `residual + (P0 + P1)` in leaf order. On the
    /// first card that is today's pair sum argument for argument (`f32`), or with its BF16 forms
    /// `ROUNDED, STORED` (the `AddAddBf16` it replaces: `c + (bf16(own) + received)`); on the second
    /// card the same two operands in leaf order (the other card's first), which is the pair's
    /// `own + received` by commutativity — every BF16 NaN is `0x7fc0`, so the bits are the same, and
    /// the device test `the_bf16_sum_and_pack_follow_the_definition` holds the two orders equal on the
    /// card. Its digest pins the plan of both cards under both exchanges.
    ///
    /// **Mutation caught:** the pair's sum built from a road of its own again (an extra dispatch, or
    /// a peer read from another slot or parity), its own partial stored rather than rounded, or the
    /// forms of the second card not swapped with its operands.
    #[test]
    fn a_pair_is_the_tree_of_two_and_its_sum_is_the_pairs() {
        use crate::kernels::qwen::{OPERAND_B_SHIFT, OPERAND_ROUNDED, OPERAND_STORED};
        let count = 3 * 5_120;
        // FNV-1a over every argument's offset and value, in plan order
        let mut digest = 0xcbf2_9ce4_8422_2325_u64;
        for bf16 in [false, true] {
            for rank in 0..2 {
                for parity in 0..2 {
                    let mut step = group_step(rank, 2);
                    let mut plan = Vec::new();
                    step.tree_sum(&mut plan, parity, STREAM, (5_120, 3), (None, 0, bf16))
                        .unwrap();
                    assert_eq!(plan.len(), 1, "one add: the root's");
                    let (own, peer) = (partial(rank), slot(rank, 1 - rank, parity));
                    let own_form = if bf16 { OPERAND_ROUNDED } else { 0 };
                    let peer_form = if bf16 { OPERAND_STORED } else { 0 };
                    let expected = if rank == 0 {
                        exchange_sum_arguments(
                            STREAM,
                            own,
                            peer,
                            count,
                            (0, own_form | (peer_form << OPERAND_B_SHIFT)),
                        )
                    } else {
                        exchange_sum_arguments(
                            STREAM,
                            peer,
                            own,
                            count,
                            (0, peer_form | (own_form << OPERAND_B_SHIFT)),
                        )
                    };
                    assert_eq!(plan[0].arguments, expected, "rank {rank} bf16 {bf16}");
                    if rank == 0 && !bf16 {
                        // today's pair sum, argument for argument: `AddAdd` and no exchange word
                        assert_eq!(
                            plan[0].arguments,
                            elementwise_flat(
                                STREAM,
                                own,
                                peer,
                                STREAM,
                                count,
                                ElementwiseOp::AddAdd
                            )
                        );
                    }
                    for (at, value) in &plan[0].arguments {
                        for byte in (*at as u64)
                            .to_le_bytes()
                            .into_iter()
                            .chain(value.to_le_bytes())
                        {
                            digest = (digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                        }
                    }
                }
            }
        }
        assert_eq!(
            digest, PAIR_SUM_DIGEST,
            "the pair's sums moved: {digest:#x}"
        );
    }

    /// The digest of the pair's sums, both cards, both exchanges, both parities
    /// ([`a_pair_is_the_tree_of_two_and_its_sum_is_the_pairs`]).
    const PAIR_SUM_DIGEST: u64 = 0xa766_3e27_7c75_97ed;

    /// **Every card of a group of two to eight sums the BF16 exchange by the rank tree, one-shot and
    /// two-shot alike (a two-shot forced on the pair included)** (TF-P02-104, owner decision of 2026-11-08: the BF16 exchange on every group
    /// size): each card packs its partial once into its staging and copies it (or each two-shot
    /// slice of it) into every peer's slot for its rank, two bytes a value; once they have landed
    /// it adds the rank tree over its own partial rounded and every peer's stored values, the inner
    /// sums `f32`; every card's stream then holds, element by element, `residual +
    /// rank_tree_sum(bf16(p_i))` — the pair's `residual + (bf16(p0) + bf16(p1))` at two — over a
    /// byte model of every card's memory, NaNs, both zeros and ties among the partials.
    ///
    /// **Mutation caught:** a card's own partial read stored from a staging nobody wrote, or read
    /// unrounded (its bits would differ from its peers'), a peer's values read at the `f32` offset,
    /// an inner sum read as BF16, a slice copied at its `f32` offset, or the staging overwritten by
    /// an add before its copies ran.
    #[test]
    fn every_card_of_a_bf16_group_sums_by_the_rank_tree() {
        use tenta_tensor_parallel::partition::ExchangeAlgorithm as Algorithm;
        const HIDDEN: usize = 400;
        let stream = |rank: usize| 0xd000_0000 + 0x100_0000 * rank as u64;
        for ranks in 2..=8 {
            for rows in [1, 3] {
                for algorithm in [Algorithm::OneShot, Algorithm::TwoShot] {
                    let elements = rows * HIDDEN;
                    let mut generator = 0x2545_f491_4f6c_dd1d_u64 ^ ranks as u64;
                    let mut next = || {
                        generator ^= generator << 13;
                        generator ^= generator >> 7;
                        generator ^= generator << 17;
                        let exponent = (generator % 21) as i32 - 10;
                        let mantissa = 1.0 + (generator >> 20) as f32 / (1_u64 << 44) as f32;
                        let sign = if generator & 1 == 0 { 1.0 } else { -1.0 };
                        sign * mantissa * 2.0_f32.powi(exponent)
                    };
                    let mut values: Vec<Vec<f32>> = (0..ranks)
                        .map(|_| (0..elements).map(|_| next()).collect())
                        .collect();
                    for (rank, card) in values.iter_mut().enumerate() {
                        card[rank] = f32::NAN;
                        card[ranks + 1] = -0.0;
                        card[ranks + 2] = f32::from_bits(0x3f80_8000);
                        card[ranks + 3] = f32::from_bits(0x3f81_8000);
                    }
                    let residual: Vec<f32> = (0..elements).map(|_| next()).collect();
                    let mut memory = Bytes::default();
                    for (rank, card) in values.iter().enumerate() {
                        for (at, (value, stream_value)) in card.iter().zip(&residual).enumerate() {
                            memory.set_f32(partial(rank) + 4 * at as u64, *value);
                            memory.set_f32(stream(rank) + 4 * at as u64, *stream_value);
                        }
                    }
                    let mut steps: Vec<TensorStep> = (0..ranks)
                        .map(|rank| {
                            let mut step = group_step(rank, ranks);
                            step.bf16 = true;
                            step
                        })
                        .collect();
                    let twos: Vec<TwoShot> = steps
                        .iter()
                        .map(|step| {
                            TwoShot::of(step.map.group(), elements)
                                .unwrap()
                                .expect("every slice holds a block")
                        })
                        .collect();
                    // every card's writes before its cut
                    for (step, two) in steps.iter().zip(&twos) {
                        let mut plan = Vec::new();
                        match (ranks, algorithm) {
                            // a pair packs straight into the other card's slot: its whole partial
                            // one-shot, the other card's slice two-shot (forced)
                            (2, Algorithm::OneShot) => plan.push(pack_bf16(
                                step.map.slot_on[1 - step.rank][0],
                                step.partial,
                                elements,
                            )),
                            (2, Algorithm::TwoShot) => {
                                let (slot, source, values) =
                                    two.pair_bf16_slice(&step.map, 0, step.partial);
                                plan.push(pack_bf16(slot, source, values));
                            }
                            (_, Algorithm::OneShot) => {
                                plan.push(pack_bf16(step.staging(), step.partial, elements));
                                plan.extend(copy_list(&step.bf16_copies(0, elements)));
                            }
                            (_, Algorithm::TwoShot) => {
                                plan.push(pack_bf16(step.staging(), step.partial, two.elements()));
                                plan.extend(copy_list(&two.scatter_bf16_ranges(
                                    &step.map,
                                    0,
                                    step.staging(),
                                )));
                            }
                        }
                        memory.run(&plan);
                    }
                    for (step, two) in steps.iter_mut().zip(&twos) {
                        let mut plan = Vec::new();
                        match algorithm {
                            Algorithm::OneShot => step
                                .tree_sum(
                                    &mut plan,
                                    0,
                                    stream(step.rank),
                                    (HIDDEN, rows),
                                    (None, 0, true),
                                )
                                .unwrap(),
                            Algorithm::TwoShot => step
                                .two_shot_sum(
                                    &mut plan,
                                    (0, 1),
                                    stream(step.rank),
                                    (two, None, true),
                                )
                                .unwrap(),
                        }
                        memory.run(&plan);
                    }
                    if algorithm == Algorithm::TwoShot {
                        for (step, two) in steps.iter().zip(&twos) {
                            memory.run(&two.gathered(&step.map, 1, stream(step.rank)));
                        }
                    }
                    for rank in 0..ranks {
                        for at in 0..elements {
                            let leaves: Vec<f32> =
                                values.iter().map(|card| bf16_value(card[at])).collect();
                            let expected = residual[at] + rank_tree_sum(&leaves);
                            let got = memory.f32(stream(rank) + 4 * at as u64);
                            assert!(
                                got.to_bits() == expected.to_bits()
                                    || (got.is_nan() && expected.is_nan()),
                                "{ranks} cards {rows} rows {algorithm:?} rank {rank} element {at}: \
                                 {got:?} against {expected:?}"
                            );
                            let first = memory.f32(stream(0) + 4 * at as u64);
                            assert_eq!(got.to_bits(), first.to_bits(), "every card the same bits");
                        }
                    }
                }
            }
        }
    }

    /// **The E4M3 exchange past a pair is the tensor-parallel crate's compressed all-reduce on every
    /// card, one-shot and two-shot alike** (ADR-0049 decision 5, slice S24-9): each card's partial
    /// written as the sixteen-token product writes it (`partition::e4m3_encode`, measured equal to
    /// the kernel's), its codes and scales copied (whole, or by slice), every card's decoded by
    /// every card that sums it, its own included, and the rank tree over the values; every card's
    /// stream then holds `residual + rank_tree_sum(decoded)` at every value, which is
    /// `partition::compressed_all_reduce`'s, for groups of three to eight, both algorithms.
    ///
    /// **Mutation caught:** a card summing its own `f32` partial instead of its decoded codes (its
    /// bits would differ from its peers'), a slice's scales taken from the wrong sixteen (the
    /// decode's scale argument not shifted for the slice), the decoded values written over the
    /// codes, or a slice of codes copied without its scales.
    #[test]
    fn a_compressed_exchange_past_a_pair_is_the_crates_on_every_card() {
        use tenta_tensor_parallel::partition::{
            ExchangeAlgorithm as Algorithm, compressed_all_reduce, e4m3_encode,
        };
        const HIDDEN: usize = 400;
        let stream = |rank: usize| 0xd000_0000 + 0x100_0000 * rank as u64;
        for ranks in 3..=8 {
            for rows in [3, 8] {
                let elements = rows * HIDDEN;
                let layout = Compressed {
                    scales: (EXCHANGE_TOKENS * HIDDEN) as u64,
                    decoded: (EXCHANGE_TOKENS * HIDDEN + EXCHANGE_TOKENS * HIDDEN / 4) as u64,
                };
                let mut generator = 0x0123_4567_89ab_cdef_u64 ^ (ranks * 31 + rows) as u64;
                let mut next = || {
                    generator ^= generator << 13;
                    generator ^= generator >> 7;
                    generator ^= generator << 17;
                    let exponent = (generator % 15) as i32 - 7;
                    let mantissa = 1.0 + (generator >> 20) as f32 / (1_u64 << 44) as f32;
                    let sign = if generator & 1 == 0 { 1.0 } else { -1.0 };
                    sign * mantissa * 2.0_f32.powi(exponent)
                };
                let partials: Vec<Vec<f32>> = (0..ranks)
                    .map(|_| (0..elements).map(|_| next()).collect())
                    .collect();
                let residual: Vec<f32> = (0..elements).map(|_| next()).collect();
                let expected = compressed_all_reduce(&partials, Algorithm::OneShot).unwrap();
                for algorithm in [Algorithm::OneShot, Algorithm::TwoShot] {
                    let mut memory = Bytes::default();
                    for (rank, partial_values) in partials.iter().enumerate() {
                        // the buffer holds bytes already: a copy of scales rounds up to whole
                        // quads and reads (and carries) a few past the last scale
                        for at in 0..layout.decoded {
                            memory.0.insert(partial(rank) + at, 0);
                        }
                        let (codes, scales) = e4m3_encode(partial_values);
                        for (at, code) in codes.iter().enumerate() {
                            memory.0.insert(partial(rank) + at as u64, *code);
                        }
                        for (at, scale) in scales.iter().enumerate() {
                            memory.set_f32(partial(rank) + layout.scales + 4 * at as u64, *scale);
                        }
                        for (at, value) in residual.iter().enumerate() {
                            memory.set_f32(stream(rank) + 4 * at as u64, *value);
                        }
                    }
                    let mut steps: Vec<TensorStep> =
                        (0..ranks).map(|rank| group_step(rank, ranks)).collect();
                    let twos: Vec<TwoShot> = steps
                        .iter()
                        .map(|step| TwoShot::of(step.map.group(), elements).unwrap().unwrap())
                        .collect();
                    match algorithm {
                        Algorithm::OneShot => {
                            for step in &steps {
                                memory.run(&copy_list(&step.tree_copies(
                                    0,
                                    HIDDEN,
                                    rows,
                                    Some(layout),
                                )));
                            }
                            for step in &mut steps {
                                let mut plan = Vec::new();
                                step.tree_sum(
                                    &mut plan,
                                    0,
                                    stream(step.rank),
                                    (HIDDEN, rows),
                                    (Some(layout), 0, false),
                                )
                                .unwrap();
                                memory.run(&plan);
                            }
                        }
                        Algorithm::TwoShot => {
                            for (step, two) in steps.iter().zip(&twos) {
                                memory.run(&copy_list(&two.scatter_compressed_ranges(
                                    &step.map,
                                    0,
                                    step.partial,
                                    layout,
                                )));
                            }
                            for (step, two) in steps.iter_mut().zip(&twos) {
                                let mut plan = Vec::new();
                                step.two_shot_sum(
                                    &mut plan,
                                    (0, 1),
                                    stream(step.rank),
                                    (two, Some(layout), false),
                                )
                                .unwrap();
                                memory.run(&plan);
                            }
                            for (step, two) in steps.iter().zip(&twos) {
                                memory.run(&two.gathered(&step.map, 1, stream(step.rank)));
                            }
                        }
                    }
                    for (rank, card) in expected.iter().enumerate() {
                        for (at, sum) in card.iter().enumerate() {
                            let want = residual[at] + sum;
                            assert_eq!(
                                memory.f32(stream(rank) + 4 * at as u64).to_bits(),
                                want.to_bits(),
                                "{algorithm:?} {ranks} cards {rows} rows rank {rank} value {at}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// **A width two-shot cannot cut runs one-shot** (S24-9 review L2): an exchange that is not
    /// whole blocks of sixteen values (its last slice's quads would round up past it) or narrower
    /// than a block a card. Mutation caught: the alignment check dropped.
    #[test]
    fn a_width_two_shot_cannot_cut_stays_one_shot() {
        let group = TensorRank::new(1, 3).unwrap();
        assert!(TwoShot::of(group, 5_120).unwrap().is_some());
        assert!(
            TwoShot::of(group, 5_120 + 4).unwrap().is_none(),
            "not whole blocks"
        );
        assert!(
            TwoShot::of(group, 5_120 - 8).unwrap().is_none(),
            "not whole blocks"
        );
        assert!(
            TwoShot::of(group, 32).unwrap().is_none(),
            "a card's slice of no block"
        );
        assert!(TwoShot::of(group, 48).unwrap().is_some());
    }

    /// The exchanges a Qwen 3.8 pass cuts, in order (64 layers, every fourth a full-attention
    /// one): a recurrent layer its mixer's (`2i`) when the recurrence splits and its feed-forward's
    /// (`2i + 1`); an attention layer, when attention splits, its gather (`2i`, a pair) or its
    /// output projection's all-reduce (`2i`, a larger group: ADR-0049 S24-7), and its
    /// feed-forward's. **A model of the sequence, not a trace**: a pass is built only against a
    /// card's runner, so this writes out the order the layer loop cuts in (`mixer_out`,
    /// `attention_out` or `gather`, then `ffn`, each `cut` once); the emulated runs on the card are
    /// what hold the built passes to it.
    fn qwen38_cuts(recurrence_splits: bool, attention_splits: bool) -> Vec<usize> {
        qwen38_grid_cuts(recurrence_splits, attention_splits, false)
    }

    /// [`qwen38_grid_cuts`] of a group past a pair whose all-reduces run two-shot (ADR-0049
    /// S24-9): every all-reduce — a mixer's, an attention layer's output projection's, a
    /// feed-forward's — cuts its reduce-scatter as exchange `e` and its all-gather right after as
    /// `gather_exchange(64, grid) + e`; a grid's merge stays one cut.
    fn qwen38_two_shot_cuts(recurrence: bool, attention: bool, grid: bool) -> Vec<usize> {
        let mut cuts = Vec::new();
        for exchange in qwen38_grid_cuts(recurrence, attention, grid) {
            cuts.push(exchange);
            if exchange < merge_exchange(64) {
                cuts.push(gather_exchange(64, grid) + exchange);
            }
        }
        cuts
    }

    /// [`qwen38_cuts`] with the grid's merge (ADR-0049 S24-8): an attention layer of a grid card
    /// cuts its merge exchange (`merge_exchange(64) + i`) before its output projection's
    /// all-reduce, three exchanges an attention layer.
    fn qwen38_grid_cuts(recurrence_splits: bool, attention_splits: bool, grid: bool) -> Vec<usize> {
        let mut cuts = Vec::new();
        for layer in 0..64 {
            let attention = (layer + 1) % 4 == 0;
            if attention && attention_splits && grid {
                cuts.push(merge_exchange(64) + layer);
            }
            if (attention && attention_splits) || (!attention && recurrence_splits) {
                cuts.push(layer * EXCHANGES);
            }
            cuts.push(layer * EXCHANGES + 1);
        }
        cuts
    }

    /// Whether a slot rule lets a sender overwrite a slot its receiver has not read: cut `k + 1`'s
    /// partial is written behind cut `k`'s gate — the same gate behind which the receiver reads cut
    /// `k`'s slot — so the two must use different slots; cut `k + 2` is ordered after the read.
    fn races(parity: impl Fn(usize, usize) -> usize, cuts: &[usize]) -> Option<usize> {
        (1..cuts.len()).find(|&k| parity(k - 1, cuts[k - 1]) == parity(k, cuts[k]))
    }

    /// **No receive slot is written before the gate that orders its last read** (ADR-0049 S24-6
    /// review, high): the slot parity of a pass's `k`-th cut is `slot_parity(k)`, alternating, for
    /// every shape a Qwen 3.8 group cuts — a group of more than two (attention whole: an attention
    /// layer cuts its feed-forward alone), a pair splitting attention, a pair whose attention stays
    /// whole (a narrow cache), a recurrence kept whole. For the pair that splits both, the k-th cut
    /// is exchange `k`, so its slots are the exchange-numbered ones they always were, bit for bit.
    ///
    /// A grid card (ADR-0049 S24-8) cuts three exchanges an attention layer — the merge of its
    /// slices' records, its output projection's all-reduce and its feed-forward's — and the
    /// alternation holds for it as for every other sequence.
    ///
    /// **Mutation caught:** the parity taken from the exchange's number again (the rule before the
    /// review): two feed-forward exchanges in a row around every attention layer share the odd slot.
    /// **A merge of more slices than its program reads is refused by name** (S24-8 review L2):
    /// one to eight slices are admitted — eight is the merge program's source pointers, the
    /// arguments below its slice count at `0x48` — and a ninth, or none, is refused before a copy
    /// of the merge is planned.
    ///
    /// **Mutation caught:** the bound dropped (a ninth pointer written over the slice count) or
    /// moved off the program's arguments.
    #[test]
    fn a_merge_of_more_slices_than_its_program_reads_is_refused() {
        assert_eq!(GRID_MERGE_SOURCES, (0x48 - 0x08) / 8);
        // the shared rule plans no grid the merge cannot fold (ABI 24, S24-12b)
        assert_eq!(
            GRID_MERGE_SOURCES,
            tenta_tensor_parallel::residency::GRID_MERGE_SLICES
        );
        for slices in 1..=GRID_MERGE_SOURCES {
            assert!(admit_merge_sources(slices).is_ok(), "{slices}");
        }
        for slices in [0, GRID_MERGE_SOURCES + 1, 16] {
            let refusal = admit_merge_sources(slices).expect_err("no merge program");
            assert_eq!(refusal.kind(), io::ErrorKind::InvalidInput);
            assert!(refusal.to_string().contains("grid merge of"), "{refusal}");
        }
    }

    /// **T9 of the chained greedy design (ABI 44 group 41): every pass of a pair cuts an even
    /// number of slot exchanges**, so a chained pass's first cut lands on parity zero exactly as
    /// the pass before it left the slots (`slot_parity` of a pass's own cuts, counted from zero each
    /// pass): the last parity-zero slot of pass `N` was read before the handoff of its last cut,
    /// which pass `N + 1` starts behind. Every layer pattern of the admitted hybrid shapes —
    /// the 27B's 64 layers and the small hybrids' 24, an attention layer every fourth — with the
    /// recurrence and the attention each split or whole, one-shot and two-shot, at every width a
    /// step pass runs (the cut sequence is the layers', not the rows'). The grid's merge (past four
    /// ranks) is no pair's.
    ///
    /// **Mutation caught:** a layer pattern that cuts one exchange more (an odd count), which the
    /// chained pair must refuse rather than start on the wrong slot.
    /// **The head's cut is no slot exchange** (the pair's second chained round was `BUSY` on the
    /// card: every pass with a split head cuts its slot exchanges and then the head's, an odd count,
    /// and the chained rule read the cuts): the 27B pair's 128 slot exchanges and its head are 129
    /// cuts and 128 slot exchanges.
    ///
    /// **Mutation caught:** counting the head's cut as a slot exchange again.
    #[test]
    fn the_heads_cut_is_no_slot_exchange() {
        let pass = qwen38_cuts(true, true).len();
        assert_eq!(pass, 128);
        assert_eq!(slot_exchanges(pass + 1, true), pass);
        assert_eq!(slot_exchanges(pass, false), pass);
        assert_eq!(slot_exchanges(0, true), 0);
        assert_eq!(slot_exchanges(pass + 1, true) % 2, 0);
    }

    #[test]
    fn every_pair_pass_cuts_an_even_number_of_slot_exchanges() {
        let cuts_of = |layers: usize, recurrence: bool, attention: bool| -> Vec<usize> {
            let mut cuts = Vec::new();
            for layer in 0..layers {
                let is_attention = (layer + 1) % 4 == 0;
                if (is_attention && attention) || (!is_attention && recurrence) {
                    cuts.push(layer * EXCHANGES);
                }
                cuts.push(layer * EXCHANGES + 1);
            }
            cuts
        };
        for layers in [64, 24] {
            for width in 1..=16 {
                for (recurrence, attention) in
                    [(true, true), (true, false), (false, true), (false, false)]
                {
                    let cuts = cuts_of(layers, recurrence, attention);
                    assert_eq!(
                        cuts.len() % 2,
                        0,
                        "{layers} layers, width {width}: recurrence {recurrence} attention \
                         {attention} cuts {} exchanges",
                        cuts.len()
                    );
                    assert_eq!(races(|k, _| slot_parity(k), &cuts), None);
                    // and across the boundary: the next pass's first cut follows this one's last
                    let mut two = cuts.clone();
                    two.extend(cuts.iter().copied());
                    assert_eq!(
                        races(|k, _| slot_parity(k % cuts.len()), &two),
                        None,
                        "{layers} layers: a chained pass's first cut reuses the last one's slot"
                    );
                }
            }
        }
        // the model the pair's own tests cut: the 27B's one-shot and two-shot sequences
        for (recurrence, attention) in [(true, true), (true, false), (false, true), (false, false)]
        {
            assert_eq!(qwen38_cuts(recurrence, attention).len() % 2, 0);
            assert_eq!(
                qwen38_two_shot_cuts(recurrence, attention, false).len() % 2,
                0
            );
        }
        // the mutation: one exchange more is odd, and the boundary then reuses a slot
        let mut odd = cuts_of(24, true, true);
        odd.push(odd.last().copied().unwrap_or(0) + 1);
        assert_eq!(odd.len() % 2, 1);
        let mut two = odd.clone();
        two.extend(odd.iter().copied());
        assert!(races(|k, _| slot_parity(k % odd.len()), &two).is_some());
    }

    #[test]
    fn no_slot_is_reused_before_its_read_is_ordered() {
        for (recurrence, attention) in [(true, false), (true, true), (false, false), (false, true)]
        {
            let cuts = qwen38_cuts(recurrence, attention);
            assert_eq!(
                races(|k, _| slot_parity(k), &cuts),
                None,
                "recurrence {recurrence} attention {attention}"
            );
        }
        // the frozen pair's cuts are its exchanges, so its slots did not move
        let pair = qwen38_cuts(true, true);
        assert!(
            pair.iter()
                .enumerate()
                .all(|(k, e)| *e == k / 2 * EXCHANGES + k % 2)
        );
        assert!(
            pair.iter()
                .enumerate()
                .all(|(k, e)| slot_parity(k) == e & 1)
        );
        // the exchange-numbered rule races wherever a layer cuts one exchange
        let group = qwen38_cuts(true, false);
        // layer 2's feed-forward (5) and layer 3's, the first attention layer (7)
        assert_eq!(races(|_, exchange| exchange & 1, &group), Some(6));
        assert!(races(|_, exchange| exchange & 1, &qwen38_cuts(false, false)).is_some());
        assert_eq!(races(|_, exchange| exchange & 1, &pair), None);
        // **Every group's own cut sequence, as its rules decide it** (S24-7): the recurrence by
        // `HeadSplit::of`, the attention by the residency rule — split by key heads for groups of
        // two to four (the attention layer then cuts its output projection's all-reduce past a
        // pair), whole past the key heads — and no slot is reused before its read is ordered
        let shape = RecurrenceShape {
            gdp: None,
            state: 128,
            key_heads: 16,
            value_heads: 48,
            conv_kernel: 4,
            full_attention_interval: 4,
        };
        let facts = ShapeFacts {
            layer_kinds: None,
            engine: ShardEngine::Hybrid,
            layers: 64,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            recurrence: Some(RecurrenceFacts {
                value_heads: 48,
                key_heads: 16,
                state: 128,
            }),
        };
        // the grid past the key heads (S24-8), and a pair's grid of two slices
        let forced = tenta_tensor_parallel::residency::AttentionInputs {
            grid_slices: Some(2),
            ..tenta_tensor_parallel::residency::AttentionInputs::default()
        };
        for (ranks, inputs) in (2..=8)
            .map(|ranks| {
                (
                    ranks,
                    tenta_tensor_parallel::residency::AttentionInputs::default(),
                )
            })
            .chain([(2, forced), (4, forced)])
        {
            let recurrence = HeadSplit::of(0, ranks, &shape).is_some();
            let split = tenta_tensor_parallel::residency::attention_split(&facts, ranks, inputs);
            let attention = split.places().unwrap().is_some();
            let grid = matches!(
                split,
                tenta_tensor_parallel::residency::AttentionSplit::Grid(_)
            );
            assert!(attention, "{ranks}");
            assert_eq!(grid, ranks > 4 || inputs.grid_slices.is_some(), "{ranks}");
            let cuts = qwen38_grid_cuts(recurrence, attention, grid);
            // a split attention cuts two exchanges a layer, a grid's three
            assert_eq!(
                cuts.len(),
                64 + usize::from(recurrence) * 48 + 16 + usize::from(grid) * 16,
                "{ranks}"
            );
            assert_eq!(races(|k, _| slot_parity(k), &cuts), None, "{ranks}");
            // a grid's merges are signals of their own, after the split draft's
            assert!(
                cuts.iter()
                    .filter(|exchange| **exchange >= merge_exchange(64))
                    .count()
                    == usize::from(grid) * 16
            );
        }
        // the exchange-numbered rule races where a layer cuts three exchanges as where it cuts one
        let grid = qwen38_grid_cuts(true, true, true);
        assert!(races(|_, exchange| exchange & 1, &grid).is_some());
        // **Two-shot past a pair** (S24-9): every all-reduce cuts twice, and no slot is reused
        // before its read is ordered for any group's sequence; every gather is a signal of its own,
        // past the merges and inside the bank. The gather of exchange `e` lands on the parity after
        // its reduce's, so an owner's sum is never written over the slices it reads.
        for ranks in 3..=8 {
            let recurrence = HeadSplit::of(0, ranks, &shape).is_some();
            let grid = ranks > 4;
            let cuts = qwen38_two_shot_cuts(recurrence, true, grid);
            let reduces = 64 + usize::from(recurrence) * 48 + 16;
            assert_eq!(cuts.len(), 2 * reduces + usize::from(grid) * 16, "{ranks}");
            assert_eq!(races(|k, _| slot_parity(k), &cuts), None, "{ranks}");
            let gathers: Vec<usize> = cuts
                .iter()
                .copied()
                .filter(|exchange| *exchange >= gather_exchange(64, grid))
                .collect();
            assert_eq!(gathers.len(), reduces, "{ranks}");
            assert!(
                gathers
                    .iter()
                    .all(|exchange| *exchange < bank_signals(64, grid, true)),
                "{ranks}"
            );
            for (k, exchange) in cuts.iter().enumerate() {
                if *exchange >= gather_exchange(64, grid) {
                    assert_ne!(slot_parity(k), slot_parity(k - 1), "{ranks} cut {k}");
                }
            }
        }
        // the exchange-numbered rule races under two-shot too: a reduce and its gather of one
        // exchange number share a parity
        assert!(
            races(
                |_, exchange| exchange & 1,
                &qwen38_two_shot_cuts(true, true, false)
            )
            .is_some()
        );
    }

    /// **The root of a group's tree is folded into the normalization that reads the stream**, as
    /// the pair's sum is: the norm then carries the root's two operands.
    ///
    /// **Mutation caught:** the fold reading the card's own partial rather than the root's left
    /// operand (the fold would add one rank's partial in place of the tree).
    #[test]
    fn a_groups_last_sum_folds_into_the_norm() {
        let mut step = group_step(1, 4);
        let mut plan = Vec::new();
        step.tree_sum(&mut plan, 1, STREAM, (5_120, 1), (None, 0, false))
            .unwrap();
        let root = plan.last().cloned().unwrap();
        let mut norm = Dispatch {
            program: Program::RmsRow,
            barrier: true,
            workgroups: 1,
            arguments: norm_arguments(
                0x9000,
                STREAM,
                0x8000,
                5_120,
                1e-6,
                1.0 / 5_120.0,
                0,
                0,
                0,
                0,
                0,
                0,
            ),
        };
        step.fold_sum(&mut plan, &mut norm);
        assert_eq!(
            plan.len(),
            2,
            "the root's add is folded away, the inner adds stay"
        );
        assert_eq!(word(&norm, 80), word(&root, 8));
        assert_eq!(word(&norm, 88), word(&root, 16));
        // four cards: the root adds the scratch's two sums, never a partial
        assert_eq!(word(&norm, 80), scratch(1));
        assert_eq!(word(&norm, 88), scratch(1) + STRIDE);
    }

    /// **A group's share of the head reaches every other card's buffer, the pair's alone is
    /// mirrored**: the buffers in rank order, the pair's one its peer.
    #[test]
    fn a_head_share_names_every_peer_and_mirrors_only_a_pairs() {
        let plane = Plane {
            offset: 0,
            scales: 0,
            rows: 32,
            groups: 1,
            columns: 256,
            kind: Kind::Q6,
            bytes: 0,
            block_bytes: 0,
            group_shift: 2,
            tensor_scale: 1.0,
        };
        let mut peer_logits = [0; HEAD_PEERS];
        peer_logits[..3].copy_from_slice(&[0x10, 0x20, 0x30]);
        let half = HeadHalf {
            plane,
            start: 0,
            bytes: 128,
            logits: 0x40,
            peer_logits,
            peers: 3,
        };
        assert_eq!(half.peer_buffers(), [0x10, 0x20, 0x30]);
        assert_eq!(half.pair_peer(), None);
        assert!(half.connected(4) && !half.connected(3));
        let pair = HeadHalf { peers: 1, ..half };
        assert_eq!(pair.pair_peer(), Some(0x10));
        let unanswered = HeadHalf {
            peer_logits: [0; HEAD_PEERS],
            ..half
        };
        assert!(!unanswered.connected(4));
    }

    /// **A split plane's prefetch reads its own rows** (the review's High 3): a rank's share of a `Q8_0` mixer plane
    /// writes its rows at the whole plane's stride, a word the products read as their row count; the prefetch beside a
    /// flag wait takes the share's bytes, not the stride's.
    #[test]
    fn a_split_planes_prefetch_reads_its_own_rows() {
        let block_bytes = crate::kernels::resident::kernel_block_bytes(Kind::Q8);
        let whole = Plane {
            offset: 0,
            scales: 0,
            rows: 2_048,
            groups: 64,
            columns: 2_048,
            kind: Kind::Q8,
            bytes: 2_048 * (2_048 / 256) * block_bytes,
            block_bytes,
            group_shift: 5,
            tensor_scale: 1.0,
        };
        let share = rows_share(&whole, 1_024..1_280).expect("a share");
        let product = crate::kernels::product::matrix_product(crate::kernels::product::Product {
            plane: share,
            weights: 0x4000_0000,
            scales: 0,
            output: 0x8000_0000,
            activation: 0x9000_0000,
            tokens: 1,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        })
        .expect("a product");
        assert_eq!(product.program, Program::Q8GemmF16T1);
        let own = plane_bytes(&product);
        assert_eq!(own, share.bytes as u64);
        let strided = with_output_stride(product, 2_048);
        assert_eq!(plane_bytes(&strided), own);
        let prefetch = prefetch_beside_the_wait(&[strided]);
        assert_eq!(prefetch.len(), 1);
        assert_eq!(
            prefetch[0].arguments,
            vec![
                (0, 0x4000_0000),
                (8, own.div_ceil(PREFETCHED_SECTOR as u64))
            ]
        );
    }
}

#[cfg(test)]
mod bank_tests {
    use super::*;

    /// **A hybrid card's bank is cut and released over one count** (S24-E review M2): a pass's two
    /// exchanges a layer and the head's, then the split draft's signals — the last of which is the
    /// one a card waiting on a failed peer's draft is released from.
    ///
    /// **Mutation caught:** the release over the pass's signals alone (a peer waiting on a split
    /// draft's signal stays at its gate), or the head's signal dropped.
    #[test]
    fn a_hybrid_bank_holds_every_pass_head_and_draft_signal() {
        // four exchanges a layer: the mixer's, the feed-forward's and the two FP8 maxima gathers
        // (TF-P02-139)
        assert_eq!(EXCHANGES, 4);
        assert_eq!(bank_signals(64, false, false), 64 * 4 + 1 + DRAFT_SIGNALS);
        assert_eq!(bank_signals(0, false, false), 1 + DRAFT_SIGNALS);
        // a grid card's merges follow the split draft's, one a layer (ADR-0049 S24-8)
        assert_eq!(bank_signals(64, true, false), 64 * 5 + 1 + DRAFT_SIGNALS);
        assert_eq!(merge_exchange(64), 64 * 4 + 1 + DRAFT_SIGNALS);
        // past a pair the two-shot gathers follow those, one a pass exchange (S24-9)
        assert_eq!(gather_exchange(64, false), merge_exchange(64));
        assert_eq!(gather_exchange(64, true), merge_exchange(64) + 64);
        assert_eq!(bank_signals(64, false, true), 64 * 8 + 1 + DRAFT_SIGNALS);
        assert_eq!(bank_signals(64, true, true), 64 * 9 + 1 + DRAFT_SIGNALS);
        const { assert!(DRAFT_SIGNALS > 0) };
    }
}

#[cfg(test)]
mod residency_tests {
    use super::*;
    use crate::kernels::tiers::StageWindow;

    /// An interleaved MXFP4 plane of `rows` by `columns` at `offset`, 136 bytes a row's step.
    fn mxfp4(offset: u64, rows: usize, columns: usize) -> Plane {
        Plane {
            offset,
            scales: 0,
            rows,
            groups: rows / 32,
            columns,
            kind: Kind::Mxfp4,
            bytes: rows * (columns / 256) * 136,
            block_bytes: 136,
            group_shift: 5,
            tensor_scale: 1.0,
        }
    }

    /// **Qwen 3.8 27B's planes at full scale, laid out one after another** (MXFP4): 64 layers,
    /// every fourth full attention, each with its replicated planes between its split ones, then
    /// a tail of the head and the embedding; with its shape, recurrence and the layers' starts.
    fn qwen38() -> (Vec<Layer>, ModelShape, RecurrenceShape, Vec<u64>, u64) {
        let recurrence = RecurrenceShape {
            gdp: None,
            state: 128,
            key_heads: 16,
            value_heads: 48,
            conv_kernel: 4,
            full_attention_interval: 4,
        };
        let shape = ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 64,
            hidden: 5_120,
            feed_forward: 17_408,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            kv_elements: 1_024,
            rotary_dim: 64,
            rope_base: 10_000_000.0,
            epsilon: 1e-6,
            context: 262_144,
            vocabulary: 248_320,
            recurrence: Some(recurrence),
        };
        let at = std::cell::Cell::new(0_u64);
        let next = |rows: usize, columns: usize| {
            let plane = mxfp4(at.get(), rows, columns);
            at.set(at.get() + plane.bytes as u64);
            plane
        };
        let mut layers = Vec::new();
        let mut starts = Vec::new();
        for layer in 0..64 {
            let full = (layer + 1) % 4 == 0;
            let start = at.get();
            let (query, key, value, output) = if full {
                (
                    Some(next(12_288, 5_120)),
                    Some(next(1_024, 5_120)),
                    Some(next(1_024, 5_120)),
                    Some(next(5_120, 6_144)),
                )
            } else {
                (None, None, None, None)
            };
            let (qkv, gate, alpha, beta, ssm_out) = if full {
                (None, None, None, None, None)
            } else {
                (
                    Some(next(10_240, 5_120)),
                    Some(next(6_144, 5_120)),
                    Some(next(128, 5_120)),
                    Some(next(128, 5_120)),
                    Some(next(5_120, 6_144)),
                )
            };
            layers.push(Layer {
                query,
                key,
                value,
                output,
                qkv,
                gate,
                alpha,
                beta,
                ssm_out,
                ffn_gate: next(17_408, 5_120),
                ffn_up: next(17_408, 5_120),
                ffn_down: next(5_120, 17_408),
                attn_norm: 0,
                post_norm: 0,
                q_norm: 0,
                k_norm: 0,
                ssm_norm: 0,
                conv: 0,
                ssm_a: 0,
                dt_bias: 0,
                gemma: None,
                routed: None,
            });
            starts.push(start);
        }
        starts.push(at.get());
        let arena = at.get() + 2 * 248_320 * 5_120 * 2;
        (layers, shape, recurrence, starts, arena)
    }

    /// **The host's rule for a pair's halved cache block is the placement words' rule** (ADR-0049
    /// S24-6 review): `tenta_serving::stages::tensor_block_bytes` doubles the placement report's
    /// block back for a larger group exactly where `residency::attention_splits(facts, 2, ..)`
    /// says a pair halves it, and the placement words halve it where `pair_caches_half` (or its FP8
    /// form) says so; the two agree on Qwen 3.8's shape and on hybrid shapes that keep the attention
    /// whole (other head counts and widths). A shape with no recurrence is the one difference, and
    /// it sizes nothing (below).
    ///
    /// **Mutation caught:** either rule changed alone (a shape one halves and the other does not),
    /// which would size a larger group's pool by half a block.
    #[test]
    fn the_hosts_halved_block_is_the_placement_words() {
        let (_, qwen, recurrence, _, _) = qwen38();
        let shapes = [
            qwen,
            ModelShape {
                query_heads: 16,
                ..qwen
            },
            ModelShape {
                query_heads: 8,
                kv_heads: 2,
                kv_elements: 512,
                ..qwen
            },
            ModelShape {
                head_dim: 128,
                kv_elements: 512,
                ..qwen
            },
        ];
        for (index, shape) in shapes.iter().enumerate() {
            let host = tenta_tensor_parallel::residency::attention_splits(
                &shape_facts(shape, &recurrence),
                2,
                tenta_tensor_parallel::residency::AttentionInputs::default(),
            );
            assert_eq!(super::super::pair_caches_half(shape), host, "shape {index}");
            assert_eq!(
                super::super::pair_caches_half_fp8(shape),
                host,
                "shape {index}"
            );
            // (Qwen 3.8's shape, and Qwen3.5's small hybrids' four query heads a key head since their share programs)
            assert_eq!(host, index != 3, "every gated shape of heads of 256 splits");
        }
        // **The two no longer differ** (ADR-0049 S24-7): the placement words read the residency
        // rule itself, so the shape alone with no recurrence (a model the dense engine runs, which
        // never splits attention) is whole for both, where it used to satisfy the placement words'
        // own shape rule and not the host's.
        let flat = ModelShape {
            recurrence: None,
            ..qwen
        };
        assert!(!super::super::pair_caches_half(&flat));
        assert!(!tenta_tensor_parallel::residency::attention_splits(
            &shape_facts(&flat, &recurrence),
            2,
            tenta_tensor_parallel::residency::AttentionInputs::default(),
        ));
    }

    /// **A rank of a Qwen 3.8 pair holds its shards of the stage's window, packed** (ADR-0049
    /// slice S24-4), the window the cut narrows a rank's arena to: half of every split plane less,
    /// the tail whole (a range across the layers and the tail is held), every plane its passes
    /// read whole on the card, its contraction shards' runs one after another — the plane a
    /// product over its steps reads — and the rows it does not keep off it.
    ///
    /// **Mutation caught:** the stage's two meeting ranges refused as a narrowing (the load that
    /// stopped at its first weights write), a rank's runs not packed together, or a hole left
    /// readable.
    /// **A layer short of one of its attention projections is refused by name** (ADR-0049 amendment of 2026-12-06, a3):
    /// the hybrid engine's model never reads a layer that names `attn_q` and `attn_k` but no `attn_v` as a layer with no
    /// attention; a layer with none of the three still has none.
    ///
    /// **Mutation caught:** the partial arm folded into `None` (the layer read as attention-free, its projections left
    /// out of every rank's window).
    #[test]
    fn a_layer_short_of_an_attention_projection_is_refused_by_name() {
        let (layers, shape, recurrence, _, arena) = qwen38();
        let index = layers
            .iter()
            .position(|layer| layer.value.is_some())
            .expect("an attention layer");
        let mut short = layers.clone();
        short[index].value = None;
        let refusal = shard_model(&short, &shape, &recurrence, arena, None).expect_err("refused");
        assert!(
            refusal.to_string().contains(&format!("layer {index} "))
                && refusal.to_string().contains("attn_v"),
            "{refusal}"
        );
        let mut none = layers;
        none[index].query = None;
        none[index].key = None;
        none[index].value = None;
        none[index].output = None;
        let model = shard_model(&none, &shape, &recurrence, arena, None).expect("no attention");
        assert!(model.layers[index].attention.is_none());
    }

    #[test]
    fn the_cut_holds_the_state_heads_the_rule_and_the_prediction_name() {
        // **The cut's held state heads are the residency rule's and the walk's, for every group
        // size** (TF-P02-099): `cut_state_heads` off the engine's planes equals
        // `ShardModel::held_state_heads` (what the placement words' busiest rank is read from)
        // and the split `tensor_prepare` arms, and a recurrence one layer cannot cut keeps every
        // head on every rank. **Mutation caught:** a cut that holds its share while the rule or the
        // walk names another, or one that compacts a recurrence the walk keeps whole.
        let (layers, shape, recurrence, _, arena) = qwen38();
        let model = shard_model(&layers, &shape, &recurrence, arena, None).expect("the model");
        for ranks in 2..=8 {
            let mut busiest = 0;
            for rank in 0..ranks {
                let group = TensorRank::new(rank, ranks).unwrap();
                let held = model.held_state_heads(rank, ranks).unwrap();
                busiest = busiest.max(held.len());
                let cut = cut_state_heads(&layers, &shape, &recurrence, group).expect("the cut");
                match HeadSplit::of(rank, ranks, &recurrence) {
                    Some(split) if model.recurrence_share(rank, ranks).is_some() => {
                        assert_eq!(cut, Some((split.first, split.heads)), "{rank}/{ranks}");
                        assert_eq!(held, split.first..split.first + split.heads);
                    }
                    _ => {
                        assert_eq!(cut, None, "{rank}/{ranks}");
                        assert_eq!(held, 0..recurrence.value_heads);
                    }
                }
            }
            assert_eq!(model.busiest_state_heads(ranks), Some(busiest), "{ranks}");
        }
        let mut whole = layers.clone();
        if let Some(index) = whole.iter().position(|layer| layer.ssm_out.is_some()) {
            whole[index].ssm_out = None;
        }
        let group = TensorRank::new(1, 2).unwrap();
        assert_eq!(
            cut_state_heads(&whole, &shape, &recurrence, group).expect("the cut"),
            None
        );
    }

    #[test]
    fn a_pair_rank_holds_its_shards_packed() {
        let (layers, shape, recurrence, starts, arena) = qwen38();
        let stage = StageWindow::of(&starts, 0..64, arena).expect("every layer");
        let model = shard_model(&layers, &shape, &recurrence, arena, None).expect("the model");
        for rank in 0..2 {
            let group = TensorRank::new(rank, 2).unwrap();
            let window = shard_window(&stage, &layers, &shape, &recurrence, group, true, None)
                .expect("the rank's window");
            assert_eq!(
                window.bytes(),
                model.rank_weight_bytes(rank, 2, true).unwrap(),
                "rank {rank}"
            );
            assert_eq!(
                window.bytes(),
                arena - (9_091_153_920 + 2_406_481_920 + 623_902_720) / 2
            );
            let heads = HeadSplit::of(rank, 2, &recurrence).expect("the recurrence splits");
            for (index, layer) in layers.iter().enumerate() {
                let rows = rank * 8_704..(rank + 1) * 8_704;
                for plane in [&layer.ffn_gate, &layer.ffn_up] {
                    let share = rows_share(plane, rows.clone()).unwrap();
                    assert!(window.local(share.offset, share.bytes as u64).is_some());
                    assert!(
                        window.local(plane.offset, plane.bytes as u64).is_none(),
                        "a whole split plane is off the card"
                    );
                }
                let mut packed: Vec<(u64, u64)> = Vec::new();
                let down = shard_tensor(&layer.ffn_down)
                    .step_runs(&(rows.start / 256..rows.end / 256))
                    .unwrap();
                if let Some(out) = layer.ssm_out {
                    packed.extend(shard_tensor(&out).step_runs(&heads.steps(128)).unwrap());
                    assert!(window.local(layer.alpha.unwrap().offset, 1).is_some());
                }
                for runs in [down, packed] {
                    let Some(first) = runs.first() else {
                        continue;
                    };
                    let start = window.local(first.0, first.1 - first.0).unwrap();
                    let mut at = start;
                    for (from, to) in &runs {
                        assert_eq!(window.local(*from, to - from), Some(at), "layer {index}");
                        at += to - from;
                    }
                }
                if let Some(output) = layer.output {
                    assert!(window.local(output.offset, output.bytes as u64).is_some());
                }
            }
            assert!(
                window.local(starts[64], arena - starts[64]).is_some(),
                "the tail"
            );
        }
    }
}

#[cfg(test)]
impl TensorState {
    /// **This card's exchange partial and its buffer of whole logits rows**, through `fill` (the
    /// engine's scratch fill for the card tests, by the names `tensor_partial` and
    /// `tensor_head_rows`).
    pub(super) fn fill_for_a_test(
        &mut self,
        fill: &dyn Fn(&str, &mut MemoryBuffer) -> io::Result<()>,
    ) -> io::Result<()> {
        fill("tensor_partial", &mut self.partial)?;
        if let Some((_, Some(rows))) = self.head.as_mut() {
            fill("tensor_head_rows", rows)?;
        }
        Ok(())
    }
}
