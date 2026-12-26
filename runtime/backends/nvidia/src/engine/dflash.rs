// =============================================================================
// File: dflash.rs
// Description: The DFlash 2 block-diffusion drafter on the engine (TF-P02-105): its resident `Q8_0` image, each seat's
//              ring of half keys and values of the target's captured features, the append that follows every target
//              pass, and the draft pass that proposes a block of tokens in one forward.
// Example: engine.attach_dflash(&shape, &image)?; let drafts = engine.dflash_draft(&[(slot, anchor)], 7)?;
// =============================================================================

//! **What the drafter computes** is specified in `tenta_backend_amd::kernels::dflash` and ported by
//! `tenta_backend_apple_gpu::hybrid::dflash`; the steps here are the same, on this engine's kernels:
//!
//! 1. *Context.* For every position the target folds, the residual after each target layer the drafter names is
//!    captured inside the pass; the five are projected (each by its own columns of the context projection, summed),
//!    RMS-normalised and projected once more into each drafter layer's key and value; the key takes the layer's key
//!    norm and the rotary at the position. They are appended, as halves, to the seat's ring.
//! 2. *Draft.* A block of `block_size` rows at positions `P .. P + block_size`: the last committed token (not yet
//!    fed), then mask tokens, embedded by the target's own table. Each layer is a pre-norm transformer layer whose mixer
//!    and MLP are each wrapped in a two-tap convolution with per-token coefficients; its attention is non-causal over
//!    the ring within `radius`. The output norm and the **target's** head give one row of logits per proposal row; the
//!    candidate selector (top sixteen logits, rescored along the path) picks the proposals.
//!
//! **A seat's ring is a window.** Logical position `p` lives at physical `p - base`; when a write would pass the end the
//! newest `kept` positions before it move to the front and `base` moves. Every mask the attention applies is a
//! distance, which the shift preserves. A seat's rings are allocated when its first rows are appended.
//!
//! Nothing here is exact: the target's verify decides every token, so a wrong or stale draft can only cost speed.

use tenta_execution_artifact::{
    DFLASH_Q8_STEP_COLUMNS, DFlashLayout, DFlashMatrix, DFlashShape, DFlashTable, DFlashVector,
};
use tenta_pool_runtime::selector::{SELECTOR_TOP_K, walk_paths};

use super::{Arg, DeviceBuffer, Engine, EngineError, Function, GrowableBuffer, R, Stream, f, fail};
use crate::emitter::kernels::dflash as dk;
use crate::emitter::kernels::top_candidates;

/// The bytes of the item table of a follow's batched appends: 256 KiB, 8,192 entries of 32 bytes (the layers x 2 x the entries of a flush: up to 256 staged rows).
const APPEND_ITEMS_BYTES: usize = 256 << 10;

/// Positions one seat's ring holds.
pub const DFLASH_RING_POSITIONS: usize = 4096;
/// The free memory a ring is never allocated into: left for the target's own allocations after the attach.
const DFLASH_RING_RESERVE_BYTES: u64 = 256 << 20;
/// **The rings the drafter's pool holds**, a constant (ADR-0069 step 4b, the coordinator's ruling 7: the process-wide
/// `DFLASH_RINGS_REQUESTED` the host could set, and nothing did, is gone): the seats the drafter serves at once (the draft
/// gate, `DRAFT_SEAT_LIMIT`), on every architecture. A card whose measurement wants another count is a row of its own here.
const DFLASH_POOL_RINGS: usize = 8;

/// The most seats live at once whose context the tensor group's drafter follows: two (the group's threshold, owner decision
/// of 2026-11-02). The single-card path has no such cut: a seat is followed whenever a ring is free, and a seat without a
/// ring simply does not draft and never makes the others drop their context.
pub(crate) fn dflash_follow_seats() -> usize {
    2
}

/// **The rings a drafter's pool holds** for an engine of `seats` seats: [`DFLASH_POOL_RINGS`], at least one and at most
/// the seats.
#[must_use]
pub const fn dflash_pool_rings(seats: usize) -> usize {
    let rings = if seats < DFLASH_POOL_RINGS {
        seats
    } else {
        DFLASH_POOL_RINGS
    };
    if rings == 0 { 1 } else { rings }
}

/// **The bytes a ring's room asks of the pool's tail** ([`Engine::dflash_ring_room_wanted`]): nothing where no ring
/// needs bytes (`needed` zero), else the `needed` bytes of the rings beside the account's `held_ahead` and the `slack`
/// the take's room rule keeps beside them.
#[must_use]
pub(crate) const fn ring_room_asked(needed: u64, held_ahead: u64, slack: u64) -> u64 {
    if needed == 0 {
        0
    } else {
        needed.saturating_add(held_ahead).saturating_add(slack)
    }
}

/// **The device bytes one active draft costs**: a seat's ring of keys and values, half precision, in every layer.
#[must_use]
pub fn dflash_ring_bytes(shape: &DFlashShape) -> u64 {
    shape.layers as u64 * 2 * ring_plane_bytes(shape) as u64
}

/// The bytes of one layer's keys (or values) in a seat's ring: [`DFLASH_RING_POSITIONS`] half rows.
fn ring_plane_bytes(shape: &DFlashShape) -> usize {
    DFLASH_RING_POSITIONS * shape.kv_width() * 2
}

/// **The bytes one ring record takes from the card's one byte budget** (ABI 50, `POOL_ONE_BUDGET`; TF-P02-104,
/// 2026-11-16): under one budget a seat's ring is not allocated at attach but mapped from the card's `P` when the seat's
/// drafting takes it, as one reservation of every layer's keys then values ([`dflash_ring_bytes`]) in whole map granules
/// of `granule` bytes ([`super::Engine::growable_granule_bytes`]), and given back at the seat's release. A seat's promise
/// can count its ring beside its blocks by this figure.
#[must_use]
pub fn dflash_ring_record_bytes(shape: &DFlashShape, granule: u64) -> u64 {
    let granule = granule.max(1);
    dflash_ring_bytes(shape).div_ceil(granule) * granule
}

/// **Where each plane of a ring record lies** (offset, bytes): every layer's keys in layer order, then every layer's values,
/// [`ring_plane_bytes`] each and back to back, so the record is [`dflash_ring_bytes`] long.
fn ring_record_planes(shape: &DFlashShape) -> impl Iterator<Item = (usize, usize)> {
    let plane = ring_plane_bytes(shape);
    (0..2 * shape.layers).map(move |index| (index * plane, plane))
}

/// **The bytes a ring record may take of the budget now**: what the account may hold mapped (`reach`) less what it holds
/// (`own_mapped`), what it holds ahead for its seats' promised blocks (`held_ahead`) and, while some promised block is
/// still to be mapped, the pool's granule slack (`slack`: a granule over each arena those maps may open), so a ring never
/// takes the room a promise or a block's granule needs. A promise wholly mapped (nothing held ahead) needs no granule
/// more: the 27B beside a partner kept 256 MiB of slack (a granule over each of its 128 arenas, a third of `P`) and
/// its DFlash ring of 80 MiB found no room though 252-296 MB were free.
const fn ring_room(reach: u64, own_mapped: u64, held_ahead: u64, slack: u64) -> u64 {
    let slack = if held_ahead == 0 { 0 } else { slack };
    reach
        .saturating_sub(own_mapped)
        .saturating_sub(held_ahead)
        .saturating_sub(slack)
}

/// **A card's share of the drafter**: the whole drafter on a card alone, and on rank `rank` of an in-process tensor
/// group of `ranks` its query heads, the key heads they read, and its steps of the feed-forward.
///
/// The share is itself a drafter shape (`local`): the query, key, value and both context key/value projections keep
/// the rows of the share's heads, the output projection the columns of its query heads, gate and up the rows of its
/// feed-forward steps and down those columns; the context projection, the convolutions' coefficient projections, the
/// selector's projection and every vector are whole on every card. The output and down products of a share are
/// partial sums: the group adds them by its exchange (the rank tree, each partial in the group's exchange encoding),
/// so every card of the group holds the same residual and the same proposal rows. A card's ring holds its own key
/// heads.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DrafterShare {
    ranks: usize,
    local: DFlashShape,
    heads: std::ops::Range<usize>,
    kv_heads: std::ops::Range<usize>,
    /// The feed-forward's columns in steps of [`DFLASH_Q8_STEP_COLUMNS`].
    steps: std::ops::Range<usize>,
}

/// Where a matrix of a share comes from in the whole drafter's.
enum ShareCut {
    Whole,
    Rows(usize, usize),
    Columns(usize, usize),
}

impl DrafterShare {
    /// The whole drafter, on one card.
    pub(crate) fn whole(shape: &DFlashShape) -> Self {
        Self {
            ranks: 1,
            local: shape.clone(),
            heads: 0..shape.heads,
            kv_heads: 0..shape.kv_heads,
            steps: 0..shape.hidden_dim / DFLASH_Q8_STEP_COLUMNS,
        }
    }

    /// **Rank `rank`'s share of a group of `ranks`**, `None` where the drafter does not divide: the query heads must
    /// divide evenly and a rank's query columns be whole steps; a rank's query heads read the key heads `kv_heads /
    /// ranks` of their own (a group no larger than the key heads), or one key head several ranks hold (a group a
    /// multiple of the key heads); the feed-forward's steps are cut as evenly as they go, the lower ranks one more.
    pub(crate) fn of(shape: &DFlashShape, rank: usize, ranks: usize) -> Option<Self> {
        let step = DFLASH_Q8_STEP_COLUMNS;
        if ranks == 0
            || rank >= ranks
            || shape.kv_heads == 0
            || !shape.heads.is_multiple_of(ranks)
            || !shape.heads.is_multiple_of(shape.kv_heads)
            || !shape.hidden_dim.is_multiple_of(step)
        {
            return None;
        }
        let local_heads = shape.heads / ranks;
        let group = shape.heads / shape.kv_heads;
        let heads = rank * local_heads..(rank + 1) * local_heads;
        let kv_heads = if shape.kv_heads.is_multiple_of(ranks) {
            let each = shape.kv_heads / ranks;
            rank * each..(rank + 1) * each
        } else if ranks.is_multiple_of(shape.kv_heads) && group.is_multiple_of(local_heads) {
            let kv = heads.start / group;
            kv..kv + 1
        } else {
            return None;
        };
        let units = shape.hidden_dim / step;
        let (each, extra) = (units / ranks, units % ranks);
        if each == 0 {
            return None;
        }
        let first = rank * each + rank.min(extra);
        let steps = first..first + each + usize::from(rank < extra);
        let mut local = shape.clone();
        local.heads = local_heads;
        local.kv_heads = kv_heads.len();
        local.hidden_dim = steps.len() * step;
        // the share must itself be a layout the products read (whole steps, whole row groups)
        DFlashLayout::of(&local).ok()?;
        Some(Self {
            ranks,
            local,
            heads,
            kv_heads,
            steps,
        })
    }

    /// The share's own shape.
    pub(crate) fn shape(&self) -> &DFlashShape {
        &self.local
    }

    /// Whether the share is part of a group's drafter (its output and down products are partial sums).
    pub(crate) fn is_split(&self) -> bool {
        self.ranks > 1
    }

    fn cut(&self, kind: DFlashMatrix) -> ShareCut {
        let width = self.local.head_dim;
        let step = DFLASH_Q8_STEP_COLUMNS;
        match kind {
            DFlashMatrix::Query => ShareCut::Rows(self.heads.start * width, self.heads.end * width),
            DFlashMatrix::Key
            | DFlashMatrix::Value
            | DFlashMatrix::ContextKey
            | DFlashMatrix::ContextValue => {
                ShareCut::Rows(self.kv_heads.start * width, self.kv_heads.end * width)
            }
            DFlashMatrix::Gate | DFlashMatrix::Up => {
                ShareCut::Rows(self.steps.start * step, self.steps.end * step)
            }
            DFlashMatrix::Output => {
                ShareCut::Columns(self.heads.start * width, self.heads.end * width)
            }
            DFlashMatrix::Down => ShareCut::Columns(self.steps.start * step, self.steps.end * step),
            DFlashMatrix::Context
            | DFlashMatrix::MixerConv
            | DFlashMatrix::MlpConv
            | DFlashMatrix::SelectorProjection => ShareCut::Whole,
        }
    }

    /// **The copies that lay the share's image out of the whole drafter's** (`(to, from, bytes)` within the card's
    /// part of each image): a matrix's rows are whole row groups, contiguous; its columns are whole steps, a run of
    /// steps in every row group. Every vector is copied whole.
    ///
    /// # Errors
    /// A share whose matrices or vectors are not the whole drafter's cut (a share of another shape).
    pub(crate) fn copies(
        &self,
        whole: &DFlashLayout,
        local: &DFlashLayout,
    ) -> R<Vec<(usize, usize, usize)>> {
        if self.ranks == 1 {
            return Ok(vec![(0, 0, whole.device_bytes())]);
        }
        let mut copies = Vec::new();
        let bad = || EngineError("a drafter share that is not the drafter's cut".into());
        for (kind, index, to) in local.matrices() {
            let from = whole.placed_matrix(*kind, *index).map_err(fail)?;
            if to.encoding != from.encoding {
                return Err(bad());
            }
            let group_rows = from.encoding.group_rows();
            let row_bytes = (from.columns / DFLASH_Q8_STEP_COLUMNS) * from.encoding.step_bytes();
            match self.cut(*kind) {
                ShareCut::Whole => {
                    if (to.rows, to.columns) != (from.rows, from.columns) {
                        return Err(bad());
                    }
                    copies.push((to.offset, from.offset, from.bytes()));
                }
                ShareCut::Rows(first, end) => {
                    if (to.rows, to.columns) != (end - first, from.columns)
                        || !first.is_multiple_of(group_rows)
                        || end > from.rows
                    {
                        return Err(bad());
                    }
                    copies.push((to.offset, from.offset + first * row_bytes, to.bytes()));
                }
                ShareCut::Columns(first, end) => {
                    if (to.rows, to.columns) != (from.rows, end - first)
                        || !first.is_multiple_of(DFLASH_Q8_STEP_COLUMNS)
                        || end > from.columns
                    {
                        return Err(bad());
                    }
                    // a row group holds its rows' steps in step order, `group_rows` rows a step
                    let (steps, own) = (
                        from.columns / DFLASH_Q8_STEP_COLUMNS,
                        to.columns / DFLASH_Q8_STEP_COLUMNS,
                    );
                    let step_bytes = group_rows * from.encoding.step_bytes();
                    let skip = first / DFLASH_Q8_STEP_COLUMNS;
                    for group in 0..from.rows / group_rows {
                        copies.push((
                            to.offset + group * own * step_bytes,
                            from.offset + (group * steps + skip) * step_bytes,
                            own * step_bytes,
                        ));
                    }
                }
            }
        }
        for (kind, index, to) in local.vectors() {
            let from = whole.placed_vector(*kind, *index).map_err(fail)?;
            if from.elements != to.elements {
                return Err(bad());
            }
            copies.push((to.offset, from.offset, from.elements * 4));
        }
        Ok(copies)
    }
}

/// Positions a slide keeps: past the attention's reach and a block of slack.
pub const DFLASH_KEPT_POSITIONS: usize = 2560;
/// Drafter positions a snapshot carries: the newest ones, past the attention's reach (radius 2,047).
pub const DFLASH_CONTEXT_POSITIONS: usize = 2048;
/// The most requests one draft pass carries.
pub const DFLASH_MAX_REQUESTS: usize = 8;
/// **The half rows the drafter's products are rounded into** (`crate::half_products`, one road at every row count): the
/// widest product of a follow (the target's pass rows, or the staged steps', over the model's width) and of a draft (its
/// rows over the widest input, the feed-forward's).
fn half_elements(shape: &DFlashShape, rows: usize) -> usize {
    let draft = DFLASH_MAX_REQUESTS * shape.block_size;
    let widest = shape
        .model_dim
        .max(shape.query_width())
        .max(shape.hidden_dim);
    (rows.max(DFLASH_STAGE_ROWS).max(draft) * shape.model_dim).max(draft * widest)
}

/// One seat asked to draft: the seat and the committed token not yet fed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftSeat {
    pub slot: u32,
    pub anchor: u32,
}

/// One run the context follows: the seat, the position its rows start at, how many rows, and the first row of the pass.
#[derive(Clone, Copy, Debug)]
pub(super) struct ContextRun {
    pub slot: usize,
    pub first: usize,
    pub count: usize,
    pub row: usize,
}

/// One ring's views: every layer's keys and values. Beside a pool of seats they are allocations made at attach; under the
/// one byte budget they alias one ring record ([`RingRecordMemory::records`]) that is mapped from the card's `P` while a
/// seat holds the ring and, ruling 2's hysteresis being on (`ring_pool::RELEASED_RINGS_STAY_SPARE`), as a spare after its
/// release until room is asked of the records.
struct SeatRing {
    keys: Vec<DeviceBuffer>,
    values: Vec<DeviceBuffer>,
}

/// The rings made at attach: their views and, under the one byte budget, their records.
type RingSet = (Vec<SeatRing>, Vec<Option<GrowableBuffer>>);

/// **The memory of the drafter's rings** ([`super::ring_pool::RingMemory`]): under the one byte budget each ring's record
/// (reserved at attach with nothing mapped) and the road their maps take; beside a pool of seats no record and no road,
/// the rings being the drafter's fixed allocations.
pub(super) struct RingRecordMemory {
    /// Each ring's record, by the slot the shared table names it by; `None` for a ring allocated at attach.
    records: Vec<Option<GrowableBuffer>>,
    road: Option<RingRecords>,
}

impl super::ring_pool::RingMemory for RingRecordMemory {
    fn map(&mut self, ring: usize, counted: bool) -> bool {
        match (
            self.road.as_mut(),
            self.records.get_mut(ring).and_then(Option::as_mut),
        ) {
            (Some(road), Some(record)) => road.back(record, counted),
            _ => true,
        }
    }

    fn unmap(&mut self, ring: usize) -> Result<u64, ()> {
        let Some(record) = self.records.get_mut(ring).and_then(Option::as_mut) else {
            return Ok(0);
        };
        let bytes = record.reserved();
        // an unmap the driver refuses (its wait refused inside a capture) leaves the granules mapped and charged: the ring
        // stays a spare, room held until a later give-back takes it; said
        record.unmap(0, bytes).map(|freed| freed as u64).map_err(|refused| {
            eprintln!(
                "tenta-backend-nvidia rollback_unmap=refused kept=mapped-and-charged refusal={refused:?}"
            );
        })
    }

    fn keep(&mut self, rings: usize) {
        self.records.truncate(rings);
    }
}

/// **The ring records' road under the one byte budget**: the card's account every record's map is a grant of (none
/// before the engine joins its ledger), the pool's granule slack a ring leaves, and the takes the budget could not back.
struct RingRecords {
    account: Option<std::sync::Arc<tenta_cache::device_ledger::Account>>,
    slack: u64,
    no_room: u64,
}

impl RingRecords {
    /// **Maps `ring`'s record when it has none behind it**, all or nothing; `false` (nothing taken) where the budget
    /// beside the account's promises and slack, or the card, cannot back it now. A ring of the pool of seats is always
    /// backed. The ledger's side is [`take_ring_room`]. The room rule leaves the account's whole hold ahead to the promised
    /// blocks: a ring taken at a promise's grant (`reserve_seat`) takes only the room that promise leaves. A refused take
    /// at a sequence's first pass (`counted`) is a seat that drafts nothing and is counted in `draft_skipped=no-room`; a
    /// refused take ahead, at a reserve, is not, since the first pass asks again.
    fn back(&mut self, record: &mut GrowableBuffer, counted: bool) -> bool {
        let bytes = record.reserved();
        if record.is_mapped(0, bytes) {
            return true;
        }
        let mapped = take_ring_room(self.account.as_deref(), bytes as u64, self.slack, || {
            let mapped = record.map(0, bytes).is_ok();
            // a map refused after part of it was made gives that back too
            if !mapped && record.mapped_bytes() > 0 {
                // a rollback's unmap the driver refuses (its wait refused inside a capture) leaves the granules
                // mapped and charged: room held until a later map takes them or a trim gives them back; said
                if let Err(refused) = record.unmap(0, bytes) {
                    eprintln!(
                        "tenta-backend-nvidia rollback_unmap=refused kept=mapped-and-charged refusal={refused:?}"
                    );
                }
            }
            mapped
        });
        if !mapped && counted {
            self.no_room += 1;
            if self.no_room.is_power_of_two() {
                eprintln!(
                    "tenta-backend-nvidia draft_skipped=no-room rings={}",
                    self.no_room
                );
            }
        }
        mapped
    }
}

/// **The ledger's side of a ring's take** (`bytes` of a record): without an account `map` alone decides; with one, the
/// take is refused before `map` runs where the bytes pass [`ring_room`] (beside the account's hold for its promised
/// blocks and the pool's `slack`), and after `map` (whose grant draws first on the account's own hold) the hold is
/// stated again as it was. `map` makes and answers the grant: mapped, or refused with nothing left mapped (a refused
/// grant gives back what it drew from the hold). Answers whether the record is mapped. The rule of every record of `P`
/// taken beside the promises: a ring's, and the pass scratch's (`plugin::serving::pass_scratch`).
pub(crate) fn take_ring_room(
    account: Option<&tenta_cache::device_ledger::Account>,
    bytes: u64,
    slack: u64,
    map: impl FnOnce() -> bool,
) -> bool {
    let Some(account) = account else {
        return map();
    };
    let hold = account.held_ahead();
    if bytes > ring_room(account.reach(), account.own_mapped(), hold, slack) {
        return false;
    }
    let mapped = map();
    // the grant drew up to its bytes from the hold; the room rule left the budget the hold, its slack and the ring
    // beside every other account's hold, so after the grant the budget still has room for the hold again
    let restored = account.hold_ahead(hold);
    debug_assert!(
        restored.is_ok(),
        "a ring took only the room beside the promises, so their hold fits again"
    );
    mapped
}

struct DflashKernels {
    _modules: Vec<std::sync::Arc<crate::driver::LoadedModule>>,
    /// Every `Q8_0` product, one road at every row count (`crate::half_products`).
    products: crate::half_products::HalfProducts,
    conv: Function,
    append: Function,
    append_many: Function,
    attention: Function,
    copy: Function,
    /// The selector's candidates of each proposal row, picked from the logits on the card.
    top: Function,
}

/// The work buffers of the follow and draft passes.
struct Work {
    // follow: rows of a target pass
    acc: DeviceBuffer,
    part: DeviceBuffer,
    normed: DeviceBuffer,
    key: DeviceBuffer,
    value: DeviceBuffer,
    key_normed: DeviceBuffer,
    // draft: rows of the blocks of the requests
    ids: DeviceBuffer,
    positions: DeviceBuffer,
    hidden: DeviceBuffer,
    coef: DeviceBuffer,
    conv_out: DeviceBuffer,
    query: DeviceBuffer,
    query_normed: DeviceBuffer,
    attended: DeviceBuffer,
    projected: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    activated: DeviceBuffer,
    compact: DeviceBuffer,
    logits: DeviceBuffer,
    selected: DeviceBuffer,
    top_indices: DeviceBuffer,
    top_values: DeviceBuffer,
    /// Every product's rows rounded to half ([`half_elements`]).
    half: DeviceBuffer,
}

/// The drafter and its seats, attached to an engine.
pub(super) struct DraftState {
    /// The shape of this card's share ([`DrafterShare`]): the whole drafter on a card alone.
    shape: DFlashShape,
    /// Whether this card holds a share of a group's drafter: its output and down products are summed by the group's
    /// exchange.
    split: bool,
    layout: DFlashLayout,
    image: DeviceBuffer,
    codebooks: Option<(Vec<u8>, Vec<u8>)>,
    kernels: DflashKernels,
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    /// The reservation the attach's buffers smaller than a granule lie in ([`super::held`]).
    _small: Option<crate::driver::GrowableBuffer>,
    /// The item table of a follow's batched appends (see `dflash_append_many_f16`), 64 KiB: five layers, keys and values, tens of seats.
    append_items: DeviceBuffer,
    /// The staged follows: the captured rows of the waiting decode steps (per target layer, [`DFLASH_STAGE_ROWS`] rows), their positions, and the queue that appends them.
    staged: DeviceBuffer,
    staged_pos: DeviceBuffer,
    queue: std::cell::RefCell<FollowQueue>,
    /// Whether decode passes stage their follow.
    defer: std::cell::Cell<bool>,
    table_positions: usize,
    capture: DeviceBuffer,
    capture_rows: usize,
    /// The row of the capture that the pass in flight writes and its follow reads from: zero, or [`CUT_CAPTURE_FROM`] for a
    /// prompt call cut at its layers' ends, so the decode passes between its segments capture beside it.
    pub(super) capture_from: usize,
    /// Where the target's choices after a pass are made: not the pick records of the step, which are read after it.
    chosen: DeviceBuffer,
    work: Work,
    /// **Which seat holds which ring** (ADR-0069 step 4b: the shared record table's `Ring` kind, its reclaim and its
    /// spares) **and the rings' records**: a seat takes a ring with its sequence and gives it back with it. In a cell, so
    /// the engine's trim (`&self`, the host's give-back road) can give the spare rings' records back.
    rings: std::cell::RefCell<super::ring_pool::DrafterRings<RingRecordMemory>>,
    /// The rings' views, by the slot the table names a ring by: a fixed set made at attach, so nothing allocates while a
    /// seat follows or drafts beside a pool of seats; under the one byte budget their records are reserved at attach and
    /// none is mapped.
    ring_views: Vec<SeatRing>,
    /// How many positions of each seat hold drafter keys, or `None` when the seat's context is unknown.
    held: Vec<Option<usize>>,
    /// The logical position each seat's physical zero holds.
    base: Vec<usize>,
    /// **What the target's last pass chose after each row of each seat**, `(position, token)`: a greedy request's next
    /// anchor is the token its last committed row chose, which is how one draft pass serves the seats of a round before
    /// they ask.
    selected: Vec<Vec<(usize, u32)>>,
    /// A draft made ahead for a seat: the position it stands at, its anchor and the proposals.
    prefetched: Vec<Option<(usize, u32, Vec<u32>)>>,
    /// Whether a seat has asked for a draft lately, and the drafts made since it last asked.
    drafting: Vec<bool>,
    quiet: Vec<usize>,
    /// **Seats the host's gate let go** (ABI 86's `let_go_drafting`, the review of 736e5e318): none is drafted on its own
    /// ask, taken into another seat's pass or drafted ahead, and none takes a ring by an ask, until its next request's
    /// first promise takes it in ([`Engine::dflash_take_in`]).
    let_go: Vec<bool>,
    /// The drafter's weights (its image) and its fixed buffers as accounts of the card's ledger (ADR-0069 step 2a):
    /// the rings are not among them. Given back with the drafter.
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
}

/// Draft passes a seat may go without asking before it is no longer fed ahead.
const DRAFTING_QUIET_ROUNDS: usize = 16;

/// Where a write lands in a seat's ring.
struct Placement {
    physical: usize,
    base: usize,
    /// `(rows to shift by, rows kept)`.
    slide: Option<(usize, usize)>,
}

impl DraftState {
    /// The index of target layer `layer` among the layers the drafter captures.
    pub(super) fn capture_index(&self, layer: usize) -> Option<usize> {
        self.shape
            .target_layers
            .iter()
            .position(|target| *target as usize == layer)
    }

    /// Copies the first `rows` rows of `x` into the capture of target layer number `index`.
    pub(super) fn capture(
        &self,
        index: usize,
        x: &DeviceBuffer,
        rows: u32,
        stream: &Stream,
    ) -> R<()> {
        let d = self.shape.model_dim;
        let words = rows * d as u32;
        let target = self
            .capture
            .view(
                (index * self.capture_rows + self.capture_from) * d * 4,
                words as usize * 4,
            )
            .map_err(fail)?;
        self.kernels.copy.launch(
            [words.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &[Arg::Ptr(x), Arg::View(&target), Arg::U32(words)],
            Some(stream),
        )?;
        Ok(())
    }

    /// Where seat `slot`'s context stands: the position it holds rows up to (`None`: unknown) and its ring's first.
    pub(super) fn context_mark(&self, slot: usize) -> (Option<usize>, usize) {
        (
            self.held.get(slot).copied().flatten(),
            self.base.get(slot).copied().unwrap_or(0),
        )
    }

    /// The ring seat `slot` holds, if any.
    fn ring_of(&self, slot: usize) -> Option<&SeatRing> {
        let ring = self.rings.borrow().holds(slot)?;
        self.ring_views.get(ring)
    }

    /// Gives seat `slot` a ring from the pool when it holds none (a spare first, ADR-0069 step 4b); `false` when the pool
    /// is dry or, under the one byte budget, when the ring's record cannot be mapped now (nothing taken).
    fn acquire_ring(&mut self, slot: usize, counted: bool) -> bool {
        self.rings.get_mut().take(slot, counted)
    }

    /// **Gives a sequence that begins at position zero on `slot` the ring of another seat where no free ring can be
    /// taken** (the pool is dry, or under the one byte budget no free ring's record can be mapped: AMD's
    /// `RingPool::reclaim` and `reclaim_unbacked`): the warm idle seats the host keeps hold the rings, or the room of `P`
    /// a ring's record needs, after more than the pool's seats came and went, and a new sequence drafted nothing (the
    /// 27B after twelve clients: one client 44-52 tok/s against 90, five free rings none of whose records `P` could
    /// back). **The shared reclaim policy** (`tenta_pool_runtime::PoolRecords::ring_victim`, ADR-0069 step 4b) picks the
    /// seat outside this pass (`busy`): a seat between requests first, the least recently followed first, then (new to
    /// NVIDIA, ruling 1) a seat with a promise that followed none of the last 64 passes. Its very ring goes to `slot`,
    /// still mapped, and its drafting sequence ends ([`Self::forget_drafting`], its context unknown, so it drafts nothing
    /// of the context it holds). The caller asks only after a take failed.
    fn take_idle_ring(&mut self, slot: usize, busy: &[usize]) {
        if let Some(victim) = self.rings.get_mut().reclaim(slot, busy) {
            self.forget_drafting(victim);
            if let Some(held) = self.held.get_mut(victim) {
                *held = None;
            }
        }
    }

    /// **Takes seat `slot`'s ring back into the pool and forgets everything the drafter knows of the seat.** Under the
    /// one byte budget the ring's record stays mapped as a spare (`ring_pool::RELEASED_RINGS_STAY_SPARE`, on since the
    /// serving part of ADR-0069 step 4b) until room is asked of the records ([`Engine::dflash_give_back_spare_rings`]).
    fn release_ring(&mut self, slot: usize) {
        let _ = self.rings.get_mut().give(slot);
        self.forget_drafting(slot);
    }

    /// Forgets everything the drafter knows of seat `slot` but its ring: its waiting appends, its context (none held
    /// again), its choices, its prefetched draft and its drafting marks.
    fn forget_drafting(&mut self, slot: usize) {
        // appends still waiting for this seat belong to a sequence that is over: its ring goes to another seat
        self.queue
            .borrow_mut()
            .items
            .retain(|item| item.slot != slot);
        if let Some(held) = self.held.get_mut(slot) {
            *held = Some(0);
        }
        if let Some(base) = self.base.get_mut(slot) {
            *base = 0;
        }
        if let Some(record) = self.selected.get_mut(slot) {
            record.clear();
        }
        if let Some(entry) = self.prefetched.get_mut(slot) {
            *entry = None;
        }
        if let Some(drafting) = self.drafting.get_mut(slot) {
            *drafting = false;
        }
    }

    fn place(&mut self, slot: usize, first: usize, end: usize) -> Option<Placement> {
        let base = *self.base.get(slot)?;
        if first < base {
            return None;
        }
        if end - base <= DFLASH_RING_POSITIONS {
            return Some(Placement {
                physical: first - base,
                base,
                slide: None,
            });
        }
        let moved = first.saturating_sub(DFLASH_KEPT_POSITIONS).max(base);
        if end - moved > DFLASH_RING_POSITIONS {
            return None;
        }
        self.base[slot] = moved;
        Some(Placement {
            physical: first - moved,
            base: moved,
            slide: Some((moved - base, first - moved)),
        })
    }

    fn matrix(
        &self,
        kind: DFlashMatrix,
        index: usize,
    ) -> R<(crate::driver::DeviceView<'_>, u32, u32)> {
        let placed = self.layout.placed_matrix(kind, index).map_err(fail)?;
        let view = self
            .image
            .view(placed.offset, placed.bytes())
            .map_err(fail)?;
        Ok((view, placed.rows as u32, placed.columns as u32))
    }

    fn vector(&self, kind: DFlashVector, index: usize) -> R<crate::driver::DeviceView<'_>> {
        let placed = self.layout.placed_vector(kind, index).map_err(fail)?;
        self.image
            .view(placed.offset, placed.elements * 4)
            .map_err(fail)
    }

    /// **The resident product of matrix `kind`/`index` over `rows` rows of `input`**, into `out`: the rows rounded to half and
    /// multiplied on the matrix unit at every row count (`crate::half_products`; the coordinator's ruling of 2026-12-19:
    /// up to 64 rows ran a small `f32` kernel and past them `q8_step_gemm`, so a row's bits followed the pass's rows).
    fn product(
        &self,
        stream: &Stream,
        kind: DFlashMatrix,
        index: usize,
        input: Arg<'_>,
        out: Arg<'_>,
        rows: u32,
    ) -> R<()> {
        let (view, n, k) = self.matrix(kind, index)?;
        self.kernels.products.product(
            stream,
            (&view, n, k),
            input,
            Arg::Ptr(&self.work.half),
            out,
            rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        stream: &Stream,
        input: &DeviceBuffer,
        taps: &crate::driver::DeviceView<'_>,
        coef: &DeviceBuffer,
        out: &DeviceBuffer,
        rows: u32,
        side: u32,
    ) -> R<()> {
        let shape = &self.shape;
        let channels = shape.model_dim as u32;
        let groups = channels / shape.conv_group as u32;
        let c = dk::dflash_conv_launch_config(rows, channels).ok_or("conv launch")?;
        self.kernels.conv.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(input),
                Arg::View(taps),
                Arg::Ptr(coef),
                Arg::Ptr(out),
                Arg::U32(rows),
                Arg::U32(channels),
                Arg::U32(shape.conv_rows() as u32),
                Arg::U32(groups),
                Arg::U32(side * groups),
                Arg::U32(shape.block_size as u32 - 1),
                Arg::U32(shape.conv_group.trailing_zeros()),
            ],
            Some(stream),
        )?;
        Ok(())
    }
}

/// **The target head over the drafter's proposal rows**: `compact` (`compact_rows x d` `f32`) against the head's
/// `head_rows` rows into `logits`, as the target's own head product does it (a grouped product over rounded inputs from
/// [`super::HEAD_GROUPED_ROWS`] rows). Every column of the answer is a function of its head row and the input row
/// alone, so a head cut in row blocks answers, block by block, the columns of the whole.
fn launch_head_product(
    kernels: &super::Kernels,
    stream: &Stream,
    head: Arg<'_>,
    (compact, head_x, logits): (&DeviceBuffer, &DeviceBuffer, &DeviceBuffer),
    (d, head_rows, compact_rows): (usize, u32, usize),
) -> R<()> {
    if compact_rows as u32 >= super::HEAD_GROUPED_ROWS && head_x.len() >= compact_rows * d * 2 {
        let pairs = (compact_rows * d / 2) as u32;
        let r = crate::emitter::kernels::bf16_gemm::round_rows_launch_config(pairs)
            .ok_or("round launch")?;
        kernels.round_bf16.launch(
            r.grid,
            r.block,
            0,
            &[Arg::Ptr(compact), Arg::Ptr(head_x), Arg::U32(pairs)],
            Some(stream),
        )?;
        let g = crate::emitter::kernels::bf16_gemm::launch_config_grouped(
            d as u32,
            head_rows,
            compact_rows as u32,
        )
        .map_err(|e| format!("{e:?}"))?;
        kernels.bf16_grouped.launch(
            g.grid,
            g.block,
            0,
            &[
                head,
                Arg::Ptr(head_x),
                Arg::Ptr(logits),
                Arg::U32(d as u32),
                Arg::U32(head_rows),
                Arg::U32(compact_rows as u32),
            ],
            Some(stream),
        )?;
    } else {
        let g = crate::emitter::kernels::bf16_gemm::launch_config(
            d as u32,
            head_rows,
            compact_rows as u32,
        )
        .map_err(|e| format!("{e:?}"))?;
        kernels.bf16.launch(
            g.grid,
            g.block,
            0,
            &[
                head,
                Arg::Ptr(compact),
                Arg::Ptr(logits),
                Arg::U32(d as u32),
                Arg::U32(head_rows),
                Arg::U32(compact_rows as u32),
            ],
            Some(stream),
        )?;
    }
    Ok(())
}

/// **The target's FP8 head over the drafter's proposal rows**: `compact` quantised per row to E4M3 codes under a row
/// scale (`fp8_quantize_f32`), then the tiled E4M3 product over the head's code rows, so a row's logits are what the
/// engine's own FP8 head gives that row, whatever the other rows are.
fn launch_fp8_head_product(
    (quant, gemm): (&Function, &Function),
    stream: &Stream,
    (codes, scales): (&DeviceBuffer, &DeviceBuffer),
    (compact, f8c, f8s, logits): (&DeviceBuffer, &DeviceBuffer, &DeviceBuffer, &DeviceBuffer),
    (d, head_rows, compact_rows): (usize, u32, usize),
) -> R<()> {
    use crate::emitter::kernels::q8_gemm;
    let (hidden, m) = (d as u32, compact_rows as u32);
    let q = q8_gemm::fp8_quantize_launch_config(hidden, m).ok_or("fp8 head quantise")?;
    quant.launch(
        q.grid,
        q.block,
        0,
        &[
            Arg::Ptr(compact),
            Arg::Ptr(f8c),
            Arg::Ptr(f8s),
            Arg::U32(hidden),
            Arg::U32(m),
        ],
        Some(stream),
    )?;
    let g =
        q8_gemm::fp8_tiled_stages_launch_config(hidden, head_rows, m, q8_gemm::FP8_TILED_STAGES)
            .ok_or("fp8 head launch")?;
    gemm.launch(
        g.grid,
        g.block,
        g.dynamic_shared_bytes,
        &[
            Arg::Ptr(codes),
            Arg::Ptr(scales),
            Arg::Ptr(f8c),
            Arg::Ptr(f8s),
            Arg::Ptr(logits),
            Arg::U32(hidden),
            Arg::U32(head_rows),
            Arg::U32(m),
        ],
        Some(stream),
    )?;
    Ok(())
}

/// **The Q6_K target head over the drafter's proposal rows** (a target whose head is stored Q6_K, as the stock Q4_K_M files are): the rows quantised as the
/// target's own K-quant products read them, then its `kquant_q6k_gemm` over the head's tile-major tiles. The drafter only proposes: the target verifies every
/// token it commits, so this product's numerics decide how many proposals are accepted and never an answer.
fn launch_q6k_head_product(
    kernels: &super::Kernels,
    stream: &Stream,
    tiles: &DeviceBuffer,
    (compact, kqx, kqd, kqa, logits): (
        &DeviceBuffer,
        &DeviceBuffer,
        &DeviceBuffer,
        &DeviceBuffer,
        &DeviceBuffer,
    ),
    (d, head_rows, compact_rows): (usize, u32, usize),
    target: crate::kernel::Target,
) -> R<()> {
    use crate::emitter::kernels::kquant_gemm as kq;
    let (hidden, m) = (d as u32, compact_rows as u32);
    let q = kq::quantize_launch_config(hidden, m).map_err(|e| format!("{e:?}"))?;
    kernels.kq_quant.launch(
        q.grid,
        q.block,
        0,
        &[
            Arg::Ptr(compact),
            Arg::Ptr(kqx),
            Arg::Ptr(kqd),
            Arg::Ptr(kqa),
            Arg::U32(hidden),
            Arg::U32(m),
        ],
        Some(stream),
    )?;
    let (row_tiles, groups) = kq::product_tiling(target, m);
    let kernel = &kernels
        .kq_q6k
        .iter()
        .find(|(tiling, _)| *tiling == (row_tiles, groups))
        .ok_or("a K-quant tiling that was not loaded")?
        .1;
    let g = kq::product_launch_config(hidden, head_rows, m, row_tiles, groups)
        .map_err(|e| format!("{e:?}"))?;
    kernel.launch(
        g.grid,
        g.block,
        0,
        &[
            Arg::Ptr(tiles),
            Arg::Ptr(kqx),
            Arg::Ptr(kqd),
            Arg::Ptr(kqa),
            Arg::Ptr(logits),
            Arg::U32(hidden),
            Arg::U32(head_rows),
            Arg::U32(m),
        ],
        Some(stream),
    )?;
    Ok(())
}

/// `count` words of a ring buffer's bytes, read to the host and written back moved (the slide).
fn slide_ring(buffer: &DeviceBuffer, row_bytes: usize, shift: usize, kept: usize) -> R<()> {
    let mut bytes = vec![0u8; kept * row_bytes];
    buffer
        .view(shift * row_bytes, kept * row_bytes)
        .map_err(fail)?
        .read(&mut bytes)
        .map_err(fail)?;
    buffer
        .view(0, kept * row_bytes)
        .map_err(fail)?
        .write(&bytes)
        .map_err(fail)?;
    Ok(())
}

impl Engine {
    /// **Every check an attach makes before it allocates anything** (no effect): the drafter is cut for this target, its
    /// shape is one this port computes, and (with the image) the image holds its layout. A tensor group asks every rank
    /// before it gives up the drafter it has.
    ///
    /// # Errors
    /// The refusal the attach would answer.
    pub fn check_dflash(&self, shape: &DFlashShape, image: Option<&[u8]>) -> R<()> {
        let layout = DFlashLayout::of(shape).map_err(fail)?;
        let Some(selector) = shape.selector else {
            return Err(EngineError(
                "the CUDA drafter computes the DFlash 2 candidate selector only".into(),
            ));
        };
        if selector.top_k != SELECTOR_TOP_K
            || shape.model_dim != self.shape.hidden as usize
            || shape.vocabulary != self.shape.vocabulary
            || shape.head_dim != dk::DFLASH_HEAD_WIDTH as usize
            || !shape.block_size.is_power_of_two()
            || shape.block_size < 2
            || shape.kv_width() > 4096
            || shape
                .target_layers
                .iter()
                .any(|l| *l as usize >= self.shape.layers)
            || !matches!(
                self.head,
                super::Table::Bf16(_) | super::Table::Q6K(_) | super::Table::Fp8 { .. }
            )
            || !matches!(
                self.embedding,
                super::Table::Bf16(_)
                    | super::Table::Q4K(_)
                    | super::Table::Q5K(_)
                    | super::Table::Q6KRows(_)
            )
        {
            return Err(EngineError(
                "the drafter was cut for another model or this port does not compute its shape"
                    .into(),
            ));
        }
        if image.is_some_and(|image| image.len() < layout.total_bytes()) {
            return Err(EngineError(
                "the drafter image is shorter than its layout".into(),
            ));
        }
        Ok(())
    }

    /// Attaches the drafter from its image's bytes (the device part first, then the host tables) and shape.
    ///
    /// # Errors
    /// A shape that is not this target's or that this port does not compute (a drafter without a candidate selector, a
    /// head width other than 128), an image shorter than its layout, or a driver refusal.
    pub fn attach_dflash(&mut self, shape: &DFlashShape, image: &[u8]) -> R<()> {
        self.attach_dflash_share(shape, image, &DrafterShare::whole(shape), true)
    }

    /// **Attaches this card's share of the drafter** from the whole drafter's image (`share`: the whole drafter on a
    /// card alone, a rank's heads and feed-forward steps on a tensor group), keeping the selector's codebooks only where
    /// `codebooks` says (the card that walks the selector's paths).
    ///
    /// # Errors
    /// As [`Self::attach_dflash`], and a share that is not this drafter's cut.
    pub(crate) fn attach_dflash_share(
        &mut self,
        shape: &DFlashShape,
        image: &[u8],
        share: &DrafterShare,
        codebooks: bool,
    ) -> R<()> {
        let whole = DFlashLayout::of(shape).map_err(fail)?;
        self.check_dflash(shape, Some(image))?;
        let shape = share.shape();
        let layout = DFlashLayout::of(shape).map_err(fail)?;
        let copies = share.copies(&whole, &layout)?;
        // **A drafter replaced whole or not at all** (the coordinator's ruling of 2026-12-19, the layered drafters' H1 of
        // 850795473): the new drafter is built while the old one stands, so the card holds both for that while, admitted
        // here before any effect; a refused build leaves the old drafter, its graphs and the host's link as they were
        if self.dflash.is_some() {
            dflash_replacement_admitted(
                shape,
                ReplacementSizing {
                    one_budget: self.is_one_budget(),
                    seats: self.limits.seats,
                    rows: self.limits.max_rows,
                    logit_columns: u64::from(self.head_rows),
                    window: self.limits.max_blocks as u64
                        * u64::from(super::CUDA_POOL_BLOCK_POSITIONS),
                    integrated: self.card.info().integrated,
                },
                crate::dense::replacement_room(&self.card, self.ledger.as_ref())?,
            )?;
        }
        let built = self.build_dflash_share(
            shape,
            image,
            (&whole, layout, &copies),
            share.is_split(),
            codebooks,
        );
        let group_member = self.group_member;
        let (graph_set, shifted) = (&mut self.graph_set, &mut self.images.shifted_graphs);
        crate::dense::replace_whole(
            built,
            || {
                if !group_member {
                    graph_set.clear();
                    shifted.clear();
                }
            },
            &mut self.dflash,
        )?;
        // A graph recorded before the drafter has no capture in it. A card alone runs the drafter's pass from now on, its
        // widths recorded at their first use under the one set's budget ([`Self::budget_graph_set`]); a rank of a group is
        // told step by step ([`Self::set_drafter_pass`]) and keeps the drafter's pass's graphs apart, recorded at their
        // first use too.
        if !self.group_member {
            self.drafter_pass = true;
            self.budget_graph_set();
        }
        Ok(())
    }

    /// **Builds this card's share of the drafter** ([`Self::attach_dflash_share`]) beside whatever drafter the card holds:
    /// its image's part (`copies` of `whole` into `layout`), its kernels, work, rings and tables, counted as the card
    /// holds them.
    fn build_dflash_share(
        &self,
        shape: &DFlashShape,
        image: &[u8],
        (whole, layout, copies): (&DFlashLayout, DFlashLayout, &[(usize, usize, usize)]),
        split: bool,
        codebooks: bool,
    ) -> R<Box<DraftState>> {
        let selector = shape.selector.ok_or("selector")?;
        let device_bytes = layout.device_bytes();
        // every buffer the attach allocates is counted at what its allocation takes (the memory contract's C6)
        let held = super::held::Held::open(&self.card, super::held::HeldKind::Drafter);
        let image_buffer = super::held::drafter_alloc(&self.card, device_bytes)?;
        // the image is the drafter's weights on this card (a rank's share of a split drafter); what the count takes
        // after it is the drafter's fixed buffers
        let weights_held = held.taken();
        for &(to, from, bytes) in copies {
            let source = image
                .get(from..from + bytes)
                .ok_or_else(|| EngineError("a drafter share outside the image".into()))?;
            image_buffer
                .view(to, bytes)
                .map_err(fail)?
                .write(source)
                .map_err(fail)?;
        }
        let table = |kind: DFlashTable| -> R<Vec<u8>> {
            let placed = whole.placed_table(kind).map_err(fail)?;
            image
                .get(placed.offset..placed.offset + placed.bytes())
                .map(<[u8]>::to_vec)
                .ok_or_else(|| EngineError("a codebook outside the image".into()))
        };
        let codebooks = if codebooks {
            Some((
                table(DFlashTable::PredecessorCodebook)?,
                table(DFlashTable::SuccessorCodebook)?,
            ))
        } else {
            None
        };
        let t = super::target_of(&self.card)?;
        let mut modules = Vec::new();
        let kernels = DflashKernels {
            products: crate::half_products::HalfProducts::load(&self.card, &mut modules)?,
            conv: super::load_kernel(&self.card, super::e(dk::dflash_conv_f32(t))?, &mut modules)?,
            append: super::load_kernel(
                &self.card,
                super::e(dk::dflash_append_f16(t))?,
                &mut modules,
            )?,
            append_many: super::load_kernel(
                &self.card,
                super::e(dk::dflash_append_many_f16(t))?,
                &mut modules,
            )?,
            attention: super::load_kernel(
                &self.card,
                super::e(dk::dflash_attention_f16(t))?,
                &mut modules,
            )?,
            copy: super::load_kernel(&self.card, super::e(dk::copy_f32(t))?, &mut modules)?,
            top: super::load_kernel(
                &self.card,
                super::e(top_candidates::top_candidates_f32(t))?,
                &mut modules,
            )?,
            _modules: modules,
        };
        let table_positions = self.limits.max_blocks * super::CUDA_POOL_BLOCK_POSITIONS as usize;
        let (cos, sin) = crate::emitter::kernels::rotary::rotary_table(
            shape.rope_base,
            shape.head_dim,
            table_positions,
        );
        let words = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let rows = self.limits.max_rows;
        let (d, kv, qw, hidden, conv_rows) = (
            shape.model_dim,
            shape.kv_width(),
            shape.query_width(),
            shape.hidden_dim,
            shape.conv_rows(),
        );
        let draft_rows = DFLASH_MAX_REQUESTS * shape.block_size;
        let compact_rows = DFLASH_MAX_REQUESTS * (shape.block_size - 1);
        let fb = |elements: usize| super::held::drafter_alloc(&self.card, elements * 4);
        let work = Work {
            acc: fb(rows * d)?,
            part: fb(rows * d)?,
            normed: fb(rows.max(draft_rows) * d)?,
            key: fb(rows.max(draft_rows) * kv)?,
            value: fb(rows.max(draft_rows) * kv)?,
            key_normed: fb(rows.max(draft_rows) * kv)?,
            ids: fb(draft_rows)?,
            positions: fb(draft_rows)?,
            hidden: fb(draft_rows * d)?,
            coef: fb(draft_rows * conv_rows)?,
            conv_out: fb(draft_rows * d)?,
            query: fb(draft_rows * qw)?,
            query_normed: fb(draft_rows * qw)?,
            attended: fb(draft_rows * qw)?,
            projected: fb(draft_rows * d)?,
            gate: fb(draft_rows * hidden)?,
            up: fb(draft_rows * hidden)?,
            activated: fb(draft_rows * hidden)?,
            compact: fb(compact_rows * d)?,
            logits: fb(compact_rows * self.head_rows as usize)?,
            selected: fb(compact_rows * selector.rank)?,
            top_indices: fb(compact_rows * SELECTOR_TOP_K)?,
            top_values: fb(compact_rows * SELECTOR_TOP_K)?,
            half: super::held::drafter_alloc(
                &self.card,
                crate::half_products::half_rows_bytes(half_elements(shape, rows), 1),
            )?,
        };
        let seats = self.limits.seats;
        // **Under the one byte budget a ring is a record of the card's `P`** (TF-P02-104, 2026-11-16, as AMD's and the Apple
        // GPU's): the attach reserves the pool's records with nothing mapped, so the drafter holds its fixed part alone, and
        // a seat's drafting maps one when it takes a ring; beside a pool of seats every ring is allocated here
        let one_budget = self.is_one_budget();
        let (ring_views, records) = if one_budget {
            self.make_ring_records(shape, dflash_pool_rings(seats))?
        } else {
            self.make_ring_pool(shape, dflash_pool_rings(seats))?
        };
        let record_bytes = records.iter().flatten().next().map_or_else(
            || dflash_ring_bytes(shape),
            |record| record.reserved() as u64,
        );
        let rings = super::ring_pool::DrafterRings::new(
            seats,
            ring_views.len(),
            record_bytes,
            one_budget,
            super::ring_pool::RELEASED_RINGS_STAY_SPARE,
            RingRecordMemory {
                records,
                road: one_budget.then(|| RingRecords {
                    account: self.ledger.clone(),
                    slack: self.one_budget_fixed_slack(),
                    no_room: 0,
                }),
            },
        );
        let mut state = Box::new(DraftState {
            shape: shape.clone(),
            split,
            layout,
            image: image_buffer,
            codebooks,
            kernels,
            cos: super::held::drafter_upload(&self.card, &words(&cos))?,
            sin: super::held::drafter_upload(&self.card, &words(&sin))?,
            append_items: super::held::drafter_alloc(&self.card, APPEND_ITEMS_BYTES)?,
            staged: super::held::drafter_alloc(
                &self.card,
                shape.target_layers.len() * DFLASH_STAGE_ROWS * d * 4,
            )?,
            staged_pos: super::held::drafter_alloc(&self.card, DFLASH_STAGE_ROWS * 4)?,
            queue: std::cell::RefCell::new(FollowQueue::default()),
            defer: std::cell::Cell::new(true),
            table_positions,
            capture: super::held::drafter_alloc(
                &self.card,
                shape.target_layers.len() * capture_rows(rows) * d * 4,
            )?,
            capture_rows: capture_rows(rows),
            capture_from: 0,
            chosen: super::held::drafter_alloc(&self.card, self.limits.logit_rows() * 4)?,
            work,
            rings: std::cell::RefCell::new(rings),
            ring_views,
            held: vec![Some(0); seats],
            base: vec![0; seats],
            selected: vec![Vec::new(); seats],
            prefetched: vec![None; seats],
            drafting: vec![false; seats],
            quiet: vec![0; seats],
            let_go: vec![false; seats],
            _small: None,
            _class_accounts: Vec::new(),
        });
        // the weights and the fixed buffers as accounts of this card's ledger (ADR-0069 step 2a): a rank's share is on
        // its own card's, and they go back with the drafter, at a detach as at the engine's drop
        let (held_bytes, small) = held.close();
        state._small = small;
        state._class_accounts = super::held::class_accounts(
            &self.card,
            weights_held,
            held_bytes.saturating_sub(weights_held),
        );
        Ok(state)
    }

    /// **The merged candidates of the proposal rows `compact` when the head is applied in `blocks` equal blocks of
    /// rows** (an instrument: a tensor group's cards each apply one block): per row sixteen `(index, value)` merged in
    /// the one-card pick's order. The answer must not depend on `blocks`.
    ///
    /// # Errors
    /// No drafter, a head that is not `BF16` or does not divide into the blocks, or a driver refusal.
    pub fn dflash_head_blocks(
        &mut self,
        compact: &[u8],
        rows: usize,
        blocks: usize,
    ) -> R<Vec<(u32, f32)>> {
        let Self {
            dflash,
            kernels,
            stream,
            card,
            head,
            head_rows,
            ..
        } = self;
        let state = dflash.as_ref().ok_or("no drafter")?;
        let super::Table::Bf16(head) = &*head else {
            return Err(EngineError(
                "the drafter reads the target's BF16 head".into(),
            ));
        };
        let d = state.shape.model_dim;
        let width = (*head_rows as usize) / blocks.max(1);
        if blocks == 0 || width * blocks != *head_rows as usize || compact.len() != rows * d * 4 {
            return Err(EngineError(
                "a head that does not divide into the blocks".into(),
            ));
        }
        let alloc = |bytes: usize| card.alloc(bytes.max(16)).map_err(fail);
        let (input, rounded) = (alloc(rows * d * 4)?, alloc(rows * d * 2)?);
        input
            .view(0, compact.len())
            .map_err(fail)?
            .write(compact)
            .map_err(fail)?;
        let (logits, indices, values) = (
            alloc(rows * width * 4)?,
            alloc(rows * SELECTOR_TOP_K * 4)?,
            alloc(rows * SELECTOR_TOP_K * 4)?,
        );
        let mut offers: Vec<Vec<(u32, f32)>> = vec![Vec::new(); rows];
        for block in 0..blocks {
            let view = head
                .view(block * width * d * 2, width * d * 2)
                .map_err(fail)?;
            launch_head_product(
                kernels,
                stream,
                Arg::View(&view),
                (&input, &rounded, &logits),
                (d, width as u32, rows),
            )?;
            let launch =
                top_candidates::launch_config(rows as u32).ok_or("top candidates launch")?;
            state.kernels.top.launch(
                launch.grid,
                launch.block,
                0,
                &[
                    Arg::Ptr(&logits),
                    Arg::Ptr(&indices),
                    Arg::Ptr(&values),
                    Arg::U32(width as u32),
                ],
                Some(stream),
            )?;
            card.synchronize().map_err(fail)?;
            let mut index_bytes = vec![0u8; rows * SELECTOR_TOP_K * 4];
            indices.read(&mut index_bytes).map_err(fail)?;
            let mut value_bytes = vec![0u8; rows * SELECTOR_TOP_K * 4];
            values.read(&mut value_bytes).map_err(fail)?;
            let value_words = floats(&value_bytes);
            for (row, offer) in offers.iter_mut().enumerate() {
                for k in 0..SELECTOR_TOP_K {
                    let at = (row * SELECTOR_TOP_K + k) * 4;
                    let local =
                        u32::from_le_bytes(index_bytes[at..at + 4].try_into().map_err(fail)?);
                    offer.push((
                        (block * width) as u32 + local,
                        value_words[row * SELECTOR_TOP_K + k],
                    ));
                }
            }
        }
        Ok(offers
            .iter()
            .flat_map(|offer| merge_candidates(offer))
            .collect())
    }

    /// **A draft for one seat, stopped before the selector** (a rank of a tensor group, each with its share): as
    /// [`Self::dflash_draft_one`] starts it, the seat's ring taken and its drafting noted, and no proposals when the
    /// pool has no ring. The seat's context is forgotten on a failure.
    ///
    /// # Errors
    /// As [`Self::dflash_draft`].
    pub(crate) fn dflash_draft_raw(
        &mut self,
        slot: u32,
        anchor: u32,
        want: usize,
    ) -> R<Option<RawDraft>> {
        let seat = slot as usize;
        // a seat the host's gate let go drafts nothing and takes no ring (ABI 86)
        if self.dflash_let_go_marked(seat) {
            return Ok(None);
        }
        {
            let state = self.dflash.as_mut().ok_or("no drafter")?;
            if !state.acquire_ring(seat, true) {
                return Ok(None);
            }
            if let Some(drafting) = state.drafting.get_mut(seat) {
                *drafting = true;
            }
            if let Some(quiet) = state.quiet.get_mut(seat) {
                *quiet = 0;
            }
        }
        match self.draft_stage(&[DraftSeat { slot, anchor }], want, true) {
            Ok(Drafted::Raw(raw)) => Ok(Some(raw)),
            Ok(Drafted::Tokens(_)) => Err(EngineError("a draft pass that did not stop".into())),
            Err(error) => {
                if let Some(held) = self
                    .dflash
                    .as_mut()
                    .and_then(|state| state.held.get_mut(seat))
                {
                    *held = None;
                }
                Err(error)
            }
        }
    }

    /// Whether the drafter can follow `slot` from `position` (`None`: from wherever its context stands): the seat starts
    /// a sequence there, or its context reaches that position.
    #[must_use]
    pub(crate) fn dflash_followable(&self, slot: usize, position: Option<u32>) -> bool {
        let held = self
            .dflash
            .as_ref()
            .and_then(|state| state.held.get(slot).copied());
        match (held, position) {
            (None, _) => false,
            (Some(held), None) => held.is_some(),
            (Some(held), Some(first)) => {
                first == 0 || held.is_some_and(|now| first as usize <= now)
            }
        }
    }

    /// **The residual rows the last pass captured for the drafter** (an instrument): for each captured layer in order,
    /// the first `rows` rows, `f32`.
    ///
    /// # Errors
    /// No drafter, more rows than the capture holds, or a driver refusal.
    pub fn dflash_capture_read(&self, rows: usize) -> R<Vec<u8>> {
        let state = self.dflash.as_ref().ok_or("no drafter")?;
        if rows > state.capture_rows {
            return Err(EngineError("more rows than the capture holds".into()));
        }
        let d = state.shape.model_dim;
        let mut out = vec![0u8; state.shape.target_layers.len() * rows * d * 4];
        for index in 0..state.shape.target_layers.len() {
            state
                .capture
                .view(index * state.capture_rows * d * 4, rows * d * 4)
                .map_err(fail)?
                .read(&mut out[index * rows * d * 4..(index + 1) * rows * d * 4])
                .map_err(fail)?;
        }
        Ok(out)
    }

    /// **Where this card's drafter stands for seat `slot`**: the positions its context holds (`None`: unknown), its
    /// ring's first position, whether it holds a ring and whether its pool has one to give. The ranks of a group hold
    /// one state; a draft launches only where every rank answers the same.
    #[must_use]
    pub(crate) fn dflash_seat_mark(
        &self,
        slot: usize,
    ) -> Option<(Option<usize>, usize, bool, bool)> {
        let state = self.dflash.as_ref()?;
        Some((
            *state.held.get(slot)?,
            *state.base.get(slot)?,
            state.ring_of(slot).is_some(),
            state.rings.borrow().free_by_count(),
        ))
    }

    /// The rings the drafter's pool made at attach (held by seats or not).
    #[must_use]
    pub(crate) fn dflash_pool_rings_held(&self) -> usize {
        self.dflash
            .as_ref()
            .map_or(0, |state| state.rings.borrow().rings())
    }

    /// Gives back the rings of the pool past `rings` (a group keeps the rings its poorest rank made, so its ranks take
    /// and give back rings alike); called right after the attach, when no seat holds one.
    pub(crate) fn dflash_keep_pool_rings(&mut self, rings: usize) {
        if let Some(state) = self.dflash.as_mut() {
            state.rings.get_mut().keep(rings);
            state.ring_views.truncate(rings);
        }
    }

    /// Forgets what the drafter knows of `slot`'s history (a draft of the group failed part-way).
    pub(crate) fn dflash_forget(&mut self, slot: usize) {
        if let Some(held) = self
            .dflash
            .as_mut()
            .and_then(|state| state.held.get_mut(slot))
        {
            *held = None;
        }
    }

    /// **The selector's walk over candidates merged from every rank's head rows** (`merged`: sixteen
    /// `(index, value)` a proposal row, in the one-card pick's order).
    ///
    /// # Errors
    /// No drafter, or candidates of another count.
    pub(crate) fn dflash_walk(&self, raw: &RawDraft, merged: &[(u32, f32)]) -> R<Vec<u32>> {
        let state = self.dflash.as_ref().ok_or("no drafter")?;
        let selector = state.shape.selector.ok_or("selector")?;
        if merged.len() != raw.compact_rows * SELECTOR_TOP_K {
            return Err(EngineError("candidates of another count".into()));
        }
        let indices: Vec<u32> = merged.iter().map(|offer| offer.0).collect();
        let values: Vec<f32> = merged.iter().map(|offer| offer.1).collect();
        let (predecessor, successor) = state.codebooks.as_ref().ok_or("codebooks")?;
        let mut paths = walk_paths(
            &raw.anchors,
            raw.want,
            selector.rank,
            (&indices, &values),
            &raw.hidden,
            (predecessor, successor),
        );
        Ok(paths.pop().unwrap_or_default())
    }

    /// Makes this engine a member of a tensor group with a drafter (or not): the group then says, step by step,
    /// whether the pass is the drafter's ([`Self::set_drafter_pass`]).
    pub fn join_group_drafting(&mut self, on: bool) {
        self.group_member = on;
        if !on {
            self.drafter_pass = false;
            self.capture_gather.clear();
            self.drafter_graphs.clear();
        }
    }

    /// Whether the next steps run the drafter's pass: the whole residual on the card (no reduction by rows, no fused
    /// residual add), captured for the drafter, not padded to a recorded count. Every rank of a group runs the same.
    pub fn set_drafter_pass(&mut self, on: bool) {
        self.drafter_pass = on;
    }

    /// **Passes over the drafter for the next pass** (ABI 48, `prompt_end`): a pass whose every run ends at least the
    /// ring's positions before its prompt's end writes nothing the ring will hold at the prompt's end, so the card runs
    /// it as a plain pass (nothing captured, projected or appended) and [`Self::dflash_follow`] only moves the ring's
    /// bookkeeping as an append would. A rank of a group, and a card without a drafter, ignore it.
    pub fn set_pass_over(&mut self, on: bool) {
        let on = on
            && self.dflash.is_some()
            && !self.group_member
            && (self.drafter_pass || self.pass_over);
        if on == self.pass_over {
            return;
        }
        self.pass_over = on;
        self.drafter_pass = !on;
    }

    /// The bookkeeping of [`Self::follow`] for runs the drafter passed over: the same `held` and `base` an append
    /// would leave, no row moved. The rows between the base and the first run that is followed are never read: the
    /// passed-over runs end at least a ring before the prompt's end, where the ring's window begins.
    fn dflash_pass_over(&mut self, runs: &[ContextRun]) {
        let Some(state) = self.dflash.as_mut() else {
            return;
        };
        let busy: Vec<usize> = runs.iter().map(|run| run.slot).collect();
        // a pass the drafter passes over is a pass of these seats for the ring reclaim's clock, as an append is: a
        // promised seat in a long prompt is never idle to the second tier while its prompt runs
        state.rings.get_mut().appended(busy.iter().copied());
        for run in runs {
            let Some(held) = state.held.get(run.slot).copied() else {
                continue;
            };
            if run.first == 0 {
                state.held[run.slot] = Some(0);
                state.base[run.slot] = 0;
                if !state.acquire_ring(run.slot, true) {
                    state.take_idle_ring(run.slot, &busy);
                }
            } else if !held.is_some_and(|now| run.first <= now) {
                state.held[run.slot] = None;
                continue;
            }
            let end = run.first + run.count;
            if !state.acquire_ring(run.slot, true) {
                state.held[run.slot] = None;
                continue;
            }
            state.held[run.slot] = state.place(run.slot, run.first, end).map(|_| end);
        }
    }

    /// Names the layers whose residual the drafter captures (for every rank of the group: a pass by rows gathers the
    /// residual after each of them).
    pub fn set_capture_layers(&mut self, layers: &[u32]) {
        self.capture_gather = layers.iter().map(|layer| *layer as usize).collect();
    }

    /// Takes the drafter away.
    pub fn detach_dflash(&mut self) {
        self.dflash = None;
        if !self.group_member {
            self.drafter_pass = false;
            self.graph_set.clear();
            self.images.shifted_graphs.clear();
            self.budget_graph_set();
        }
    }

    /// Whether a drafter is attached.
    #[must_use]
    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// The most proposals one draft carries.
    #[must_use]
    pub fn dflash_block(&self) -> usize {
        self.dflash
            .as_ref()
            .map_or(0, |state| state.shape.block_size - 1)
    }

    /// **Takes seat `slot` a ring now, ahead of its first pass** (its promise's grant, under the one byte budget): a free
    /// ring taken and its record mapped in the room the host's room road made for it first
    /// ([`Self::dflash_ring_room_wanted`]), or nothing taken (no drafter, the pool is dry by count, or the room the
    /// promises leave cannot back the record). The seat's
    /// context is untouched: its first pass from position zero starts it on the ring it holds. Answers whether the seat
    /// holds a ring.
    pub fn dflash_take_ring(&mut self, slot: usize) -> bool {
        if self.dflash.is_none() {
            return false;
        }
        self.dflash
            .as_mut()
            .is_some_and(|state| state.acquire_ring(slot, false))
    }

    /// Whether seat `slot` holds a drafter ring now.
    #[must_use]
    pub fn dflash_ring_held(&self, slot: usize) -> bool {
        self.dflash
            .as_ref()
            .is_some_and(|state| state.ring_of(slot).is_some())
    }

    /// **Notes the seats between requests** (holding no promise, `idle`): a sequence that begins at position zero where
    /// no free ring can be taken takes the ring of one of them ([`DraftState::take_idle_ring`]).
    pub fn dflash_note_idle(&mut self, idle: &[usize]) {
        if let Some(state) = self.dflash.as_mut() {
            state.rings.get_mut().note_idle(idle);
        }
    }

    /// **Ends seat `slot`'s drafting sequence** (released or cut to nothing): its ring goes back to the pool (under the
    /// one byte budget its record stays mapped as a spare, `ring_pool::RELEASED_RINGS_STAY_SPARE`, until room is asked of
    /// the records: a serving road that releases a ring for its bytes gives the spares back at once) and the drafter holds
    /// nothing of the seat. A seat that finds the pool dry when its next sequence begins drafts nothing
    /// until the sequence after (prompt lookup still serves it), unless a seat between requests holds one
    /// ([`DraftState::take_idle_ring`]).
    pub fn dflash_release(&mut self, slot: usize) {
        if let Some(state) = self.dflash.as_mut() {
            state.release_ring(slot);
        }
    }

    /// **The host's gate let seat `slot`'s request go for good** (ABI 86's `let_go_drafting`): its ring goes back to the
    /// pool now ([`Self::dflash_release`]'s give, a released ring a mapped spare under the one byte budget) and the seat
    /// holds no context, so no pass follows it (a run past position zero of a seat that holds none is passed over) and
    /// none appends its rows, where it was followed to its release. A run from position zero, its next request, takes a
    /// ring again. A pass already queued wrote its rows ahead of any later pass on the stream, so the ring's next holder
    /// writes over them.
    ///
    /// The seat is marked let go until its next request ([`Self::dflash_take_in`]): its draft made ahead and its drafting
    /// mark went with the ring ([`DraftState::release_ring`]), and no ask drafts it or takes it a ring, nor any other
    /// seat's pass ([`Self::dflash_can_draft`]).
    pub fn dflash_let_go(&mut self, slot: usize) {
        if let Some(state) = self.dflash.as_mut() {
            state.release_ring(slot);
            if let Some(held) = state.held.get_mut(slot) {
                *held = None;
            }
            if let Some(gone) = state.let_go.get_mut(slot) {
                *gone = true;
            }
        }
    }

    /// **Seat `slot`'s next request starts** (its first promise): a seat the host's gate let go may draft again, from the
    /// ring its next run from position zero takes.
    pub fn dflash_take_in(&mut self, slot: usize) {
        if let Some(gone) = self
            .dflash
            .as_mut()
            .and_then(|state| state.let_go.get_mut(slot))
        {
            *gone = false;
        }
    }

    /// Whether the host's gate let `slot` go and its next request has not started ([`Self::dflash_let_go`]).
    fn dflash_let_go_marked(&self, slot: usize) -> bool {
        self.dflash
            .as_ref()
            .and_then(|state| state.let_go.get(slot).copied())
            .unwrap_or(false)
    }

    /// The pool of `count` rings, cut short where the card's free memory cannot hold another beside a reserve; no ring is
    /// a record.
    fn make_ring_pool(&self, shape: &DFlashShape, count: usize) -> R<RingSet> {
        let (row, layers) = (ring_plane_bytes(shape), shape.layers);
        let mut pool = Vec::with_capacity(count);
        'rings: for _ in 0..count {
            let free = self.card.measured_free_memory().map_err(fail)?;
            if free < (2 * layers * row) as u64 + DFLASH_RING_RESERVE_BYTES {
                break;
            }
            let (mut keys, mut values) = (Vec::with_capacity(layers), Vec::with_capacity(layers));
            for _ in 0..layers {
                let (Ok(key), Ok(value)) = (self.card.alloc(row), self.card.alloc(row)) else {
                    break 'rings;
                };
                keys.push(key);
                values.push(value);
            }
            pool.push(SeatRing { keys, values });
        }
        if pool.is_empty() {
            return Err(EngineError(
                "the card has no room for one ring of the drafter's context".into(),
            ));
        }
        let records = pool.iter().map(|_| None).collect();
        Ok((pool, records))
    }

    /// **The pool of `count` ring records** (the one byte budget): each one reservation of [`dflash_ring_bytes`] with
    /// nothing mapped, every layer's keys then its values in [`ring_plane_bytes`] each ([`ring_record_planes`]), its maps
    /// charged to the engine's account where it has joined its card's ledger.
    fn make_ring_records(&self, shape: &DFlashShape, count: usize) -> R<RingSet> {
        let bytes = usize::try_from(dflash_ring_bytes(shape)).map_err(fail)?;
        let mut pool = Vec::with_capacity(count);
        let mut records = Vec::with_capacity(count);
        for _ in 0..count {
            // a record is mapped and given back whole: one extent
            let mut record = self
                .card
                .reserve_growable(bytes.max(16), bytes)
                .map_err(fail)?;
            if let Some(account) = &self.ledger {
                record
                    .attach_account(std::sync::Arc::clone(account))
                    .map_err(fail)?;
            }
            let view = record.buffer();
            let mut planes = ring_record_planes(shape)
                .map(|(offset, len)| view.alias(offset, len).map_err(fail));
            let keys = planes.by_ref().take(shape.layers).collect::<R<Vec<_>>>()?;
            let values = planes.collect::<R<Vec<_>>>()?;
            pool.push(SeatRing { keys, values });
            records.push(Some(record));
        }
        Ok((pool, records))
    }

    /// **Charges the drafter's ring records to `account`** from now on (the engine joined its card's ledger after the
    /// attach); nothing for rings allocated beside a pool of seats.
    ///
    /// # Errors
    /// The budget has no room for a record mapped already.
    pub(super) fn dflash_attach_ledger(
        &mut self,
        account: &std::sync::Arc<tenta_cache::device_ledger::Account>,
    ) -> R<()> {
        let Some(state) = self.dflash.as_mut() else {
            return Ok(());
        };
        let memory = state.rings.get_mut().memory_mut();
        let Some(road) = memory.road.as_mut() else {
            return Ok(());
        };
        road.account = Some(std::sync::Arc::clone(account));
        for record in memory.records.iter_mut().flatten() {
            record
                .attach_account(std::sync::Arc::clone(account))
                .map_err(fail)?;
        }
        Ok(())
    }

    /// The address of seat `slot`'s ring (its first layer's keys), if it holds one: which ring a seat took.
    #[cfg(test)]
    fn dflash_ring_address(&self, slot: usize) -> Option<u64> {
        let ring = self.dflash.as_ref()?.ring_of(slot)?;
        ring.keys.first().map(DeviceBuffer::address)
    }

    /// **The bytes of seat `slot`'s records of `P`** (the one byte budget): its recurrent state page and its drafter ring's
    /// record, each where it holds one; what retiring it gives back to the budget (the ring's record stays a spare at the
    /// release, `ring_pool::RELEASED_RINGS_STAY_SPARE`, which the serving part's retire gives back with the spares, and
    /// [`Self::trim_state_pages`] too).
    #[must_use]
    pub fn seat_record_bytes(&self, slot: usize) -> u64 {
        let page = self.snapshot_page_bytes();
        let held_page = self
            .state_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .page(slot)
            .is_some();
        let ring = self.dflash.as_ref().map_or(0, |state| {
            let rings = state.rings.borrow();
            rings
                .holds(slot)
                .and_then(|ring| rings.memory().records.get(ring))
                .and_then(Option::as_ref)
                .map_or(0, |record| record.mapped_bytes() as u64)
        });
        u64::from(held_page) * page + ring
    }

    /// **The bytes one ring record of the attached drafter takes from `P`** (the one byte budget); zero beside a pool of
    /// seats and without a drafter. A seat opening a request maps one at its promise's grant (or, where none could be taken
    /// then, at its first follow) and keeps it to its release.
    #[must_use]
    pub fn dflash_one_ring_record_bytes(&self) -> u64 {
        self.dflash.as_ref().map_or(0, |state| {
            state
                .rings
                .borrow()
                .memory()
                .records
                .iter()
                .flatten()
                .next()
                .map_or(0, |record| record.reserved() as u64)
        })
    }

    /// **The room the ring records `slots` would take from the pool asks of the pool's tail** (the one byte budget): the
    /// bytes of the rings the seats without one would back (a take reuses a spare first, ADR-0069 step 4b, and only a
    /// ring with no memory asks for bytes), plus the account's own hold ahead and the slack the take's room rule
    /// (`ring_room`) keeps beside them; zero where no seat of `slots` would back a ring, where the rings draw on no
    /// account, and without a drafter. **The engine never makes this room itself**: a trim of the pool's tail inside a
    /// pass would move the pool's mapped frontier behind the seat pool's back (its block limit and table, and under
    /// ADR-0069 the shared pool's backed extents), so the host's room road asks for it before every word whose pass can
    /// take a ring (`plugin::serving::ServedModel::make_ring_room`, which gives the backed extents back on the shared
    /// pool's road), and a take that then finds no room takes no ring (the
    /// seat's context forgotten, no drafting, as before).
    #[must_use]
    pub fn dflash_ring_room_wanted(&self, slots: &[usize]) -> u64 {
        let Some(state) = self.dflash.as_ref() else {
            return 0;
        };
        let rings = state.rings.borrow();
        let Some((account, slack)) = rings
            .memory()
            .road
            .as_ref()
            .and_then(|road| road.account.clone().map(|account| (account, road.slack)))
        else {
            return 0;
        };
        let wanting = slots
            .iter()
            .filter(|&&slot| slot < state.held.len() && rings.holds(slot).is_none())
            .count();
        let needed = rings.unbacked_takes(wanting) as u64 * self.dflash_one_ring_record_bytes();
        ring_room_asked(needed, account.held_ahead(), slack)
    }

    /// **The bytes the drafter's ring records hold mapped now** (the one byte budget: the rings seats hold); zero beside a
    /// pool of seats, whose rings are the drafter's fixed allocations, and without a drafter.
    #[must_use]
    pub fn dflash_ring_mapped_bytes(&self) -> u64 {
        self.dflash.as_ref().map_or(0, |state| {
            state
                .rings
                .borrow()
                .memory()
                .records
                .iter()
                .flatten()
                .map(|record| record.mapped_bytes() as u64)
                .sum()
        })
    }

    /// **The bytes of the drafter's spare rings** (the one byte budget; ADR-0069 step 4b): rings no seat holds whose records
    /// stay mapped, which [`Self::dflash_give_back_spare_rings`] (and so [`Self::trim_state_pages`]) gives back to `P`; the
    /// room a room road can count on beside the idle seats' records. Zero beside a pool of seats and without a drafter.
    #[must_use]
    pub fn dflash_spare_ring_bytes(&self) -> u64 {
        self.dflash
            .as_ref()
            .map_or(0, |state| state.rings.borrow().spare_bytes())
    }

    /// **Gives the drafter's spare rings' records back to `P`** (the one byte budget; ADR-0069 step 4b, ruling 2): with
    /// the hysteresis on (`ring_pool::RELEASED_RINGS_STAY_SPARE`) a ring a seat gave back stays mapped as a spare, which the
    /// next take reuses with no map, until room is asked of the records, here, through [`Self::trim_state_pages`] (the
    /// host's give-back road), and the serving roads that release a ring for its bytes; with it off the only spares are
    /// rings whose unmap the driver refused. Zero beside a pool of seats and without a drafter. Answers the bytes given
    /// back.
    ///
    /// # Errors
    /// None today: an unmap the driver refuses leaves the ring a spare.
    pub fn dflash_give_back_spare_rings(&self) -> R<u64> {
        self.dflash
            .as_ref()
            .map_or(Ok(0), |state| state.rings.borrow_mut().give_back_spares())
    }

    /// **Gives the drafter's spare rings past the kept one back to `P`** (the one byte budget; ruling 2's trim,
    /// `tenta_pool_runtime::SPARE_RECORDS_KEPT` kept mapped): the host's trim where its workspace shares the card's budget
    /// and its seats' blocks fell. Zero beside a pool of seats and without a drafter. Answers the bytes given back.
    #[must_use]
    pub fn dflash_trim_spare_rings(&self) -> u64 {
        self.dflash
            .as_ref()
            .map_or(0, |state| state.rings.borrow_mut().trim_spares())
    }

    /// **Seat `slot`'s drafter context as it stands**: the ring it holds, the position its context ends at and the
    /// context's base; `None` where it holds no ring or no known context, or without a drafter. The section a snapshot
    /// or a seat image carries ([`Self::dflash_context_export`]) is read from exactly these, so two equal marks read the
    /// same section (no row of the ring below the context's end is written but by the seat's own appends).
    #[must_use]
    pub fn dflash_context_mark(&self, slot: usize) -> Option<[usize; 3]> {
        let state = self.dflash.as_ref()?;
        let ring = state.rings.borrow().holds(slot)?;
        let held = state.held.get(slot).copied().flatten()?;
        Some([ring, held, state.base.get(slot).copied().unwrap_or(0)])
    }

    /// Forgets everything the drafter knows of `slot`: it holds nothing again.
    pub fn dflash_reset(&mut self, slot: usize) {
        if let Some(state) = self.dflash.as_mut() {
            state
                .queue
                .borrow_mut()
                .items
                .retain(|item| item.slot != slot);
            if let Some(held) = state.held.get_mut(slot) {
                *held = Some(0);
            }
            if let Some(base) = state.base.get_mut(slot) {
                *base = 0;
            }
            if let Some(record) = state.selected.get_mut(slot) {
                record.clear();
            }
            if let Some(slot) = state.prefetched.get_mut(slot) {
                *slot = None;
            }
        }
    }

    /// Bytes of the drafter's context section of a snapshot page (zero without a drafter): a header of two words (the
    /// rows carried and the logical position they end at), then every layer's keys and values for the newest
    /// [`DFLASH_CONTEXT_POSITIONS`] positions.
    #[must_use]
    pub fn dflash_context_bytes(&self) -> u64 {
        self.dflash.as_ref().map_or(0, |state| {
            16 + (state.shape.layers * 2 * DFLASH_CONTEXT_POSITIONS * state.shape.kv_width() * 2)
                as u64
        })
    }

    /// Reads `slot`'s drafter context for a snapshot: the newest rows its ring holds, or an empty section (no rows)
    /// where the context is unknown.
    ///
    /// # Errors
    /// A driver refusal.
    pub fn dflash_context_export(&self, slot: usize) -> R<Vec<u8>> {
        self.context_section(slot, None)
    }

    /// [`Self::dflash_context_export`] as it stood at absolute `position` inside the seat's last prompt pass: the
    /// newest rows below it (at most [`DFLASH_CONTEXT_POSITIONS`], none below the ring's first position), ending
    /// there. The ring is linear from its base and a slide keeps the newest [`DFLASH_KEPT_POSITIONS`] rows below
    /// the pass's first position, so the rows below a boundary `position > first` are in it whenever
    /// `position - 2048 >= first - 2560`, which every boundary of a pass satisfies. The caller has checked that the
    /// ring is as the pass left it ([`Self::interior_rows`]).
    ///
    /// # Errors
    /// A driver refusal.
    pub fn dflash_context_export_at(&self, slot: usize, position: usize) -> R<Vec<u8>> {
        self.context_section(slot, Some(position))
    }

    fn context_section(&self, slot: usize, at: Option<usize>) -> R<Vec<u8>> {
        self.dflash_flush()?;
        let Some(state) = self.dflash.as_ref() else {
            return Ok(Vec::new());
        };
        let row = state.shape.kv_width() * 2;
        let total = self.dflash_context_bytes() as usize;
        // the pages are written before the driver copies into them (a copy into untouched pages is slow)
        let mut section = Vec::with_capacity(total);
        section.resize(total, 0xA5);
        let held = state.held.get(slot).copied().flatten();
        let ring = state.ring_of(slot);
        let (rows, end) = match (held, ring) {
            (Some(held), Some(_)) => {
                let base = state.base[slot];
                // a boundary inside the pass ends below what the ring holds
                let end = at.map_or(held, |position| position.min(held));
                (end.saturating_sub(base).min(DFLASH_CONTEXT_POSITIONS), end)
            }
            _ => (0, 0),
        };
        section[..8].copy_from_slice(&(rows as u64).to_le_bytes());
        section[8..16].copy_from_slice(&(end as u64).to_le_bytes());
        if rows > 0
            && let Some(ring) = ring
        {
            let first = end - state.base[slot] - rows;
            let plane = DFLASH_CONTEXT_POSITIONS * row;
            for (index, buffer) in ring.keys.iter().chain(&ring.values).enumerate() {
                let at = 16 + index * plane;
                buffer
                    .view(first * row, rows * row)
                    .map_err(fail)?
                    .read(&mut section[at..at + rows * row])
                    .map_err(fail)?;
            }
        }
        Ok(section)
    }

    /// Writes a section [`Self::dflash_context_export`] read into `slot`: its rows become the newest of the seat's
    /// context, ending at the position the section names; an empty section leaves the context unknown.
    ///
    /// # Errors
    /// A section of another size or a driver refusal.
    pub fn dflash_context_import(&mut self, slot: usize, section: &[u8]) -> R<()> {
        if self.dflash.is_none() {
            return Ok(());
        }
        self.dflash_flush()?;
        if section.len() as u64 != self.dflash_context_bytes() {
            return Err(EngineError(
                "a drafter context section of another size".into(),
            ));
        }
        let rows = u64::from_le_bytes(section[..8].try_into().map_err(|_| fail("rows"))?) as usize;
        let end = u64::from_le_bytes(section[8..16].try_into().map_err(|_| fail("end"))?) as usize;
        if rows > DFLASH_CONTEXT_POSITIONS || rows > end {
            return Err(EngineError("a drafter context section out of range".into()));
        }
        let Some(state) = self.dflash.as_mut() else {
            return Ok(());
        };
        if slot >= state.held.len() {
            return Err(EngineError("a seat outside the drafter".into()));
        }
        if rows == 0 {
            state.held[slot] = None;
            state.base[slot] = 0;
            return Ok(());
        }
        let row = state.shape.kv_width() * 2;
        if !state.acquire_ring(slot, true) {
            // the pool is dry: the seat's context stays unknown until its next sequence
            state.held[slot] = None;
            state.base[slot] = 0;
            return Ok(());
        }
        let plane = DFLASH_CONTEXT_POSITIONS * row;
        if let Some(ring) = state.ring_of(slot) {
            for (index, buffer) in ring.keys.iter().chain(&ring.values).enumerate() {
                let at = 16 + index * plane;
                buffer
                    .view(0, rows * row)
                    .map_err(fail)?
                    .write(&section[at..at + rows * row])
                    .map_err(fail)?;
            }
        }
        state.held[slot] = Some(end);
        state.base[slot] = end - rows;
        if let Some(record) = state.selected.get_mut(slot) {
            record.clear();
        }
        if let Some(entry) = state.prefetched.get_mut(slot) {
            *entry = None;
        }
        Ok(())
    }

    /// Starts `slot`'s drafter context at `position`, as if its window had slid past everything before it: for a seat
    /// attached to a prefix whose positions below `position` never ran through this engine's passes.
    pub fn dflash_start_at(&mut self, slot: usize, position: usize) {
        self.dflash_reset(slot);
        if let Some(state) = self.dflash.as_mut() {
            if let Some(held) = state.held.get_mut(slot) {
                *held = Some(position);
            }
            if let Some(base) = state.base.get_mut(slot) {
                *base = position;
            }
            if !state.acquire_ring(slot, true) {
                state.held[slot] = None;
            }
        }
    }

    /// **Notes what the target chose after each row of a pass** (greedy, on the card), per seat, replacing the seat's
    /// last record. `runs` are `(slot, first position, rows with a choice)`; the choices follow in order.
    pub(super) fn dflash_note_selected(&mut self, runs: &[(usize, usize, usize)]) {
        if self.dflash.is_none() || self.limits.seats < 2 || !self.drafter_pass || self.group_member
        {
            return;
        }
        let total: usize = runs.iter().map(|run| run.2).sum();
        let Some(chosen) = self.dflash.as_ref().map(|state| &state.chosen) else {
            return;
        };
        let Ok(tokens) = self.greedy_into(total, chosen) else {
            return;
        };
        let Some(state) = self.dflash.as_mut() else {
            return;
        };
        let mut at = 0;
        for &(slot, first, count) in runs {
            if let Some(record) = state.selected.get_mut(slot) {
                record.clear();
                record
                    .extend((0..count).filter_map(|i| tokens.get(at + i).map(|t| (first + i, *t))));
            }
            at += count;
        }
    }

    /// **Drafts for `slot` after `anchor`, and in the same pass for every other seat that has been drafting and whose
    /// next anchor its last pass already chose**, so a round of concurrent requests reads the drafter's weights and the
    /// target's head once rather than once a request. A draft made ahead is answered when its seat asks for the same
    /// position and anchor.
    ///
    /// # Errors
    /// As [`Self::dflash_draft`].
    pub fn dflash_draft_one(
        &mut self,
        slot: u32,
        anchor: u32,
        want: usize,
        held: &[usize],
    ) -> R<Vec<u32>> {
        let seat = slot as usize;
        let position = held.get(seat).copied().ok_or("slot")?;
        // a seat the host's gate let go drafts nothing and takes no ring (ABI 86)
        if self.dflash_let_go_marked(seat) {
            return Ok(Vec::new());
        }
        {
            let state = self.dflash.as_mut().ok_or("no drafter")?;
            if !state.acquire_ring(seat, true) {
                return Ok(Vec::new());
            }
            if let Some(drafting) = state.drafting.get_mut(seat) {
                *drafting = true;
            }
            if let Some(quiet) = state.quiet.get_mut(seat) {
                *quiet = 0;
            }
            if let Some(entry) = state.prefetched.get_mut(seat)
                && let Some((at, token, tokens)) = entry.take()
                && at == position
                && token == anchor
                && tokens.len() >= want
            {
                return Ok(tokens);
            }
        }
        let mut requests = vec![DraftSeat { slot, anchor }];
        let mut positions = vec![position];
        for other in 0..self.limits.seats {
            if requests.len() >= DFLASH_MAX_REQUESTS {
                break;
            }
            if other == seat || !self.dflash_can_draft(other, held.get(other).copied().unwrap_or(0))
            {
                continue;
            }
            let at = held[other];
            let Some(state) = self.dflash.as_mut() else {
                break;
            };
            if !state.drafting[other] || state.ring_of(other).is_none() {
                continue;
            }
            state.quiet[other] += 1;
            if state.quiet[other] > DRAFTING_QUIET_ROUNDS {
                state.drafting[other] = false;
                continue;
            }
            // the token the target chose after the seat's last fed row is the next anchor, if it decodes greedily
            let predicted = state.selected[other]
                .iter()
                .find(|(row_at, _)| *row_at + 1 == at)
                .map(|(_, token)| *token);
            if let Some(token) = predicted {
                requests.push(DraftSeat {
                    slot: other as u32,
                    anchor: token,
                });
                positions.push(at);
            }
        }
        let drafted = self.dflash_draft(&requests, want)?;
        let state = self.dflash.as_mut().ok_or("no drafter")?;
        let mut mine = Vec::new();
        for (index, (request, tokens)) in requests.iter().zip(drafted).enumerate() {
            if index == 0 {
                mine = tokens;
            } else if let Some(entry) = state.prefetched.get_mut(request.slot as usize) {
                *entry = Some((positions[index], request.anchor, tokens));
            }
        }
        Ok(mine)
    }

    /// A seat whose verify kept `kept` of the rows it ran from `first`: the context holds `first + kept`.
    pub fn dflash_commit(&mut self, slot: usize, first: usize, kept: usize) {
        if let Some(state) = self.dflash.as_mut()
            && let Some(held) = state.held.get_mut(slot)
            && held.is_some_and(|now| now >= first)
        {
            *held = Some(first + kept);
        }
    }

    /// Whether a drafter is attached.
    #[must_use]
    pub const fn has_drafter(&self) -> bool {
        self.dflash.is_some()
    }

    /// Whether the drafter can draft for `slot` now: its context reaches `positions`, where the seat stands.
    #[must_use]
    pub fn dflash_can_draft(&self, slot: usize, positions: usize) -> bool {
        self.dflash.as_ref().is_some_and(|state| {
            !state.let_go.get(slot).copied().unwrap_or(false)
                && state.held.get(slot).copied().flatten() == Some(positions)
                && (state.ring_of(slot).is_some() || state.rings.borrow().free_by_count())
        })
    }

    /// **Lets the context follow a pass that just ran**, from the rows it captured; a context that cannot (the pass
    /// was out of order, or a launch failed) is forgotten and the target is none the worse.
    pub(super) fn dflash_follow(&mut self, runs: &[ContextRun]) {
        if self.dflash.is_none() || runs.is_empty() {
            return;
        }
        if self.pass_over {
            self.dflash_pass_over(runs);
            return;
        }
        // a step of the plain pass of a group member captured nothing: the seats keep no context
        if !self.drafter_pass {
            if let Some(state) = self.dflash.as_mut() {
                for run in runs {
                    if let Some(held) = state.held.get_mut(run.slot) {
                        *held = None;
                    }
                }
            }
            return;
        }
        if self.follow(runs).is_err()
            && let Some(state) = self.dflash.as_mut()
        {
            for run in runs {
                if let Some(held) = state.held.get_mut(run.slot) {
                    *held = None;
                }
            }
        }
    }

    fn follow(&mut self, runs: &[ContextRun]) -> R<()> {
        let Self {
            dflash,
            stream,
            buffers,
            card,
            kernels,
            ..
        } = self;
        let state = dflash.as_mut().ok_or("no drafter")?;
        // No fixed cut on one card: the round gate decides by cost whether a round drafts. Only the developer
        // override cuts here; a seat past the ring pool keeps no context (the ring check below), the others' stay.
        // the ring reclaim's clock (ADR-0069 step 4b): a pass, and the seats it follows
        state
            .rings
            .get_mut()
            .appended(runs.iter().map(|run| run.slot));
        let total: usize = runs.iter().map(|run| run.count).sum();
        // The runs this pass extends, with their physical rows; the others leave their seat's context unknown.
        struct Placed {
            slot: usize,
            row: usize,
            count: usize,
            physical: usize,
        }
        let mut placed: Vec<Placed> = Vec::new();
        let mut slides: Vec<(usize, usize, usize)> = Vec::new();
        let busy: Vec<usize> = runs.iter().map(|run| run.slot).collect();
        for run in runs {
            let held = state.held.get(run.slot).copied().ok_or("slot")?;
            if run.first == 0 {
                state.held[run.slot] = Some(0);
                state.base[run.slot] = 0;
                if !state.acquire_ring(run.slot, true) {
                    state.take_idle_ring(run.slot, &busy);
                }
            } else if !held.is_some_and(|now| run.first <= now) {
                state.held[run.slot] = None;
                continue;
            }
            let end = run.first + run.count;
            if !state.acquire_ring(run.slot, true) {
                state.held[run.slot] = None;
                continue;
            }
            match state.place(run.slot, run.first, end) {
                Some(Placement {
                    physical, slide, ..
                }) => {
                    if let Some((shift, kept)) = slide {
                        slides.push((run.slot, shift, kept));
                    }
                    placed.push(Placed {
                        slot: run.slot,
                        row: run.row,
                        count: run.count,
                        physical,
                    });
                    state.held[run.slot] = Some(end);
                }
                None => state.held[run.slot] = None,
            }
        }
        if placed.is_empty() {
            return Ok(());
        }
        let kv = state.shape.kv_width();
        let stream: &Stream = stream;
        let ready: Vec<FollowItem> = placed
            .iter()
            .map(|item| FollowItem {
                slot: item.slot,
                row: item.row,
                count: item.count,
                physical: item.physical,
            })
            .collect();
        // **A decode pass may wait** (a row a seat, no sequence starting, no ring slide, one card): its projections are staged and applied with the next ones, so the
        // drafter's weights are read once for many steps. Anything else brings the rings current first, so the order of positions in a ring is kept.
        let defer = state.defer.get()
            && total == placed.len()
            && slides.is_empty()
            && runs.iter().all(|run| run.first != 0)
            && total <= DFLASH_STAGE_ROWS;
        if !defer || state.queue.borrow().rows + total > DFLASH_STAGE_ROWS {
            flush_queue(&*state, stream, kernels, card)?;
        }
        for &(slot, shift, kept) in &slides {
            if let Some(ring) = state.ring_of(slot) {
                for buffer in ring.keys.iter().chain(&ring.values) {
                    slide_ring(buffer, kv * 2, shift, kept)?;
                }
            }
        }
        if defer {
            return stage_follow(&*state, stream, &buffers.pos, total, &ready);
        }
        follow_launch(
            &*state,
            stream,
            kernels,
            (&state.capture, state.capture_rows, state.capture_from),
            &buffers.pos,
            total,
            &ready,
        )?;
        card.synchronize().map_err(fail)?;
        Ok(())
    }

    /// The rows of staged decode steps still waiting to be applied to the drafter's rings (zero when it is current).
    #[must_use]
    pub fn dflash_staged_rows(&self) -> usize {
        self.dflash
            .as_ref()
            .map_or(0, |state| state.queue.borrow().rows)
    }

    /// Whether decode passes stage their follow.
    #[must_use]
    pub fn dflash_follow_deferral(&self) -> bool {
        self.dflash.as_ref().is_some_and(|state| state.defer.get())
    }

    /// **Turns the follow staging on or off** (a check's switch; the staged steps are applied first).
    ///
    /// # Errors
    /// A driver refusal applying the staged steps.
    pub fn dflash_set_follow_deferral(&mut self, on: bool) -> R<()> {
        self.dflash_flush()?;
        if let Some(state) = self.dflash.as_ref() {
            state.defer.set(on);
        }
        Ok(())
    }

    /// Brings the drafter's rings current (see [`flush_queue`]).
    ///
    /// # Errors
    /// A driver refusal.
    pub fn dflash_flush(&self) -> R<()> {
        match self.dflash.as_ref() {
            Some(state) => flush_queue(state, &self.stream, &self.kernels, &self.card),
            None => Ok(()),
        }
    }

    /// **One draft pass over the requests**: each seat's block of the drafter's rows, the target's head over the first
    /// `want` proposal rows of each, and the selector's walk. The proposals are answered per request, in order. The
    /// seats' contexts do not change.
    ///
    /// # Errors
    /// No drafter, a request whose seat the drafter does not know (see [`Self::dflash_can_draft`]), more requests than
    /// [`DFLASH_MAX_REQUESTS`], a window that cannot hold the block, or a driver refusal.
    pub fn dflash_draft(&mut self, requests: &[DraftSeat], want: usize) -> R<Vec<Vec<u32>>> {
        // a seat the host's gate let go is answered nothing and drafted in no pass (ABI 86)
        let gone: Vec<bool> = requests
            .iter()
            .map(|request| self.dflash_let_go_marked(request.slot as usize))
            .collect();
        if gone.contains(&true) {
            let asked: Vec<DraftSeat> = requests
                .iter()
                .zip(&gone)
                .filter(|(_, gone)| !**gone)
                .map(|(request, _)| DraftSeat {
                    slot: request.slot,
                    anchor: request.anchor,
                })
                .collect();
            let mut drafted = if asked.is_empty() {
                Vec::new()
            } else {
                self.dflash_draft(&asked, want)?
            }
            .into_iter();
            return Ok(gone
                .iter()
                .map(|gone| {
                    if *gone {
                        Vec::new()
                    } else {
                        drafted.next().unwrap_or_default()
                    }
                })
                .collect());
        }
        let result = self
            .draft_stage(requests, want, false)
            .and_then(|drafted| match drafted {
                Drafted::Tokens(tokens) => Ok(tokens),
                Drafted::Raw(_) => Err(EngineError(
                    "a draft pass stopped before its selector".into(),
                )),
            });
        if result.is_err()
            && let Some(state) = self.dflash.as_mut()
        {
            for request in requests {
                if let Some(held) = state.held.get_mut(request.slot as usize) {
                    *held = None;
                }
            }
        }
        result
    }

    fn draft_stage(&mut self, requests: &[DraftSeat], want: usize, raw: bool) -> R<Drafted> {
        self.dflash_flush()?;
        let Self {
            dflash,
            stream,
            card,
            kernels,
            embedding,
            head,
            head_rows,
            buffers,
            exchange,
            ..
        } = self;
        let (embedding_table, head_table) = (&*embedding, &*head);
        if !matches!(
            head_table,
            super::Table::Bf16(_) | super::Table::Q6K(_) | super::Table::Fp8 { .. }
        ) || !matches!(
            embedding_table,
            super::Table::Bf16(_)
                | super::Table::Q4K(_)
                | super::Table::Q5K(_)
                | super::Table::Q6KRows(_)
        ) {
            return Err(EngineError(
                "the drafter reads the target's BF16 or K-quant embedding and a BF16, Q6_K or FP8 head"
                    .into(),
            ));
        }
        let state = dflash.as_mut().ok_or("no drafter")?;
        let shape = state.shape.clone();
        let block = shape.block_size;
        let want = want.clamp(1, block - 1);
        if requests.is_empty() || requests.len() > DFLASH_MAX_REQUESTS {
            return Err(EngineError("a draft pass of one to eight requests".into()));
        }
        let head_x = &buffers.head_x;
        let (d, kv, qw) = (shape.model_dim, shape.kv_width(), shape.query_width());
        let layers = shape.layers;
        let rows_total = requests.len() * block;
        let compact_rows = requests.len() * want;
        let mut positions = Vec::with_capacity(requests.len());
        let mut physicals = Vec::with_capacity(requests.len());
        let mut bases = Vec::with_capacity(requests.len());
        for request in requests {
            let slot = request.slot as usize;
            let position = state
                .held
                .get(slot)
                .copied()
                .flatten()
                .ok_or("the drafter does not know this seat's history")?;
            if request.anchor >= shape.vocabulary || position + block > state.table_positions {
                return Err(EngineError(
                    "a draft outside the vocabulary or the table".into(),
                ));
            }
            let placement = state
                .place(slot, position, position + block)
                .ok_or("the DFlash window cannot hold the block")?;
            if let Some((shift, kept)) = placement.slide
                && let Some(ring) = state.ring_of(slot)
            {
                for buffer in ring.keys.iter().chain(&ring.values) {
                    slide_ring(buffer, kv * 2, shift, kept)?;
                }
            }
            positions.push(position);
            physicals.push(placement.physical);
            bases.push(placement.base);
        }
        let work = &state.work;
        let ids: Vec<u8> = requests
            .iter()
            .flat_map(|request| {
                std::iter::once(request.anchor)
                    .chain(std::iter::repeat_n(shape.mask_token, block - 1))
                    .flat_map(u32::to_le_bytes)
            })
            .collect();
        work.ids.write(&ids).map_err(fail)?;
        let pos: Vec<u8> = positions
            .iter()
            .flat_map(|position| {
                (0..block).flat_map(move |offset| ((position + offset) as u32).to_le_bytes())
            })
            .collect();
        work.positions.write(&pos).map_err(fail)?;
        let stream: &Stream = stream;
        let rows = rows_total as u32;
        let hidden_width = self_hidden(&shape);
        // (a target's embedding kept in host memory is a table in mapped host pages: read where it lies, by token)
        let (source_rows, source_ids) = (
            match embedding_table {
                super::Table::Bf16(t)
                | super::Table::Q4K(t)
                | super::Table::Q5K(t)
                | super::Table::Q6KRows(t) => t,
                _ => {
                    return Err(EngineError(
                        "the drafter reads the target's embedding".into(),
                    ));
                }
            },
            &work.ids,
        );
        if matches!(embedding_table, super::Table::Bf16(_)) {
            let g = crate::emitter::kernels::embedding_gather::launch_config(rows, hidden_width)
                .ok_or("gather launch")?;
            kernels.gather.launch(
                g.grid,
                g.block,
                0,
                &[
                    Arg::Ptr(source_rows),
                    Arg::Ptr(source_ids),
                    Arg::Ptr(&work.hidden),
                    Arg::U32(hidden_width),
                    Arg::U32(shape.vocabulary),
                ],
                Some(stream),
            )?;
        } else {
            // a K-quant table: the block's rows through the gather of its own format, the ids as above
            let g = crate::emitter::kernels::kquant_gemm::gather_launch_config(rows, hidden_width)
                .map_err(|e| format!("{e:?}"))?;
            let kernel = match embedding_table {
                super::Table::Q4K(_) => &kernels.gather_q4k,
                super::Table::Q5K(_) => &kernels.gather_q5k,
                _ => &kernels.gather_q6k,
            };
            kernel.launch(
                g.grid,
                g.block,
                0,
                &[
                    Arg::Ptr(source_rows),
                    Arg::Ptr(source_ids),
                    Arg::Ptr(&work.hidden),
                    Arg::U32(hidden_width),
                    Arg::U32(shape.vocabulary),
                ],
                Some(stream),
            )?;
        }
        let rms = |input: &DeviceBuffer,
                   gain: &crate::driver::DeviceView<'_>,
                   out: &DeviceBuffer,
                   width: u32,
                   n: u32|
         -> R<()> {
            kernels.rms.launch(
                [n, 1, 1],
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(input),
                    Arg::View(gain),
                    Arg::Ptr(out),
                    Arg::U32(width),
                    f(shape.epsilon),
                ],
                Some(stream),
            )?;
            Ok(())
        };
        let add = |a: &DeviceBuffer, b: &DeviceBuffer, n: u32| -> R<()> {
            kernels.add.launch(
                [n.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &[Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(a), Arg::U32(n)],
                Some(stream),
            )?;
            Ok(())
        };
        let half = shape.head_dim as u32 / 2;
        let rotate = |buffer: &DeviceBuffer, heads: u32| -> R<()> {
            let r = crate::emitter::kernels::rotary::launch_config(rows, heads, half)
                .ok_or("rotary launch")?;
            kernels.rotary.launch(
                r.grid,
                r.block,
                0,
                &[
                    Arg::Ptr(buffer),
                    Arg::Ptr(&state.cos),
                    Arg::Ptr(&state.sin),
                    Arg::Ptr(&work.positions),
                    Arg::U32(heads),
                    Arg::U32(shape.head_dim as u32),
                    Arg::U32(half),
                    Arg::U32(rows),
                ],
                Some(stream),
            )?;
            Ok(())
        };
        // a share of a group's drafter holds a partial sum of the output and down products: the group's exchange adds
        // the ranks' partials by its rank tree (each in the group's exchange encoding), so every rank holds the sum
        let split = state.split;
        let mut sum_share = |partial: &DeviceBuffer| -> R<()> {
            if !split {
                return Ok(());
            }
            exchange
                .as_mut()
                .ok_or("a drafter share without the group's exchange")?
                .all_reduce(partial, rows * d as u32, Some(stream))
        };
        for layer in 0..layers {
            let pre_mixer = state.vector(DFlashVector::PreMixerNorm, layer)?;
            let mixer_pre = state.vector(DFlashVector::MixerPreConv, layer)?;
            let mixer_post = state.vector(DFlashVector::MixerPostConv, layer)?;
            let pre_mlp = state.vector(DFlashVector::PreMlpNorm, layer)?;
            let mlp_pre = state.vector(DFlashVector::MlpPreConv, layer)?;
            let mlp_post = state.vector(DFlashVector::MlpPostConv, layer)?;
            let query_norm = state.vector(DFlashVector::QueryNorm, layer)?;
            let key_norm = state.vector(DFlashVector::KeyNorm, layer)?;
            // the mixer: norm, convolution, attention, convolution, residual
            rms(&work.hidden, &pre_mixer, &work.normed, d as u32, rows)?;
            state.product(
                stream,
                DFlashMatrix::MixerConv,
                layer,
                Arg::Ptr(&work.normed),
                Arg::Ptr(&work.coef),
                rows,
            )?;
            state.conv(
                stream,
                &work.normed,
                &mixer_pre,
                &work.coef,
                &work.conv_out,
                rows,
                0,
            )?;
            state.product(
                stream,
                DFlashMatrix::Query,
                layer,
                Arg::Ptr(&work.conv_out),
                Arg::Ptr(&work.query),
                rows,
            )?;
            state.product(
                stream,
                DFlashMatrix::Key,
                layer,
                Arg::Ptr(&work.conv_out),
                Arg::Ptr(&work.key),
                rows,
            )?;
            state.product(
                stream,
                DFlashMatrix::Value,
                layer,
                Arg::Ptr(&work.conv_out),
                Arg::Ptr(&work.value),
                rows,
            )?;
            rms(
                &work.query,
                &query_norm,
                &work.query_normed,
                shape.head_dim as u32,
                rows * shape.heads as u32,
            )?;
            rms(
                &work.key,
                &key_norm,
                &work.key_normed,
                shape.head_dim as u32,
                rows * shape.kv_heads as u32,
            )?;
            rotate(&work.query_normed, shape.heads as u32)?;
            rotate(&work.key_normed, shape.kv_heads as u32)?;
            for (index, request) in requests.iter().enumerate() {
                let ring = state.ring_of(request.slot as usize).ok_or("ring")?;
                for (source, target) in [
                    (&work.key_normed, &ring.keys[layer]),
                    (&work.value, &ring.values[layer]),
                ] {
                    let from = source
                        .view(index * block * kv * 4, block * kv * 4)
                        .map_err(fail)?;
                    let c = dk::dflash_append_launch_config(block as u32, kv as u32)
                        .ok_or("append launch")?;
                    state.kernels.append.launch(
                        c.grid,
                        c.block,
                        0,
                        &[
                            Arg::View(&from),
                            Arg::Ptr(target),
                            Arg::U32(block as u32),
                            Arg::U32(kv as u32),
                            Arg::U32(physicals[index] as u32),
                        ],
                        Some(stream),
                    )?;
                }
            }
            for (index, request) in requests.iter().enumerate() {
                let ring = state.ring_of(request.slot as usize).ok_or("ring")?;
                let query = work
                    .query_normed
                    .view(index * block * qw * 4, block * qw * 4)
                    .map_err(fail)?;
                let attended = work
                    .attended
                    .view(index * block * qw * 4, block * qw * 4)
                    .map_err(fail)?;
                let c = dk::dflash_attention_launch_config(shape.heads as u32, block as u32);
                state.kernels.attention.launch(
                    c.grid,
                    c.block,
                    0,
                    &[
                        Arg::View(&query),
                        Arg::Ptr(&ring.keys[layer]),
                        Arg::Ptr(&ring.values[layer]),
                        Arg::View(&attended),
                        Arg::U32(shape.heads as u32),
                        Arg::U32(shape.kv_heads as u32),
                        Arg::U32(positions[index] as u32),
                        Arg::U32(block as u32),
                        Arg::U32(shape.radius as u32),
                        Arg::U32(bases[index] as u32),
                        Arg::U32((1.0 / (shape.head_dim as f32).sqrt()).to_bits()),
                    ],
                    Some(stream),
                )?;
            }
            state.product(
                stream,
                DFlashMatrix::Output,
                layer,
                Arg::Ptr(&work.attended),
                Arg::Ptr(&work.projected),
                rows,
            )?;
            sum_share(&work.projected)?;
            state.conv(
                stream,
                &work.projected,
                &mixer_post,
                &work.coef,
                &work.conv_out,
                rows,
                2,
            )?;
            add(&work.hidden, &work.conv_out, rows * d as u32)?;
            // the MLP: norm, convolution, gated product, convolution, residual
            rms(&work.hidden, &pre_mlp, &work.normed, d as u32, rows)?;
            state.product(
                stream,
                DFlashMatrix::MlpConv,
                layer,
                Arg::Ptr(&work.normed),
                Arg::Ptr(&work.coef),
                rows,
            )?;
            state.conv(
                stream,
                &work.normed,
                &mlp_pre,
                &work.coef,
                &work.conv_out,
                rows,
                0,
            )?;
            state.product(
                stream,
                DFlashMatrix::Gate,
                layer,
                Arg::Ptr(&work.conv_out),
                Arg::Ptr(&work.gate),
                rows,
            )?;
            state.product(
                stream,
                DFlashMatrix::Up,
                layer,
                Arg::Ptr(&work.conv_out),
                Arg::Ptr(&work.up),
                rows,
            )?;
            let n = rows * shape.hidden_dim as u32;
            kernels.silu.launch(
                [n.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(&work.gate),
                    Arg::Ptr(&work.up),
                    Arg::Ptr(&work.activated),
                    Arg::U32(n),
                ],
                Some(stream),
            )?;
            state.product(
                stream,
                DFlashMatrix::Down,
                layer,
                Arg::Ptr(&work.activated),
                Arg::Ptr(&work.projected),
                rows,
            )?;
            sum_share(&work.projected)?;
            state.conv(
                stream,
                &work.projected,
                &mlp_post,
                &work.coef,
                &work.conv_out,
                rows,
                2,
            )?;
            add(&work.hidden, &work.conv_out, rows * d as u32)?;
        }
        let output_norm = state.vector(DFlashVector::OutputNorm, 0)?;
        rms(&work.hidden, &output_norm, &work.normed, d as u32, rows)?;
        // the proposal rows of every block, together
        for index in 0..requests.len() {
            let from = work
                .normed
                .view((index * block + 1) * d * 4, want * d * 4)
                .map_err(fail)?;
            let to = work
                .compact
                .view(index * want * d * 4, want * d * 4)
                .map_err(fail)?;
            let words = (want * d) as u32;
            state.kernels.copy.launch(
                [words.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &[Arg::View(&from), Arg::View(&to), Arg::U32(words)],
                Some(stream),
            )?;
        }
        match head_table {
            super::Table::Bf16(head) => launch_head_product(
                kernels,
                stream,
                Arg::Ptr(head),
                (&work.compact, head_x, &work.logits),
                (d, *head_rows, compact_rows),
            )?,
            super::Table::Q6K(tiles) => launch_q6k_head_product(
                kernels,
                stream,
                tiles,
                (
                    &work.compact,
                    &buffers.kqx,
                    &buffers.kqd,
                    &buffers.kqa,
                    &work.logits,
                ),
                (d, *head_rows, compact_rows),
                super::target_of(card)?,
            )?,
            super::Table::Fp8 { codes, scales } => launch_fp8_head_product(
                {
                    let (quant, gemm) = kernels.fp8.as_ref().ok_or("no FP8 matrix unit")?;
                    (quant, gemm)
                },
                stream,
                (codes, scales),
                (&work.compact, &buffers.f8c, &buffers.f8s, &work.logits),
                (d, *head_rows, compact_rows),
            )?,
            _ => return Err(EngineError("the drafter reads the target's head".into())),
        }
        let selector = shape.selector.ok_or("selector")?;
        state.product(
            stream,
            DFlashMatrix::SelectorProjection,
            0,
            Arg::Ptr(&work.compact),
            Arg::Ptr(&work.selected),
            compact_rows as u32,
        )?;
        let launch =
            top_candidates::launch_config(compact_rows as u32).ok_or("top candidates launch")?;
        state.kernels.top.launch(
            launch.grid,
            launch.block,
            0,
            &[
                Arg::Ptr(&work.logits),
                Arg::Ptr(&work.top_indices),
                Arg::Ptr(&work.top_values),
                Arg::U32(*head_rows),
            ],
            Some(stream),
        )?;
        card.synchronize().map_err(fail)?;
        if split {
            // a share's sums are the group's only if no rank's exchange stopped
            exchange
                .as_ref()
                .ok_or("a drafter share without the group's exchange")?
                .check()?;
        }
        let mut selected = vec![0u8; compact_rows * selector.rank * 4];
        work.selected.read(&mut selected).map_err(fail)?;
        let mut index_bytes = vec![0u8; compact_rows * SELECTOR_TOP_K * 4];
        work.top_indices.read(&mut index_bytes).map_err(fail)?;
        let mut value_bytes = vec![0u8; compact_rows * SELECTOR_TOP_K * 4];
        work.top_values.read(&mut value_bytes).map_err(fail)?;
        let hidden = floats(&selected);
        let values = floats(&value_bytes);
        let indices: Vec<u32> = index_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        let anchors: Vec<u32> = requests.iter().map(|request| request.anchor).collect();
        if raw {
            return Ok(Drafted::Raw(RawDraft {
                anchors,
                want,
                hidden,
                indices,
                values,
                compact_rows,
            }));
        }
        let (predecessor, successor) = state.codebooks.as_ref().ok_or("codebooks")?;
        Ok(Drafted::Tokens(walk_paths(
            &anchors,
            want,
            selector.rank,
            (&indices, &values),
            &hidden,
            (predecessor, successor),
        )))
    }
}

/// What a draft pass answers: the proposals, or (for a tensor group, whose head is cut in row blocks over the cards)
/// the pass up to the candidates of the drafter's own card.
enum Drafted {
    Tokens(Vec<Vec<u32>>),
    Raw(RawDraft),
}

/// **A draft pass stopped before the candidate selector** (a card of a tensor group): the selector's hidden rows and
/// the candidates of the head rows this card holds (indices from its first head row) for the pass's proposal rows.
pub(crate) struct RawDraft {
    anchors: Vec<u32>,
    want: usize,
    hidden: Vec<f32>,
    indices: Vec<u32>,
    values: Vec<f32>,
    compact_rows: usize,
}

impl RawDraft {
    /// The proposal rows of the pass.
    #[must_use]
    pub(crate) fn rows(&self) -> usize {
        self.compact_rows
    }

    /// This card's candidates: indices from its first head row, and values; `SELECTOR_TOP_K` a row.
    #[must_use]
    pub(crate) fn candidates(&self) -> (&[u32], &[f32]) {
        (&self.indices, &self.values)
    }
}

/// **The merge of per-card candidates into the row's sixteen** (one row): every card's `SELECTOR_TOP_K`
/// `(index, value)` offers, indices already counted from the first head row, taken in the order the one-card pick
/// answers: the larger value first, the lower index among equals, an unfilled slot (negative infinity, a NaN) never
/// chosen, and a slot nothing fills answers index 0 and negative infinity.
#[must_use]
pub fn merge_candidates(offers: &[(u32, f32)]) -> [(u32, f32); SELECTOR_TOP_K] {
    let mut chosen: Vec<(u32, f32)> = offers
        .iter()
        .copied()
        .filter(|(_, value)| !value.is_nan() && *value > f32::NEG_INFINITY)
        .collect();
    chosen.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    let mut row = [(0u32, f32::NEG_INFINITY); SELECTOR_TOP_K];
    for (slot, offer) in row.iter_mut().zip(chosen) {
        *slot = offer;
    }
    row
}

/// One entry of a follow: the seat's rows `row ..` of the captured pass (or of the staging buffer), how many, and the physical position of its ring
/// they are appended at.
#[derive(Clone, Copy, Debug)]
struct FollowItem {
    slot: usize,
    row: usize,
    count: usize,
    physical: usize,
}

/// The follow decode passes whose projections wait: the staged captured rows, the positions of the rows and the entries that append them, brought current by
/// [`flush_queue`] (see [`stage_follow`]).
#[derive(Default)]
struct FollowQueue {
    rows: usize,
    items: Vec<FollowItem>,
}

/// **The projections and appends of a follow**: the target's captured residual rows (`total` rows of each captured layer from its row `capture_from` on, `capture_stride` rows apart) through
/// the drafter's context projection, norm and per-layer keys and values, appended to the rings the `placed` entries name. `positions` holds the rows' positions.
/// Launches only (the item table is written first); the caller waits.
#[allow(clippy::too_many_arguments)]
fn follow_launch(
    state: &DraftState,
    stream: &Stream,
    kernels: &super::Kernels,
    (capture, capture_stride, capture_from): (&DeviceBuffer, usize, usize),
    positions: &DeviceBuffer,
    total: usize,
    placed: &[FollowItem],
) -> R<()> {
    let shape = state.shape.clone();
    let (d, kv) = (shape.model_dim, shape.kv_width());
    let layers = shape.layers;
    // the item table of the appends: for every layer, keys then values, every placed seat (its ring's address, the first source
    // row, the rows, the physical position): one write, and one launch a layer and kind afterwards
    let mut table: Vec<u8> = Vec::with_capacity(layers * 2 * placed.len() * 32);
    for layer in 0..layers {
        for kind in 0..2 {
            for item in placed {
                let ring = state.ring_of(item.slot).ok_or("ring")?;
                let target = if kind == 0 {
                    &ring.keys[layer]
                } else {
                    &ring.values[layer]
                };
                let address = target.address();
                for word in [
                    address as u32,
                    (address >> 32) as u32,
                    item.row as u32,
                    item.count as u32,
                    item.physical as u32,
                    0,
                    0,
                    0,
                ] {
                    table.extend_from_slice(&word.to_le_bytes());
                }
            }
        }
    }
    if table.len() > APPEND_ITEMS_BYTES {
        return Err(EngineError(
            "a follow with more appends than the item table holds".into(),
        ));
    }
    let items = &state.append_items;
    items
        .view(0, table.len())
        .map_err(fail)?
        .write(&table)
        .map_err(fail)?;
    let rows = total as u32;
    let work = &state.work;
    let add = |a: &DeviceBuffer, b: &DeviceBuffer, n: u32| -> R<()> {
        kernels.add.launch(
            [n.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &[Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(a), Arg::U32(n)],
            Some(stream),
        )?;
        Ok(())
    };
    for index in 0..shape.target_layers.len() {
        let target = if index == 0 { &work.acc } else { &work.part };
        // the staged steps' rows in one product: a row's product does not depend on the rows beside it, so it equals the
        // product of its own step
        let input = capture
            .view(
                (index * capture_stride + capture_from) * d * 4,
                total * d * 4,
            )
            .map_err(fail)?;
        state.product(
            stream,
            DFlashMatrix::Context,
            index,
            Arg::View(&input),
            Arg::Ptr(target),
            rows,
        )?;
        if index > 0 {
            add(&work.acc, &work.part, rows * d as u32)?;
        }
    }
    let rms = |input: &DeviceBuffer,
               gain: &crate::driver::DeviceView<'_>,
               out: &DeviceBuffer,
               width: u32,
               n: u32|
     -> R<()> {
        kernels.rms.launch(
            [n, 1, 1],
            [256, 1, 1],
            0,
            &[
                Arg::Ptr(input),
                Arg::View(gain),
                Arg::Ptr(out),
                Arg::U32(width),
                f(shape.epsilon),
            ],
            Some(stream),
        )?;
        Ok(())
    };
    let context_norm = state.vector(DFlashVector::ContextNorm, 0)?;
    rms(&work.acc, &context_norm, &work.normed, d as u32, rows)?;
    let half = shape.head_dim as u32 / 2;
    for layer in 0..layers {
        for (kind, target) in [
            (DFlashMatrix::ContextKey, &work.key),
            (DFlashMatrix::ContextValue, &work.value),
        ] {
            state.product(
                stream,
                kind,
                layer,
                Arg::Ptr(&work.normed),
                Arg::Ptr(target),
                rows,
            )?;
        }
        let key_norm = state.vector(DFlashVector::KeyNorm, layer)?;
        rms(
            &work.key,
            &key_norm,
            &work.key_normed,
            shape.head_dim as u32,
            rows * shape.kv_heads as u32,
        )?;
        let r = crate::emitter::kernels::rotary::launch_config(rows, shape.kv_heads as u32, half)
            .ok_or("rotary launch")?;
        kernels.rotary.launch(
            r.grid,
            r.block,
            0,
            &[
                Arg::Ptr(&work.key_normed),
                Arg::Ptr(&state.cos),
                Arg::Ptr(&state.sin),
                Arg::Ptr(positions),
                Arg::U32(shape.kv_heads as u32),
                Arg::U32(shape.head_dim as u32),
                Arg::U32(half),
                Arg::U32(rows),
            ],
            Some(stream),
        )?;
        // every placed seat's rows of this layer's keys, then of its values, in one launch each
        let most = placed.iter().map(|item| item.count).max().unwrap_or(0) as u32;
        let c = dk::dflash_append_launch_config(most, kv as u32).ok_or("append launch")?;
        for (kind, source) in [(0_usize, &work.key_normed), (1, &work.value)] {
            state.kernels.append_many.launch(
                [c.grid[0], placed.len() as u32, 1],
                c.block,
                0,
                &[
                    Arg::Ptr(source),
                    Arg::Ptr(&items),
                    Arg::U32(kv as u32),
                    Arg::U32(((layer * 2 + kind) * placed.len()) as u32),
                ],
                Some(stream),
            )?;
        }
    }
    Ok(())
}

/// **Stages a decode pass's follow**: copies the pass's captured rows of each target layer and its rows' positions behind the rows already waiting, and queues the
/// entries that append them. The drafter's weights are read once by [`flush_queue`] for every step staged since, not once a step.
fn stage_follow(
    state: &DraftState,
    stream: &Stream,
    positions: &DeviceBuffer,
    total: usize,
    items: &[FollowItem],
) -> R<()> {
    let d = state.shape.model_dim;
    let mut queue = state.queue.borrow_mut();
    let at = queue.rows;
    let copy = |from: &crate::driver::DeviceView<'_>,
                to: &crate::driver::DeviceView<'_>,
                words: usize|
     -> R<()> {
        state.kernels.copy.launch(
            [(words as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &[Arg::View(from), Arg::View(to), Arg::U32(words as u32)],
            Some(stream),
        )?;
        Ok(())
    };
    for index in 0..state.shape.target_layers.len() {
        let from = state
            .capture
            .view(
                (index * state.capture_rows + state.capture_from) * d * 4,
                total * d * 4,
            )
            .map_err(fail)?;
        let to = state
            .staged
            .view((index * DFLASH_STAGE_ROWS + at) * d * 4, total * d * 4)
            .map_err(fail)?;
        copy(&from, &to, total * d)?;
    }
    let from = positions.view(0, total * 4).map_err(fail)?;
    let to = state.staged_pos.view(at * 4, total * 4).map_err(fail)?;
    copy(&from, &to, total)?;
    for item in items {
        queue.items.push(FollowItem {
            row: at + item.row,
            ..*item
        });
    }
    queue.rows += total;
    Ok(())
}

/// **Brings the rings current**: the staged steps' projections run once over every staged row, the entries append them in order, and the queue is empty. Called before
/// anything reads or moves a ring (a draft pass, a context export or import, a ring slide), before a pass that is not a one-row decode and when the staging buffer is full.
fn flush_queue(
    state: &DraftState,
    stream: &Stream,
    kernels: &super::Kernels,
    card: &crate::driver::Card,
) -> R<()> {
    let (rows, items) = {
        let mut queue = state.queue.borrow_mut();
        (
            std::mem::take(&mut queue.rows),
            std::mem::take(&mut queue.items),
        )
    };
    if rows == 0 || items.is_empty() {
        return Ok(());
    }
    follow_launch(
        state,
        stream,
        kernels,
        (&state.staged, DFLASH_STAGE_ROWS, 0),
        &state.staged_pos,
        rows,
        &items,
    )?;
    card.synchronize().map_err(fail)
}

/// The rows the follow staging holds per captured layer (steps of 8 seats for 32 rounds, or 256 steps of one):
const DFLASH_STAGE_ROWS: usize = 256;

/// **The device bytes an attached drafter holds** for a pool of `rings` rings and passes of `rows` rows: its image's
/// card part, the capture of the target's residual rows, the work buffers of the follow and draft passes, the rotary
/// tables and the pool's rings ([`dflash_ring_bytes`] each, made at attach beside a pool of seats;
/// [`dflash_pool_rings`] names how many; under the one byte budget [`dflash_fixed_device_bytes`] is the charge). The
/// sealed image the load reads out of its arena is given back once the attach wrote it to the card, so it is counted
/// nowhere a second time, on a card that shares the host's memory or not. Each allocation is priced at the granule of
/// the card it is asked for: 64 KiB on an `integrated` card (the GB10), 2 MiB on a discrete one.
#[must_use]
pub fn dflash_device_bytes(
    shape: &DFlashShape,
    rings: usize,
    rows: usize,
    window: u64,
    integrated: bool,
) -> u64 {
    body_bytes(
        shape,
        rings,
        rows,
        u64::from(shape.vocabulary),
        window,
        integrated,
    )
}

/// **The device bytes a shared causal DFlash 2 drafter takes on the card** (RadixArk's Qwen4 35B-A3B drafter beside the
/// `Stream` engine, TF-P02-140; the shared plan's shape, `tenta_pool_runtime::draft_contexts::shared_drafter_shape`): what
/// the stream program's drafter allocates (`stream::dflash`: the shared drafter's own buffers for its widest pass over
/// `seats` seats and the served `window`, its contexts only where `contexts_in_p` is not, since under the one byte budget
/// every extent of them is a record of the card's `P`; the image's card part; the head's activations of its proposal
/// rows), each priced at the card's granule. `rows` is the engine's pass floor. `None` for a shape whose layout the image
/// refuses.
#[must_use]
pub fn shared_dflash_device_bytes(
    shape: &DFlashShape,
    (seats, rows, window): (usize, usize, usize),
    integrated: bool,
    contexts_in_p: bool,
) -> Option<u64> {
    crate::stream::dflash::stream_drafter_device_bytes(
        shape,
        (seats, rows, window),
        integrated,
        contexts_in_p,
    )
}

/// **The bytes of one seat's ring a shared DFlash 2 drafter whose every layer slides maps as a record of `P`** (every
/// layer's keys and values over one ring, `tenta_pool_runtime::draft_contexts::ring_bytes`: such a drafter keeps a ring a
/// seat, `ring_count`), in whole map granules of `granule`; `None` for a shape with a full layer.
#[must_use]
pub fn shared_dflash_seat_record_bytes(shape: &DFlashShape, granule: u64) -> Option<u64> {
    tenta_pool_runtime::draft_contexts::shared_drafter_seat_record_bytes(
        shape,
        usize::try_from(granule).unwrap_or(usize::MAX),
    )
}

/// **The device bytes an attached drafter holds under the one byte budget** (ABI 50, `POOL_ONE_BUDGET`): its fixed part,
/// every buffer [`dflash_device_bytes`] counts but the rings, which are records of the card's `P` mapped while seats hold
/// them ([`dflash_ring_record_bytes`] each), so the host charges this and `P` is larger by the rings. The same at every
/// seat count. Priced at the `integrated` card's granule or the discrete one's, as [`dflash_device_bytes`].
#[must_use]
pub fn dflash_fixed_device_bytes(
    shape: &DFlashShape,
    rows: usize,
    window: u64,
    integrated: bool,
) -> u64 {
    dflash_device_bytes(shape, 0, rows, window, integrated)
}

/// **What an attach of a drafter share asks the card**, read off the engine ([`dflash_replacement_admitted`]).
#[derive(Clone, Copy, Debug)]
struct ReplacementSizing {
    /// Under the one byte budget the rings are records of `P`, not allocated at the attach.
    one_budget: bool,
    seats: usize,
    rows: usize,
    /// The head rows the candidate logits cover (the vocabulary on a card alone, a rank's block in a group).
    logit_columns: u64,
    window: u64,
    integrated: bool,
}

/// **A replacement of the drafter admitted against `room` before any effect** (the coordinator's ruling of 2026-12-19):
/// the new share's attach is built beside the old drafter, so its bytes as the attach allocates them ([`body_bytes`]:
/// the fixed part, and the pool's rings beside a pool of seats) must fit what the card and its budget leave beside the
/// old one (`crate::dense::replacement_fits`, the layered drafters' rule); else it is refused by name.
///
/// # Errors
/// A replacement whose new drafter does not fit beside the old one.
fn dflash_replacement_admitted(shape: &DFlashShape, sizing: ReplacementSizing, room: u64) -> R<()> {
    let rings = if sizing.one_budget {
        0
    } else {
        dflash_pool_rings(sizing.seats)
    };
    let new_bytes = body_bytes(
        shape,
        rings,
        sizing.rows,
        sizing.logit_columns,
        sizing.window,
        sizing.integrated,
    );
    crate::dense::replacement_fits(true, new_bytes, room)
}

/// [`dflash_device_bytes`] for a body whose candidate logits cover `logit_columns` head rows (the vocabulary on one
/// card, the rank's own block on a rank of a tensor group). No decode graph: on a card alone the drafter's pass records
/// its widths in the target's one graph set, which the target's working set prices (`EngineShape::graph_bytes`); a
/// rank of a group adds its own set ([`pass_graph_bytes`]).
fn body_bytes(
    shape: &DFlashShape,
    rings: usize,
    rows: usize,
    logit_columns: u64,
    window: u64,
    integrated: bool,
) -> u64 {
    super::held_bytes(attach_sizes(shape, rows, logit_columns, window), integrated)
        + rings as u64 * dflash_ring_bytes(shape)
}

/// **The row of the capture that a prompt call cut at its layers' ends starts at**: past the rows of any pass that runs
/// between two of its segments, each of which has a row of logits.
pub(super) const CUT_CAPTURE_FROM: usize = super::PASS_LOGIT_ROWS;

/// The rows the capture holds of each target layer beside a target stepping `rows` rows.
const fn capture_rows(rows: usize) -> usize {
    rows + CUT_CAPTURE_FROM
}

/// **Every buffer an attach of a drafter of `shape` allocates**, as it asks them, beside a target stepping `rows` rows over
/// a served `window` (each seat's row of blocks one past it): the image's card part, the work buffers of the follow and
/// draft passes, the rotary tables over the row's positions, the follow's item table and staging, the capture of the
/// target's residual rows and the chosen candidates of a pass's logit rows; candidate logits over `logit_columns` head
/// rows. The kernel modules take no card memory past the context (the memory audit's reading).
fn attach_sizes(shape: &DFlashShape, rows: usize, logit_columns: u64, window: u64) -> Vec<u64> {
    let Ok(layout) = DFlashLayout::of(shape) else {
        return Vec::new();
    };
    let floats = |elements: usize| elements as u64 * 4;
    let (d, kv, qw, hidden, conv_rows) = (
        shape.model_dim,
        shape.kv_width(),
        shape.query_width(),
        shape.hidden_dim,
        shape.conv_rows(),
    );
    let draft = DFLASH_MAX_REQUESTS * shape.block_size;
    let compact = DFLASH_MAX_REQUESTS * shape.block_size.saturating_sub(1);
    let rank = shape.selector.map_or(0, |selector| selector.rank);
    let wide = rows.max(draft);
    let positions = (window.div_ceil(u64::from(super::CUDA_POOL_BLOCK_POSITIONS)) + 1)
        * u64::from(super::CUDA_POOL_BLOCK_POSITIONS);
    let table = positions * (shape.head_dim as u64 / 2) * 4;
    let layers = shape.target_layers.len();
    vec![
        layout.device_bytes() as u64,
        floats(rows * d),
        floats(rows * d),
        floats(wide * d),
        floats(wide * kv),
        floats(wide * kv),
        floats(wide * kv),
        floats(draft),
        floats(draft),
        floats(draft * d),
        floats(draft * conv_rows),
        floats(draft * d),
        floats(draft * qw),
        floats(draft * qw),
        floats(draft * qw),
        floats(draft * d),
        floats(draft * hidden),
        floats(draft * hidden),
        floats(draft * hidden),
        floats(compact * d),
        compact as u64 * logit_columns * 4,
        floats(compact * rank),
        floats(compact * SELECTOR_TOP_K),
        floats(compact * SELECTOR_TOP_K),
        crate::half_products::half_rows_bytes(half_elements(shape, rows), 1) as u64,
        table,
        table,
        APPEND_ITEMS_BYTES as u64,
        floats(layers * DFLASH_STAGE_ROWS * d),
        floats(DFLASH_STAGE_ROWS),
        floats(layers * capture_rows(rows) * d),
        floats(rows.min(super::PASS_LOGIT_ROWS)),
    ]
}

/// The layers of the target the pinned drafter is cut for (Qwen 3.8 27B: 64 layers, every fourth full attention), which
/// the decode graphs of the drafter's pass are charged by: the drafter's shape does not carry its target's layer kinds.
const PINNED_TARGET_LINEAR_LAYERS: usize = 48;
const PINNED_TARGET_ATTENTION_LAYERS: usize = 16;

/// **The card memory of the drafter's pass's decode graphs on a rank of a group of `ranks`**: the rank keeps them apart
/// from its plain pass's (a rank switches between the two passes, and a width's graph differs between them), recorded
/// at each width's first use, at most [`dflash_follow_seats`] of them (the group runs the drafter's pass only while
/// that many requests or fewer are live, so those are its widths; a width past them drops the least recently replayed),
/// each charged at the drafter's pass's nodes ([`super::graph_bytes_of_nodes`] of
/// [`super::drafter_pass_graph_nodes`]). None on a card alone, whose drafter's pass records its widths in the target's one
/// graph set ([`body_bytes`]), and none with graphs off. The kernel modules the drafter loads are within the 64 MiB slack
/// of the body.
#[must_use]
pub fn pass_graph_bytes(ranks: usize) -> u64 {
    if ranks < 2 || super::graph_budget_counts(ranks) == 0 {
        return 0;
    }
    dflash_follow_seats() as u64
        * super::graph_bytes_of_nodes(super::drafter_pass_graph_nodes(
            PINNED_TARGET_LINEAR_LAYERS,
            PINNED_TARGET_ATTENTION_LAYERS,
            ranks,
        ))
}

/// **The device bytes the drafter holds on each rank of a tensor group of `ranks` cards** (each rank its share,
/// [`DrafterShare`]), in rank order; `None` for a group the drafter or the head cannot be cut for.
///
/// A rank holds what one card holds of a drafter of its share's shape: its share of the image, its rings of its own key
/// heads, the capture and the work buffers of its widths, and the decode graphs of the drafter's pass; its candidate
/// logits cover its own block of the head rows (`row_tile_shares`, the rule the group cuts the head by), not the
/// vocabulary. The selector's codebooks are host memory of the rank that walks the paths ([`dflash_host_bytes`]).
#[must_use]
pub fn dflash_group_device_bytes(
    shape: &DFlashShape,
    rings: usize,
    rows: usize,
    ranks: usize,
    window: u64,
) -> Option<Vec<u64>> {
    if ranks < 2 {
        return None;
    }
    let blocks = tenta_tensor_parallel::partition::row_tile_shares(
        shape.vocabulary as usize,
        crate::tp::ROW_TILE,
        ranks,
    )
    .ok()?;
    blocks
        .iter()
        .enumerate()
        .map(|(rank, block)| {
            let share = DrafterShare::of(shape, rank, ranks)?;
            Some(
                // a tensor group's ranks are discrete cards (no group runs on an integrated one)
                body_bytes(
                    share.shape(),
                    rings,
                    rows,
                    block.len() as u64,
                    window,
                    false,
                ) + pass_graph_bytes(ranks),
            )
        })
        .collect()
}

/// **The bytes of a DFlash drafter's sealed image** (`DFlashLayout::total_bytes`): what its load reads out of its arena
/// into host memory at the seal and holds until the attach has written it to the card, so for that time (the target's
/// whole load) it stands beside everything the attach allocates ([`dflash_device_bytes`]): the load's peak past the
/// drafter's steady charge, on a card that shares the host's memory the card's own. Zero for a shape with no layout.
#[must_use]
pub fn dflash_sealed_image_bytes(shape: &DFlashShape) -> u64 {
    DFlashLayout::of(shape).map_or(0, |layout| layout.total_bytes() as u64)
}

/// **The host bytes a DFlash drafter holds while it serves**: the engine's copies of its two selector codebooks, on any
/// card. The sealed image its load reads out of the arena is given back once the attach wrote it to the card, so no
/// copy of it is held beside the card's.
#[must_use]
pub fn dflash_host_bytes(shape: &DFlashShape) -> u64 {
    // the engine keeps its own copies of the two selector codebooks (BF16 `[vocabulary, rank]` each) while the
    // drafter is attached
    shape.selector.map_or(0, |selector| {
        4 * u64::from(shape.vocabulary) * selector.rank as u64
    })
}

fn self_hidden(shape: &DFlashShape) -> u32 {
    shape.model_dim as u32
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A seat the host's gate let go is drafted on no road until its next request** (ABI 86's `let_go_drafting`, the
    /// review of 736e5e318, [`Engine::dflash_let_go`]): seat 0, drafting with a draft made ahead for it, is let go; its
    /// ring goes back and its draft made ahead and drafting mark with it, it cannot draft, its own ask (one seat's, a group
    /// rank's raw ask, a pass that names it) drafts nothing and takes no ring, seat 1's ask drafts its own and makes none
    /// ahead for it, and a step of it is followed by nothing; taken in at its next request and run from position zero, it
    /// drafts again.
    ///
    /// **Mutation caught:** a let-go that leaves `dflash_can_draft` true or lets an ask take a ring (seat 0 drafts), or a
    /// take-in that keeps the mark (its next request drafts nothing).
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file and its DFlash 2 drafter"]
    fn a_seat_let_go_is_drafted_on_no_road_until_its_next_request() {
        use crate::driver::Driver;
        use crate::engine::{EngineLimits, GgufSource, StepRow};
        let path = tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf");
        let image = {
            let dir = std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                .join(".cache/tentaforge/drafters/incoai-qwen3.8-27b-dflash2-fp8");
            let config = std::fs::read(dir.join("config.json")).expect("the drafter's config");
            let weights =
                std::fs::read(dir.join("model.safetensors")).expect("the drafter's weights");
            tenta_serving::dflash::DFlashImage::convert_dflash2(&config, &weights, 16)
                .expect("the drafter converts")
        };
        let card = Driver::load()
            .expect("libcuda loads")
            .open(0)
            .expect("card 0");
        let argmax = |row: &[f32]| -> u32 {
            let mut best = 0;
            for (index, value) in row.iter().enumerate() {
                if *value > row[best] {
                    best = index;
                }
            }
            best as u32
        };
        let blocks = 40_usize;
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 2 * blocks,
            max_blocks: blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut file = crate::loader::GgufFile::open(path).expect("the model file");
        let shape = Engine::shape_of(&file).expect("a hybrid shape");
        let mut engine = Engine::from_source_in_kv_budget(
            &card,
            &shape,
            &mut GgufSource(&mut file),
            limits,
            None,
            crate::emitter::kernels::recurrence::StateFormat::F32,
            false,
            false,
        )
        .expect("the engine");
        for slot in 0..2 {
            let row: Vec<u32> = (0..blocks as u32)
                .map(|b| slot as u32 * blocks as u32 + b)
                .collect();
            engine.set_table_row(slot, &row).expect("a table row");
        }
        engine
            .attach_dflash(&image.shape, &image.bytes)
            .expect("the drafter attaches");
        // a prompt of 300 tokens for `seat` from position zero: where it stands and its next anchor
        let feed = |engine: &mut Engine, seat: u32| -> (usize, u32) {
            let prompt: Vec<u32> = (0..300_u32)
                .map(|n| 1000 + (n * 131 + 17 + seat * 7) % 4000)
                .collect();
            let (mut position, mut last) = (0, 0);
            for chunk in prompt.chunks(256) {
                let rows: Vec<StepRow> = chunk
                    .iter()
                    .enumerate()
                    .map(|(i, token)| StepRow {
                        slot: seat,
                        token: *token,
                        position: (position + i) as u32,
                    })
                    .collect();
                engine.step(&rows, rows.len()).expect("a prompt chunk");
                position += chunk.len();
                last = chunk.len() - 1;
            }
            (
                position,
                argmax(&engine.logits(last).expect("the prompt's row")),
            )
        };
        let (p0, a0) = feed(&mut engine, 0);
        let (p1, a1) = feed(&mut engine, 1);
        let held = [p0, p1];
        assert!(engine.dflash_can_draft(0, p0), "seat 0 is followed");
        assert!(
            !engine
                .dflash_draft_one(0, a0, 7, &held)
                .expect("seat 0's draft")
                .is_empty(),
            "seat 0 drafts before its let-go"
        );
        // a draft made ahead for seat 0, as another seat's ask makes one, and its drafting mark
        {
            let state = engine.dflash.as_mut().expect("a drafter");
            state.prefetched[0] = Some((p0, a0, vec![1; 7]));
            state.drafting[0] = true;
        }
        engine.dflash_let_go(0);
        {
            let state = engine.dflash.as_ref().expect("a drafter");
            assert!(
                state.prefetched[0].is_none(),
                "its draft made ahead is gone"
            );
            assert!(
                !state.drafting[0],
                "no other seat's pass takes it in by its mark"
            );
        }
        assert!(!engine.dflash_ring_held(0), "its ring went back");
        assert!(!engine.dflash_can_draft(0, p0), "it cannot draft");
        assert!(
            engine
                .dflash_draft_one(0, a0, 7, &held)
                .expect("its ask")
                .is_empty(),
            "its own ask drafts nothing"
        );
        assert!(
            engine
                .dflash_draft_raw(0, a0, 7)
                .expect("its raw ask")
                .is_none(),
            "nor a group rank's raw ask"
        );
        assert!(
            engine
                .dflash_draft(
                    &[DraftSeat {
                        slot: 0,
                        anchor: a0
                    }],
                    7
                )
                .expect("a pass")
                .remove(0)
                .is_empty(),
            "nor a pass that names it"
        );
        assert!(!engine.dflash_ring_held(0), "no ask took it a ring");
        assert!(
            !engine
                .dflash_draft_one(1, a1, 7, &held)
                .expect("seat 1's draft")
                .is_empty(),
            "seat 1 drafts its own"
        );
        assert!(
            engine.dflash.as_ref().expect("a drafter").prefetched[0].is_none(),
            "seat 1's pass drafted nothing ahead for seat 0"
        );
        // a step of seat 0 is followed by nothing
        engine
            .step(
                &[StepRow {
                    slot: 0,
                    token: a0,
                    position: p0 as u32,
                }],
                1,
            )
            .expect("seat 0's step");
        assert!(!engine.dflash_can_draft(0, p0 + 1));
        assert!(!engine.dflash_ring_held(0), "its step took no ring");
        // its next request: taken in at its first promise, then a run from position zero
        engine.dflash_take_in(0);
        let (q0, b0) = feed(&mut engine, 0);
        assert!(
            engine.dflash_can_draft(0, q0),
            "its next request is followed"
        );
        assert!(
            !engine
                .dflash_draft_one(0, b0, 7, &[q0, p1])
                .expect("its next draft")
                .is_empty(),
            "and drafts"
        );
    }

    /// **A ring's room is the rings' bytes beside the account's hold and the slack, and nothing where no ring needs bytes**
    /// (`ring_room_asked`, what [`Engine::dflash_ring_room_wanted`] answers the host's room road): a take that reuses a
    /// spare or finds the pool dry asks nothing, however large the hold; otherwise the three add, saturating.
    /// **Mutation caught:** ask the hold or the slack with no ring wanted, or drop either beside one.
    #[test]
    fn a_rings_room_is_the_rings_bytes_beside_the_hold_and_the_slack() {
        assert_eq!(ring_room_asked(0, 1 << 30, 4096), 0, "no ring, no room");
        assert_eq!(ring_room_asked(80 << 20, 0, 0), 80 << 20);
        assert_eq!(
            ring_room_asked(2 * (80 << 20), 3 << 20, 2 << 20),
            2 * (80 << 20) + (3 << 20) + (2 << 20)
        );
        assert_eq!(ring_room_asked(u64::MAX, 1, 1), u64::MAX, "saturating");
    }

    /// **A row's candidates do not depend on the other rows** (the drafter's FP8 head product): the logits of
    /// 120 proposal rows (a zero row among them) as one product, every row alone, and packs of 1 to 9 rows at shifted
    /// positions are the same bytes.
    #[test]
    #[ignore = "opens card 0"]
    fn the_fp8_head_product_gives_a_row_the_same_bits_alone_and_in_any_pack() {
        use crate::driver::Driver;
        use crate::emitter::kernels::q8_gemm;
        use crate::kernel::Target;
        let driver = Driver::load().expect("libcuda loads");
        let card = driver.open(0).expect("open");
        if card.info().compute_capability.0 < 8 {
            return;
        }
        let target = if card.info().compute_capability.0 == 12 {
            Target::Sm121a
        } else {
            Target::Sm89
        };
        let load = |kernel: crate::emitter::PtxKernel| {
            let module = card.load_ptx(kernel.image.text()).expect("loads");
            let function = module.function(&kernel.descriptor.name).expect("function");
            (module, function)
        };
        let (_qm, quant) = load(q8_gemm::fp8_quantize_f32(target).expect("quantiser"));
        let (_gm, gemm) = load(
            q8_gemm::fp8_gemm_tiled_stages(target, q8_gemm::FP8_TILED_STAGES).expect("product"),
        );
        let stream = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("stream");
        let (d, head_rows, rows) = (5120usize, 4096u32, 120usize);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let codes: Vec<u8> = (0..head_rows as usize * d)
            .map(|_| {
                let c = (next() >> 40) as u8;
                if c & 0x7f == 0x7f { c & 0xc0 } else { c }
            })
            .collect();
        let tiles = card.alloc(codes.len()).expect("codes");
        tiles
            .write(&q8_gemm::q8_tile_major_repack(
                &codes,
                head_rows as usize,
                d,
            ))
            .expect("write codes");
        let scale_bytes: Vec<u8> = (0..head_rows)
            .flat_map(|_| (0.001 + (next() % 1000) as f32 * 1e-5).to_le_bytes())
            .collect();
        let scales = card.alloc(scale_bytes.len()).expect("scales");
        scales.write(&scale_bytes).expect("write scales");
        let mut x: Vec<f32> = (0..rows * d)
            .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0)
            .collect();
        x.iter_mut().skip(7 * d).take(d).for_each(|v| *v = 0.0);
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let compact = card.alloc(x_bytes.len()).expect("compact");
        compact.write(&x_bytes).expect("write rows");
        let (f8c, f8s) = (
            card.alloc(rows * d).expect("codes"),
            card.alloc(rows * 4).expect("scales"),
        );
        let product = |first: usize, count: usize| -> Vec<u8> {
            let rows_view = compact
                .alias(first * d * 4, count * d * 4)
                .expect("row view");
            let out = card.alloc(count * head_rows as usize * 4).expect("logits");
            out.fill(0xee).expect("fill");
            launch_fp8_head_product(
                (&quant, &gemm),
                &stream,
                (&tiles, &scales),
                (&rows_view, &f8c, &f8s, &out),
                (d, head_rows, count),
            )
            .expect("launch");
            card.synchronize().expect("sync");
            let mut bytes = vec![0u8; count * head_rows as usize * 4];
            out.read(&mut bytes).expect("read");
            bytes
        };
        let whole = product(0, rows);
        let row = head_rows as usize * 4;
        for first in [0usize, 1, 7, 8, 63, 64, 119] {
            assert_eq!(
                product(first, 1),
                whole[first * row..(first + 1) * row],
                "row {first} alone differs from the whole product"
            );
        }
        for count in 1..=9usize {
            for first in [0usize, 3, 50, rows - count] {
                assert_eq!(
                    product(first, count),
                    whole[first * row..(first + count) * row],
                    "{count} rows from {first} differ from the whole product"
                );
            }
        }
    }
    use tenta_execution_artifact::DFlashSelector;

    /// The 27B's pinned DFlash drafter.
    fn pinned_27b_shape() -> DFlashShape {
        DFlashShape {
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
            selector: Some(DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
            windows: Vec::new(),
        }
    }

    fn shape() -> DFlashShape {
        DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 256,
            hidden_dim: 256,
            block_size: 8,
            mask_token: 0,
            target_layers: vec![1],
            layers: 2,
            heads: 8,
            kv_heads: 2,
            head_dim: 32,
            rope_base: 10_000.0,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 16,
            vocabulary: 1000,
            selector: Some(DFlashSelector { rank: 32, top_k: 4 }),
            windows: Vec::new(),
        }
    }

    /// **The drafter's image is counted once, on every card** (TF-P02-104, 2026-11-16): its load's sealed host copy is
    /// given back once the attach wrote the card's part, so the card is charged that part and the host the engine's
    /// codebook copies, which together are the image, and nothing more of it. The 27B's DFlash 2 at the GB10's 1,024
    /// pass rows: the card part 1,966,085,120 B, work words 148,906,496, capture 131,073,024, the pass's decode graphs
    /// 384,967,456 and the 64 MiB slack, 2,698,140,960 B where 4,918,505,760 B were charged while the sealed image's
    /// 2,220,364,800 B were counted again as the card's memory. Since 2026-12-25 the capture holds [`CUT_CAPTURE_FROM`]
    /// rows more.
    ///
    /// **Mutation.** Add `layout.total_bytes()` back to `body_bytes`: the 27B's charge is 4,918,505,760 B again.
    #[test]
    fn the_drafter_image_is_counted_once_on_every_card() {
        let shape = shape();
        let layout = DFlashLayout::of(&shape).expect("a layout");
        let codebooks = 4 * 1000 * 32;
        assert_eq!(dflash_host_bytes(&shape), codebooks);
        // the card's part and the host's codebook copies are the image, once
        assert_eq!(
            layout.device_bytes() as u64 + dflash_host_bytes(&shape),
            layout.total_bytes() as u64
        );
        let mut greedy = shape.clone();
        greedy.selector = None;
        assert_eq!(dflash_host_bytes(&greedy), 0);
        let pinned = pinned_27b_shape();
        let layout = DFlashLayout::of(&pinned).expect("the 27B's layout");
        assert_eq!(
            (layout.device_bytes(), layout.total_bytes()),
            (1_966_085_120, 2_220_364_800)
        );
        // no decode graph: a card alone records the drafter's pass's widths in the target's one graph set (2026-11-16:
        // 32 widths at attach, 384,967,456 B, were charged here beside the target's own budget)
        assert_eq!(pass_graph_bytes(1), 0);
        // every buffer the attach allocates, each as the card holds it (`held`: a granule or more rounded to the
        // granule, the smaller ones packed and rounded once), over a 262,144-position window at 1,024 rows
        let fixed = dflash_fixed_device_bytes(&pinned, 1024, 262_144, false);
        assert_eq!(fixed, 2_424_307_712);
        assert_eq!(dflash_host_bytes(&pinned), 254_279_680);
        // the load's peak past the steady charge, from the seal to the attach: the sealed image
        assert_eq!(dflash_sealed_image_bytes(&pinned), 2_220_364_800);
        assert_eq!(fixed + dflash_sealed_image_bytes(&pinned), 4_644_672_512);
    }

    /// **Every product of the drafter runs the one half road at every row count** (`crate::half_products`, the coordinator's
    /// ruling of 2026-12-19): each matrix of the pinned 27B drafter, whole and as a share of two, four and eight cards, and
    /// of a shape that splits unevenly, has a launch on both of the road's kernels at one row, a seat's sixteen, five
    /// seats' eighty, 200, the staged rows and a 512-row pass, so no row count falls to another kernel; and the half rows
    /// a product stages fit [`half_elements`] (a follow's rows over the model's width, a draft's over any input).
    ///
    /// **Mutation.** Shrink [`half_elements`] to the follow's rows alone: the draft's feed-forward input fails.
    #[test]
    fn every_drafter_product_has_the_half_road_at_every_row_count() {
        use crate::emitter::kernels::q8_gemm_f16::{
            f16_launch_config, f16_step_wide_launch_config,
        };
        let pinned = pinned_27b_shape();
        let split = split_shape();
        let mut shapes = vec![pinned.clone(), split.clone()];
        for (shape, ranks) in [
            (&pinned, 2),
            (&pinned, 4),
            (&pinned, 8),
            (&split, 2),
            (&split, 4),
        ] {
            for rank in 0..ranks {
                shapes.push(
                    DrafterShare::of(shape, rank, ranks)
                        .expect("a share")
                        .shape()
                        .clone(),
                );
            }
        }
        for shape in &shapes {
            let layout = DFlashLayout::of(shape).expect("a layout");
            let draft = DFLASH_MAX_REQUESTS * shape.block_size;
            for (kind, index, placed) in layout.matrices() {
                let (n, k) = (placed.rows as u32, placed.columns as u32);
                for rows in [1, 16, 80, 200, DFLASH_STAGE_ROWS as u32, 512] {
                    assert!(
                        f16_launch_config(k, n, rows).is_some()
                            && f16_step_wide_launch_config(k, n, rows).is_some(),
                        "{kind:?} {index} ({n} x {k}) at {rows} rows"
                    );
                }
                // the engine's pass rows, a seat's few or a prompt chunk's
                for pass in [16, 512] {
                    let half = half_elements(shape, pass);
                    assert!(draft * placed.columns <= half, "{kind:?} {index}");
                    if placed.columns == shape.model_dim {
                        assert!(pass.max(DFLASH_STAGE_ROWS) * placed.columns <= half);
                    }
                }
            }
        }
    }

    /// **A replacement of the hybrid's drafter is refused by name where both drafters do not fit** (the coordinator's ruling
    /// of 2026-12-19): the pinned 27B drafter's replacement asks exactly what the host prices for it (its fixed part under
    /// the one byte budget, the fixed part and the pool's rings beside a pool of seats) and is admitted at that room and
    /// refused one byte below it, by the layered drafters' sentence; the attach then builds nothing and the old drafter
    /// stands ([`crate::dense::replace_whole`]'s order, held by its own test).
    ///
    /// **Mutation caught:** the rings left out beside a pool of seats, or charged under the one budget; the admission
    /// skipped.
    #[test]
    fn a_drafters_replacement_is_refused_by_name_where_both_do_not_fit() {
        let pinned = pinned_27b_shape();
        let sizing = |one_budget| ReplacementSizing {
            one_budget,
            seats: 92,
            rows: 512,
            logit_columns: u64::from(pinned.vocabulary),
            window: 262_144,
            integrated: false,
        };
        let fixed = dflash_fixed_device_bytes(&pinned, 512, 262_144, false);
        let pooled = dflash_device_bytes(&pinned, dflash_pool_rings(92), 512, 262_144, false);
        assert!(pooled > fixed);
        for (one_budget, asked) in [(true, fixed), (false, pooled)] {
            assert!(dflash_replacement_admitted(&pinned, sizing(one_budget), asked).is_ok());
            let refusal = dflash_replacement_admitted(&pinned, sizing(one_budget), asked - 1)
                .expect_err("both drafters do not fit")
                .0;
            assert!(
                refusal
                    .starts_with("a drafter replaced while another is attached is built beside it")
                    && refusal.contains(&format!("{asked} B")),
                "{refusal}"
            );
        }
    }

    /// **The drafter's fixed part is priced at the granule of the card it is asked for** (TF-P02-104, 2026-11-24): the
    /// 27B's pinned drafter at 512 rows over a 262,144-position window, the card test's reading on the GB10. A discrete
    /// card prices its 16 own allocations at 2 MiB as before, to the byte; the integrated card at 64 KiB, which is what the
    /// GB10 holds after the attach (ten allocations 983,040 to 2,031,616 B lower, 15,204,352 B together; the products'
    /// half rows among them since 2026-12-19, a cut call's captured rows since 2026-12-25). The small buffers' one reservation is the same 10,485,760 B on
    /// both.
    ///
    /// **Mutation.** Price the integrated card at the discrete granule (the flag dropped in `body_bytes`): the second
    /// figure fails.
    #[test]
    fn the_drafters_fixed_part_is_priced_at_its_cards_granule() {
        let pinned = pinned_27b_shape();
        assert_eq!(
            dflash_fixed_device_bytes(&pinned, 512, 262_144, false),
            2_329_935_872
        );
        assert_eq!(
            dflash_fixed_device_bytes(&pinned, 512, 262_144, true),
            2_314_731_520
        );
        let sizes = attach_sizes(&pinned, 512, u64::from(pinned.vocabulary), 262_144);
        let (discrete, integrated) = (
            super::super::held::held_allocations(sizes.clone(), false),
            super::super::held::held_allocations(sizes, true),
        );
        assert_eq!((discrete.len(), integrated.len()), (17, 17));
        let over: Vec<u64> = discrete
            .iter()
            .zip(&integrated)
            .map(|(d, i)| d - i)
            .filter(|&over| over > 0)
            .collect();
        assert_eq!(
            over,
            [
                983_040, 1_835_008, 1_835_008, 1_835_008, 983_040, 1_048_576, 2_031_616, 2_031_616,
                1_048_576, 1_572_864
            ]
        );
    }

    /// **The drafter's charge holds a decode graph only where the drafter holds a graph set of its own** (TF-P02-104,
    /// 2026-11-16, the memory contract's C1.5): on a card alone none, whatever its rings and rows (its pass's widths
    /// are the target's one set, priced by the target's working set); on a rank of a group the rank's own set of the
    /// drafter's pass, [`dflash_follow_seats`] widths of a rank's graph, not the 32 once recorded at attach.
    ///
    /// **Mutation.** Charge the 32 widths again, or the group's set on a card alone: the figures fail.
    #[test]
    fn the_drafters_graphs_are_charged_only_where_it_holds_a_set() {
        use crate::engine::{
            GRAPH_WARMUP_ROWS, drafter_pass_graph_nodes, graph_bytes_of_nodes, graphs_enabled,
        };
        assert_eq!(pass_graph_bytes(1), 0);
        assert_eq!(pass_graph_bytes(0), 0);
        let shape = split_shape();
        for (rings, rows) in [(0, 256), (4, 256), (8, 2048)] {
            let whole = dflash_device_bytes(&shape, rings, rows, 262_144, false);
            let group =
                dflash_group_device_bytes(&shape, rings, rows, 4, 262_144).expect("a group");
            let blocks =
                tenta_tensor_parallel::partition::row_tile_shares(1000, crate::tp::ROW_TILE, 4)
                    .expect("blocks");
            for (rank, bytes) in group.iter().enumerate() {
                let share = DrafterShare::of(&shape, rank, 4).expect("a share");
                assert_eq!(
                    *bytes
                        - body_bytes(
                            share.shape(),
                            rings,
                            rows,
                            blocks[rank].len() as u64,
                            262_144,
                            false
                        ),
                    pass_graph_bytes(4)
                );
            }
            assert_eq!(
                whole,
                body_bytes(
                    &shape,
                    rings,
                    rows,
                    u64::from(shape.vocabulary),
                    262_144,
                    false
                )
            );
        }
        if !graphs_enabled() {
            assert_eq!(pass_graph_bytes(2), 0);
            return;
        }
        for ranks in [2, 4] {
            let graph = graph_bytes_of_nodes(drafter_pass_graph_nodes(48, 16, ranks));
            assert_eq!(
                pass_graph_bytes(ranks),
                dflash_follow_seats() as u64 * graph
            );
            assert!(pass_graph_bytes(ranks) < GRAPH_WARMUP_ROWS as u64 * graph);
        }
    }

    /// **The drafter's card part grows by one ring per ring of the pool, and the pool never outgrows the seats.**
    #[test]
    fn the_pool_charges_a_ring_each_and_is_cut_to_the_seats() {
        let shape = shape();
        let ring = dflash_ring_bytes(&shape);
        assert_eq!(
            ring,
            2 * 2 * (DFLASH_RING_POSITIONS * shape.kv_width() * 2) as u64
        );
        let (three, four) = (
            dflash_device_bytes(&shape, 3, 256, 262_144, false),
            dflash_device_bytes(&shape, 4, 256, 262_144, false),
        );
        assert_eq!(four - three, ring);
        assert_eq!(dflash_pool_rings(3), 3);
        assert_eq!(dflash_pool_rings(92), 8);
        assert_eq!(dflash_pool_rings(1), 1);
        assert_eq!(dflash_pool_rings(0), 1);
    }

    /// **Under the one byte budget the drafter is charged its fixed part, and a ring is one record of `P`** (TF-P02-104,
    /// 2026-11-16): the fixed part is the whole charge less every ring of the pool and the same at every seat count; a
    /// record is the ring's bytes in whole granules, its planes every layer's keys then values back to back over exactly
    /// the ring; and the 27B's DFlash 2 ring is 80 MiB, a whole number of two-MiB granules, so its record is the ring.
    ///
    /// **Mutation.** Leave the rings in the fixed part: it grows with the pool and the difference is no longer the rings.
    #[test]
    fn under_one_budget_the_drafter_is_its_fixed_part_and_a_ring_is_one_record() {
        let shape = shape();
        let ring = dflash_ring_bytes(&shape);
        let fixed = dflash_fixed_device_bytes(&shape, 256, 262_144, false);
        for rings in [1, 3, 8, 16] {
            assert_eq!(
                dflash_device_bytes(&shape, rings, 256, 262_144, false) - fixed,
                rings as u64 * ring
            );
        }
        let granule = 2 << 20;
        let record = dflash_ring_record_bytes(&shape, granule);
        assert_eq!(record, ring.div_ceil(granule) * granule);
        assert!(record >= ring && record - ring < granule);
        assert_eq!(dflash_ring_record_bytes(&shape, 1), ring);
        assert_eq!(dflash_ring_record_bytes(&shape, 0), ring);
        let planes: Vec<(usize, usize)> = ring_record_planes(&shape).collect();
        assert_eq!(planes.len(), 2 * shape.layers);
        let plane = DFLASH_RING_POSITIONS * shape.kv_width() * 2;
        for (index, &(offset, len)) in planes.iter().enumerate() {
            assert_eq!((offset, len), (index * plane, plane));
        }
        assert_eq!(planes.last().map(|(o, l)| (o + l) as u64), Some(ring));
        // the pinned DFlash 2 of Qwen 3.8 27B: five layers of 8 key heads of 128
        let mut dflash2 = shape.clone();
        dflash2.layers = 5;
        dflash2.kv_heads = 8;
        dflash2.head_dim = 128;
        assert_eq!(dflash_ring_bytes(&dflash2), 80 << 20);
        assert_eq!(dflash_ring_record_bytes(&dflash2, granule), 80 << 20);
    }

    /// **A drafter's pass records each width at its first use and replays it with the bits of a direct launch**
    /// (TF-P02-104, 2026-11-16, the memory contract's C1.5): the 27B (`TENTA_NVIDIA_TP_MODEL`, as the drafter tests read
    /// it) with its DFlash 2 drafter on card 0 of the process, once with graphs and once with every recording declined (a
    /// margin no card holds, so every decode step launches its kernels directly). With graphs the attach records nothing;
    /// the first step of one row records that width, and the steps after it replay it (no step launches directly); the
    /// first step of two rows records a second graph, within the one set's budget. Every draft and every row of a
    /// sequence of rounds of one and then two seats is the same bits on both engines.
    ///
    /// **Mutation.** Record the 32 widths at attach, record a width twice, or let a replay differ from its launches: the
    /// counts or the bits fail.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file and its DFlash 2 drafter"]
    fn a_drafters_pass_records_a_width_at_its_first_use_with_the_bits_of_a_direct_launch() {
        use crate::driver::Driver;
        use crate::engine::{EngineLimits, GgufSource, StepRow};
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let image = {
            let dir = std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                .join(".cache/tentaforge/drafters/incoai-qwen3.8-27b-dflash2-fp8");
            let config = std::fs::read(dir.join("config.json")).expect("the drafter's config");
            let weights =
                std::fs::read(dir.join("model.safetensors")).expect("the drafter's weights");
            tenta_serving::dflash::DFlashImage::convert_dflash2(&config, &weights, 16)
                .expect("the drafter converts")
        };
        let card = Driver::load()
            .expect("libcuda loads")
            .open(0)
            .expect("card 0");
        let argmax = |row: &[f32]| -> u32 {
            let mut best = 0;
            for (index, value) in row.iter().enumerate() {
                if *value > row[best] {
                    best = index;
                }
            }
            best as u32
        };
        let blocks = 40_usize;
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 2 * blocks,
            max_blocks: blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let prompts: [Vec<u32>; 2] = [
            (0..300).map(|n| 1000 + (n * 131 + 17) % 4000).collect(),
            (0..280).map(|n| 2000 + (n * 97 + 5) % 3000).collect(),
        ];
        type Round = (Vec<Vec<u32>>, Vec<Vec<u32>>);
        let run = |graphs: bool| -> Vec<Round> {
            let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
            let shape = Engine::shape_of(&file).expect("a hybrid shape");
            let mut engine = Engine::from_source_in_kv_budget(
                &card,
                &shape,
                &mut GgufSource(&mut file),
                limits,
                None,
                crate::emitter::kernels::recurrence::StateFormat::F32,
                false,
                false,
            )
            .expect("the engine");
            if !graphs {
                engine.set_graph_margin(u64::MAX);
            }
            for slot in 0..2 {
                let row: Vec<u32> = (0..blocks as u32)
                    .map(|b| slot as u32 * blocks as u32 + b)
                    .collect();
                engine.set_table_row(slot, &row).expect("a table row");
            }
            engine
                .attach_dflash(&image.shape, &image.bytes)
                .expect("the drafter attaches");
            assert_eq!(engine.recorded_graphs(), 0, "the attach records no graph");
            // the drafter's pass's budget is the pure rule's over the engine's padded counts (the working set's price)
            let padded = crate::engine::warm_counts(&limits);
            assert_eq!(
                engine.graph_budget(),
                crate::engine::graph_set_budget(true, false, &padded)
            );
            assert_eq!(engine.graph_budget(), (Vec::new(), padded.len() + 2));
            let prefill = |engine: &mut Engine, slot: u32| -> u32 {
                let prompt = &prompts[slot as usize];
                let mut last = 0;
                for (index, chunk) in prompt.chunks(256).enumerate() {
                    let rows: Vec<StepRow> = chunk
                        .iter()
                        .enumerate()
                        .map(|(i, token)| StepRow {
                            slot,
                            token: *token,
                            position: (index * 256 + i) as u32,
                        })
                        .collect();
                    engine.step(&rows, rows.len()).expect("a prompt chunk");
                    last = rows.len() - 1;
                }
                argmax(&engine.logits(last).expect("the prompt's row"))
            };
            let mut anchors = vec![prefill(&mut engine, 0)];
            let mut positions = vec![prompts[0].len()];
            let mut rounds = Vec::new();
            for round in 0..8 {
                if round == 4 {
                    anchors.push(prefill(&mut engine, 1));
                    positions.push(prompts[1].len());
                }
                let seats: Vec<DraftSeat> = anchors
                    .iter()
                    .enumerate()
                    .map(|(slot, &anchor)| DraftSeat {
                        slot: slot as u32,
                        anchor,
                    })
                    .collect();
                for seat in &seats {
                    assert!(
                        engine.dflash_can_draft(seat.slot as usize, positions[seat.slot as usize]),
                        "the context is followed"
                    );
                }
                let drafts = engine.dflash_draft(&seats, 7).expect("a draft");
                let rows: Vec<StepRow> = seats
                    .iter()
                    .map(|seat| StepRow {
                        slot: seat.slot,
                        token: seat.anchor,
                        position: positions[seat.slot as usize] as u32,
                    })
                    .collect();
                engine.step(&rows, 1).expect("a decode step");
                let mut bits = Vec::new();
                for (index, position) in positions.iter_mut().enumerate() {
                    *position += 1;
                    let row = engine.logits(index).expect("the step's row");
                    anchors[index] = argmax(&row);
                    bits.push(row.iter().map(|v| v.to_bits()).collect());
                }
                if graphs {
                    // one width recorded at its first step, replayed after it; a second at the first step of two rows
                    let widths = if round < 4 { 1 } else { 2 };
                    assert_eq!(engine.recorded_graphs(), widths, "round {round}");
                    assert!(engine.graph_nodes(widths as u32).is_some());
                    assert_eq!(
                        engine.eager_decode_steps(),
                        0,
                        "every step replays its graph"
                    );
                    let (pinned, spare) = engine.graph_budget();
                    assert!(engine.recorded_graphs() <= pinned.len() + spare);
                } else {
                    assert_eq!(engine.recorded_graphs(), 0);
                    assert_eq!(engine.eager_decode_steps(), round as u64 + 1);
                }
                rounds.push((drafts, bits));
            }
            // a list of counts set while the drafter is attached keeps the drafter's pass's budget over it; a detach gives
            // the plain pass's back (the padded counts pinned) and forgets the drafter's pass's graphs
            engine.set_graph_counts(&[1]).expect("one count");
            assert_eq!(engine.graph_budget(), (Vec::new(), 1 + 2));
            assert_eq!(engine.recorded_graphs(), 0);
            engine.detach_dflash();
            assert_eq!(engine.graph_budget(), (vec![1], 2));
            assert_eq!(engine.recorded_graphs(), 0);
            rounds
        };
        let replayed = run(true);
        let direct = run(false);
        assert_eq!(replayed.len(), direct.len());
        for (round, (a, b)) in replayed.iter().zip(&direct).enumerate() {
            assert_eq!(a.0, b.0, "round {round}: the drafts");
            assert!(a.1 == b.1, "round {round}: the rows' bits");
        }
    }

    /// **Under the one byte budget a seat's ring is a record of the card's `P`, mapped while the seat holds it, and the
    /// drafts and rows are the pool of seats' bit for bit** (TF-P02-104, 2026-11-16): the 27B (`TENTA_NVIDIA_TP_MODEL`,
    /// the bench's Qwen 3.8 27B MXFP4, as the group's drafter tests read it) with its DFlash 2 drafter on card 0 of the
    /// process, once beside a pool of seats and once under one budget joined to the card's ledger. Under the budget the
    /// attach maps no ring; the prompt's follow maps one record of [`dflash_ring_record_bytes`], charged to the account
    /// with every other map of the engine; the seat's release gives it back to the account; a drafter given up while a seat
    /// holds a ring gives the ring back too (a ring record dropped with its account alive), and the engine dropped while
    /// its account lives leaves the account nothing mapped. A ring seat 0 gave back is the one seat 1 takes next, and it
    /// drafts the first round's proposals from the same prompt; under the budget a ring another workspace's hold leaves
    /// no room for is not taken (nothing mapped or charged, the seat drafts nothing). Every draft and every row of the
    /// rounds is the same bits in both modes.
    ///
    /// **Mutation.** Map the records at attach, leave a released ring mapped, let a take ignore the other account's hold
    /// or a dropped buffer keep its bytes on the account: the mapped figures fail.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file and its DFlash 2 drafter"]
    fn under_one_budget_a_seats_ring_is_a_record_and_its_drafts_are_the_pools() {
        use crate::driver::Driver;
        use crate::engine::{EngineLimits, GgufSource, StepRow};
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let image = {
            let dir = std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                .join(".cache/tentaforge/drafters/incoai-qwen3.8-27b-dflash2-fp8");
            let config = std::fs::read(dir.join("config.json")).expect("the drafter's config");
            let weights =
                std::fs::read(dir.join("model.safetensors")).expect("the drafter's weights");
            tenta_serving::dflash::DFlashImage::convert_dflash2(&config, &weights, 16)
                .expect("the drafter converts")
        };
        let card = Driver::load()
            .expect("libcuda loads")
            .open(0)
            .expect("card 0");
        let argmax = |row: &[f32]| -> u32 {
            let mut best = 0;
            for (index, value) in row.iter().enumerate() {
                if *value > row[best] {
                    best = index;
                }
            }
            best as u32
        };
        let blocks = 40_usize;
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 2 * blocks,
            max_blocks: blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let prompt: Vec<u32> = (0..300).map(|n| 1000 + (n * 131 + 17) % 4000).collect();
        let run = |one_budget: bool| -> Vec<(Vec<u32>, Vec<u32>)> {
            let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
            let shape = Engine::shape_of(&file).expect("a hybrid shape");
            let mut engine = Engine::from_source_in_kv_budget(
                &card,
                &shape,
                &mut GgufSource(&mut file),
                limits,
                None,
                crate::emitter::kernels::recurrence::StateFormat::F32,
                false,
                one_budget,
            )
            .expect("the engine");
            let account = one_budget.then(|| {
                let account = std::sync::Arc::new(
                    card.ledger()
                        .account(16 << 30, engine.growable_granule_bytes())
                        .expect("an account"),
                );
                engine.attach_ledger(&account).expect("the ledger");
                account
            });
            for slot in 0..2 {
                let row: Vec<u32> = (0..blocks as u32)
                    .map(|b| slot as u32 * blocks as u32 + b)
                    .collect();
                engine.set_table_row(slot, &row).expect("a table row");
            }
            engine
                .attach_dflash(&image.shape, &image.bytes)
                .expect("the drafter attaches");
            let record =
                dflash_ring_record_bytes(&image.shape, engine.growable_granule_bytes().max(1));
            // every map of the engine is the account's: its pools, its pages and its rings
            let all_on_the_account = |engine: &Engine| {
                if let Some(account) = &account {
                    assert_eq!(
                        account.own_mapped(),
                        (engine.pool_mapped_bytes() + engine.state_mapped_bytes()) as u64
                            + engine.dflash_ring_mapped_bytes(),
                        "every byte the engine maps is charged to its account"
                    );
                }
            };
            assert_eq!(
                engine.dflash_ring_mapped_bytes(),
                0,
                "the attach maps no ring"
            );
            all_on_the_account(&engine);
            let mut position = 0;
            for chunk in prompt.chunks(256) {
                let rows: Vec<StepRow> = chunk
                    .iter()
                    .enumerate()
                    .map(|(i, token)| StepRow {
                        slot: 0,
                        token: *token,
                        position: (position + i) as u32,
                    })
                    .collect();
                engine.step(&rows, rows.len()).expect("a prompt chunk");
                position += chunk.len();
            }
            assert_eq!(
                engine.dflash_ring_mapped_bytes(),
                if one_budget { record } else { 0 },
                "a seat's follow maps one record under the budget"
            );
            all_on_the_account(&engine);
            let last = prompt.chunks(256).last().map_or(1, <[u32]>::len) - 1;
            let mut anchor = argmax(&engine.logits(last).expect("the prompt's row"));
            let mut rounds = Vec::new();
            for _ in 0..6 {
                assert!(
                    engine.dflash_can_draft(0, position),
                    "the context is followed"
                );
                let drafts = engine
                    .dflash_draft(&[DraftSeat { slot: 0, anchor }], 7)
                    .expect("a draft")
                    .remove(0);
                engine
                    .step(
                        &[StepRow {
                            slot: 0,
                            token: anchor,
                            position: position as u32,
                        }],
                        1,
                    )
                    .expect("a step");
                position += 1;
                let row = engine.logits(0).expect("the step's row");
                anchor = argmax(&row);
                rounds.push((drafts, row.iter().map(|v| v.to_bits()).collect()));
            }
            let first_ring = engine.dflash_ring_address(0).expect("seat 0 holds a ring");
            engine.dflash_release(0);
            // **the release keeps the ring's record mapped as a spare** under ruling 2's hysteresis
            // (`ring_pool::RELEASED_RINGS_STAY_SPARE`, on since the serving part); with it off, it goes back to `P`
            let spare = one_budget && super::super::ring_pool::RELEASED_RINGS_STAY_SPARE;
            let spare_bytes = if spare { record } else { 0 };
            assert_eq!(
                engine.dflash_ring_mapped_bytes(),
                spare_bytes,
                "unmapped at release, or kept a spare with the hysteresis on"
            );
            all_on_the_account(&engine);
            // **a ring a seat gave back is the next seat's** where it stayed a spare (no map), and every ring drafts as the
            // first did: seat 1 takes the same prompt and drafts the first round's proposals from the first round's anchor;
            // otherwise the ring free longest is taken (the shared table's order), which drafts the same
            for chunk in prompt.chunks(256).scan(0, |at, chunk| {
                let first = *at;
                *at += chunk.len();
                Some((first, chunk))
            }) {
                let (first, chunk) = chunk;
                let rows: Vec<StepRow> = chunk
                    .iter()
                    .enumerate()
                    .map(|(i, token)| StepRow {
                        slot: 1,
                        token: *token,
                        position: (first + i) as u32,
                    })
                    .collect();
                engine
                    .step(&rows, rows.len())
                    .expect("seat 1's prompt chunk");
            }
            if spare {
                assert_eq!(
                    engine.dflash_ring_address(1),
                    Some(first_ring),
                    "seat 1 takes the spare seat 0 gave back"
                );
            } else {
                assert!(
                    engine.dflash_ring_address(1).is_some(),
                    "seat 1 holds a ring"
                );
            }
            assert_eq!(
                engine.dflash_ring_mapped_bytes(),
                if one_budget { record } else { 0 }
            );
            all_on_the_account(&engine);
            let again = argmax(&engine.logits(last).expect("seat 1's prompt row"));
            let drafts = engine
                .dflash_draft(
                    &[DraftSeat {
                        slot: 1,
                        anchor: again,
                    }],
                    7,
                )
                .expect("seat 1's draft")
                .remove(0);
            assert_eq!(drafts, rounds[0].0, "the reused ring drafts as the first");
            engine.dflash_release(1);
            assert_eq!(
                engine.dflash_ring_mapped_bytes(),
                spare_bytes,
                "unmapped at release, or a spare"
            );
            // room asked of the records (the host's give-back road) gives any spare back to `P`
            let trimmed = engine.trim_state_pages().expect("the trim");
            assert!(
                !spare || trimmed as u64 >= record,
                "the trim gave the spare ring back"
            );
            assert_eq!(engine.dflash_ring_mapped_bytes(), 0);
            all_on_the_account(&engine);
            if let Some(account) = &account {
                // **a ring the budget has no room for is not taken**: another workspace of the card holds ahead all but
                // half a record, so seat 1's take is refused, nothing is mapped or charged and the seat drafts nothing
                let other = card
                    .ledger()
                    .account(16 << 30, engine.growable_granule_bytes())
                    .expect("a second account of the card");
                other
                    .hold_ahead(account.free() - record / 2)
                    .expect("the other's hold");
                let before = account.own_mapped();
                engine.dflash_start_at(1, 0);
                assert_eq!(engine.dflash_ring_mapped_bytes(), 0, "no room, no ring");
                assert_eq!(account.own_mapped(), before, "nothing charged");
                assert!(!engine.dflash_can_draft(1, 0), "the seat drafts nothing");
                drop(other);
                // what a take and a give-back cost (a ring record is mapped once a sequence where no spare is left)
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    engine.dflash_start_at(1, 0);
                    let taken = started.elapsed();
                    engine.dflash_release(1);
                    engine.trim_state_pages().expect("the trim");
                    eprintln!(
                        "a ring record of {record} B: taken in {:.2} ms, given back in {:.2} ms",
                        taken.as_secs_f64() * 1e3,
                        (started.elapsed() - taken).as_secs_f64() * 1e3
                    );
                }
                // a drafter given up while a seat holds its ring gives the record back with it
                engine.dflash_start_at(1, 0);
                assert_eq!(engine.dflash_ring_mapped_bytes(), record);
                let held = account.own_mapped();
                engine.detach_dflash();
                assert_eq!(account.own_mapped(), held - record);
            }
            // **an engine dropped while its account lives gives every map back**: pools, pages and rings
            drop(engine);
            if let Some(account) = &account {
                assert_eq!(
                    account.own_mapped(),
                    0,
                    "the dropped engine's maps are given back"
                );
            }
            rounds
        };
        let pool = run(false);
        let budget = run(true);
        assert_eq!(pool.len(), budget.len());
        for (round, (a, b)) in pool.iter().zip(&budget).enumerate() {
            assert_eq!(a.0, b.0, "round {round}: the drafts differ");
            assert!(a.1 == b.1, "round {round}: the rows differ");
        }
        eprintln!(
            "{} rounds equal; drafts {:?}",
            pool.len(),
            pool.iter().map(|round| round.0.clone()).collect::<Vec<_>>()
        );
    }

    /// **A ring's take on a bare device ledger restores the account's hold exactly, leaves nothing on a refusal and
    /// respects another account's hold** (`take_ring_room`, the arithmetic of `RingRecords::back`; the map closure
    /// grants as `GrowableBuffer::map_beside` does: a request, then mapped or refused).
    ///
    /// **Mutation.** Drop the hold's restore, or let the room rule ignore the hold or the other account's: this fails.
    #[test]
    fn a_rings_take_restores_the_hold_and_a_refusal_leaves_the_ledger_as_it_was() {
        use tenta_cache::device_ledger::DeviceLedger;
        const G: u64 = 2 << 20;
        let ledger = DeviceLedger::new();
        let account = ledger.account(100 * G, G).expect("an account");
        // 20 granules mapped (blocks, pages), 30 promised ahead, a slack of 5: 45 granules of room for rings
        let grant = account.request(20 * G).expect("room");
        account.mapped(grant);
        account.hold_ahead(30 * G).expect("a hold");
        let grant_and = |mapped: bool| {
            let account = &account;
            move |bytes: u64| -> bool {
                let grant = account.request(bytes).expect("granted");
                if mapped {
                    account.mapped(grant);
                } else {
                    let _ = account.refused(grant, u64::MAX);
                }
                mapped
            }
        };
        let take = |bytes: u64, mapped: bool| {
            let map = grant_and(mapped);
            take_ring_room(Some(&account), bytes, 5 * G, move || map(bytes))
        };
        assert!(take(10 * G, true), "a ring inside the room maps");
        assert_eq!(account.held_ahead(), 30 * G, "the hold is restored exactly");
        assert_eq!(account.own_mapped(), 30 * G);
        // the room is now 35 granules: 36 is refused before anything is asked
        let mut asked = false;
        assert!(!take_ring_room(Some(&account), 36 * G, 5 * G, || {
            asked = true;
            true
        }));
        assert!(!asked, "a take past the room asks the card nothing");
        assert_eq!(
            (account.held_ahead(), account.own_mapped()),
            (30 * G, 30 * G)
        );
        // a grant the card refuses leaves the hold and the mapped bytes as they were
        assert!(!take(10 * G, false));
        assert_eq!(
            (account.held_ahead(), account.own_mapped()),
            (30 * G, 30 * G)
        );
        // another account's hold is no ring's room: 35 granules less its 20 leave 15
        let other = ledger.account(100 * G, G).expect("a second account");
        other.hold_ahead(20 * G).expect("its hold");
        assert!(!take_ring_room(Some(&account), 16 * G, 5 * G, || true));
        assert!(take(15 * G, true));
        assert_eq!(
            (
                account.held_ahead(),
                account.own_mapped(),
                other.held_ahead()
            ),
            (30 * G, 45 * G, 20 * G)
        );
        // without an account the map alone decides
        assert!(take_ring_room(None, u64::MAX, 0, || true));
        assert!(!take_ring_room(None, 0, 0, || false));
    }

    /// **A ring takes only what the account's promises and the pool's slack leave** (`ring_room`): the reach less what
    /// the account holds mapped, what it holds ahead for its promised blocks and the granule slack, never below zero.
    #[test]
    fn a_ring_takes_only_the_room_beside_the_promises_and_the_slack() {
        let mib = 1 << 20;
        // a reach of 10 GiB, 6 GiB mapped, 3 GiB promised ahead, 64 MiB of slack: 960 MiB for rings
        assert_eq!(
            ring_room(10 << 30, 6 << 30, 3 << 30, 64 * mib),
            (1 << 30) - 64 * mib
        );
        assert_eq!(ring_room(10 << 30, 0, 0, 0), 10 << 30);
        // a promise wholly mapped keeps no granule slack: the 27B beside EmbeddingGemma 2 (P 765,460,480, 469,762,048
        // mapped, 256 MiB of slack) has room for its 80 MiB ring
        assert_eq!(
            ring_room(765_460_480, 469_762_048, 0, 256 * mib),
            765_460_480 - 469_762_048
        );
        assert_eq!(
            ring_room(765_460_480, 469_762_048, 2 * mib, 256 * mib),
            765_460_480 - 469_762_048 - 2 * mib - 256 * mib
        );
        assert_eq!(ring_room(1 << 30, 1 << 30, 0, 0), 0);
        assert_eq!(ring_room(1 << 30, 512 * mib, 600 * mib, 0), 0);
        assert_eq!(ring_room(0, 1, 1, 1), 0);
    }

    /// **The tensor group's drafter follows two live seats, and no environment variable moves it** (owner rule, no variable is a
    /// setting; the single-card drafter has no such cut at all).
    #[test]
    fn the_groups_follow_threshold_is_two() {
        assert_eq!(dflash_follow_seats(), 2);
    }

    /// A drafter shape that divides over two and four cards with uneven feed-forward steps over four (6 steps: 2, 2, 1, 1).
    fn split_shape() -> DFlashShape {
        DFlashShape {
            hidden_dim: 6 * DFLASH_Q8_STEP_COLUMNS,
            heads: 16,
            kv_heads: 4,
            head_dim: 64,
            ..shape()
        }
    }

    /// **A rank's share is its heads, the key heads they read and its feed-forward steps**, the shares of a group cover
    /// the drafter once, and a group the heads or the steps do not divide over has no shares.
    #[test]
    fn the_shares_of_a_group_cover_the_drafter_once() {
        let shape = split_shape();
        assert_eq!(
            DrafterShare::of(&shape, 0, 1),
            Some(DrafterShare::whole(&shape))
        );
        for ranks in [2, 4] {
            let shares: Vec<DrafterShare> = (0..ranks)
                .map(|rank| DrafterShare::of(&shape, rank, ranks).expect("a share"))
                .collect();
            let mut heads = 0;
            let mut steps = 0;
            for share in &shares {
                assert!(share.is_split());
                assert_eq!(share.heads.start, heads);
                assert_eq!(share.steps.start, steps);
                heads = share.heads.end;
                steps = share.steps.end;
                // a share's query heads read its own key heads
                let group = shape.heads / shape.kv_heads;
                assert_eq!(share.kv_heads.start, share.heads.start / group);
                assert_eq!(share.kv_heads.end, share.heads.end.div_ceil(group));
                assert_eq!(share.shape().heads, shape.heads / ranks);
                assert_eq!(
                    share.shape().hidden_dim,
                    share.steps.len() * DFLASH_Q8_STEP_COLUMNS
                );
            }
            assert_eq!((heads, steps), (shape.heads, 6));
        }
        let four: Vec<usize> = (0..4)
            .map(|rank| {
                DrafterShare::of(&shape, rank, 4)
                    .expect("a share")
                    .steps
                    .len()
            })
            .collect();
        assert_eq!(four, [2, 2, 1, 1]);
        // eight ranks: two query heads a rank are 128 output columns, not a whole step
        assert_eq!(DrafterShare::of(&shape, 0, 8), None);
        // three ranks do not divide sixteen heads
        assert_eq!(DrafterShare::of(&shape, 0, 3), None);
        // more ranks than key heads: each rank reads the one key head of its query heads
        let few = DFlashShape {
            kv_heads: 2,
            ..shape.clone()
        };
        for rank in 0..4 {
            let share = DrafterShare::of(&few, rank, 4).expect("a share");
            assert_eq!(share.kv_heads, rank / 2..rank / 2 + 1);
        }
    }

    /// **The pinned 27B drafter divides over two, four and eight cards** (5120 wide, 32 query heads over 8 key heads, a
    /// feed-forward of 17,408: 68 steps, 17 a rank of four, nine or eight a rank of eight).
    #[test]
    fn the_pinned_drafter_divides_over_two_four_and_eight_cards() {
        let pinned = DFlashShape {
            model_dim: 5120,
            hidden_dim: 17_408,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            conv_group: 16,
            ..shape()
        };
        for ranks in [2, 4, 8] {
            let steps: Vec<usize> = (0..ranks)
                .map(|rank| {
                    DrafterShare::of(&pinned, rank, ranks)
                        .expect("a share")
                        .steps
                        .len()
                })
                .collect();
            assert_eq!(steps.iter().sum::<usize>(), 68);
            assert!(steps.iter().max().unwrap() - steps.iter().min().unwrap() <= 1);
        }
    }

    /// **A share's image is the whole image's cut, step for step**: every `(row, step)` of every matrix of a share holds
    /// the whole drafter's `(row, step)` its cut names (its heads' rows, its steps' columns, or the same), at the place
    /// the resident layout's formula (`dflash_q8_step_offset`) gives it, and every vector is the whole vector.
    #[test]
    fn a_share_image_is_the_whole_image_cut_step_for_step() {
        use tenta_execution_artifact::dflash_q8_step_offset;
        let shape = split_shape();
        let whole = DFlashLayout::of(&shape).expect("layout");
        let mut image = vec![0u8; whole.device_bytes()];
        let tag = |matrix: usize, row: usize, step: usize| -> [u8; 12] {
            let mut t = [0u8; 12];
            t[..4].copy_from_slice(&(matrix as u32).to_le_bytes());
            t[4..8].copy_from_slice(&(row as u32).to_le_bytes());
            t[8..].copy_from_slice(&(step as u32).to_le_bytes());
            t
        };
        for (ordinal, (_, _, placed)) in whole.matrices().iter().enumerate() {
            let steps = placed.columns / DFLASH_Q8_STEP_COLUMNS;
            for row in 0..placed.rows {
                for step in 0..steps {
                    let at = placed.offset + dflash_q8_step_offset(row, step, steps);
                    image[at..at + 12].copy_from_slice(&tag(ordinal, row, step));
                }
            }
        }
        for (ordinal, (_, _, placed)) in whole.vectors().iter().enumerate() {
            for element in 0..placed.elements {
                let at = placed.offset + element * 4;
                image[at..at + 4]
                    .copy_from_slice(&((ordinal << 20) as u32 + element as u32).to_le_bytes());
            }
        }
        for ranks in [1, 2, 4] {
            for rank in 0..ranks {
                let share = DrafterShare::of(&shape, rank, ranks).expect("a share");
                let local = DFlashLayout::of(share.shape()).expect("local layout");
                let mut out = vec![0u8; local.device_bytes()];
                for (to, from, bytes) in share.copies(&whole, &local).expect("copies") {
                    out[to..to + bytes].copy_from_slice(&image[from..from + bytes]);
                }
                for (kind, index, placed) in local.matrices() {
                    let ordinal = whole
                        .matrices()
                        .iter()
                        .position(|(k, i, _)| k == kind && i == index)
                        .expect("the matrix");
                    let (row_from, step_from) = match share.cut(*kind) {
                        ShareCut::Whole => (0, 0),
                        ShareCut::Rows(first, _) => (first, 0),
                        ShareCut::Columns(first, _) => (0, first / DFLASH_Q8_STEP_COLUMNS),
                    };
                    let steps = placed.columns / DFLASH_Q8_STEP_COLUMNS;
                    for row in 0..placed.rows {
                        for step in 0..steps {
                            let at = placed.offset + dflash_q8_step_offset(row, step, steps);
                            assert_eq!(
                                out[at..at + 12],
                                tag(ordinal, row + row_from, step + step_from),
                                "{kind:?} {index} row {row} step {step} of rank {rank} of {ranks}"
                            );
                        }
                    }
                }
                for (kind, index, placed) in local.vectors() {
                    let from = whole.placed_vector(*kind, *index).expect("the vector");
                    assert_eq!(
                        out[placed.offset..placed.offset + placed.elements * 4],
                        image[from.offset..from.offset + from.elements * 4]
                    );
                }
            }
        }
    }

    /// **A tensor group charges every rank its own share**: a rank's figure is one card's of its share's shape with its
    /// block of the head's logits, the shares are below the whole drafter, and the rings are every rank's, each of its
    /// own key heads.
    #[test]
    fn a_group_charges_every_rank_its_share() {
        let shape = split_shape();
        assert_eq!(dflash_group_device_bytes(&shape, 4, 256, 1, 262_144), None);
        let blocks =
            tenta_tensor_parallel::partition::row_tile_shares(1000, crate::tp::ROW_TILE, 4)
                .expect("blocks");
        let group = dflash_group_device_bytes(&shape, 4, 256, 4, 262_144).expect("a group");
        assert_eq!(group.len(), 4);
        let whole = dflash_device_bytes(&shape, 4, 256, 262_144, false);
        for (rank, bytes) in group.iter().enumerate() {
            let share = DrafterShare::of(&shape, rank, 4).expect("a share");
            assert_eq!(
                *bytes,
                body_bytes(
                    share.shape(),
                    4,
                    256,
                    blocks[rank].len() as u64,
                    262_144,
                    false
                ) + pass_graph_bytes(4)
            );
            assert!(
                *bytes - pass_graph_bytes(4) < whole,
                "a share is not the drafter"
            );
        }
        // a ring more costs every rank its share of a ring
        let more = dflash_group_device_bytes(&shape, 5, 256, 4, 262_144).expect("a group");
        for rank in 0..4 {
            let share = DrafterShare::of(&shape, rank, 4).expect("a share");
            assert_eq!(more[rank] - group[rank], dflash_ring_bytes(share.shape()));
            assert_eq!(
                4 * dflash_ring_bytes(share.shape()),
                dflash_ring_bytes(&shape)
            );
        }
        // a group the drafter does not divide over has no shares
        assert_eq!(dflash_group_device_bytes(&shape, 4, 256, 8, 262_144), None);
    }

    /// **The merge answers the one-card pick's order**: the larger value first, the lower index among equals, `0.0`
    /// and `-0.0` equal, an unfilled slot or a NaN never chosen, and a slot nothing fills answers index 0 and negative
    /// infinity; the answer is the same for any split of the offers into blocks.
    #[test]
    fn the_merge_is_the_one_card_order_for_any_split() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..400 {
            // few distinct values so ties are everywhere, with zeros of both signs, a NaN and negative infinity; the
            // second half of the rounds has no positive value, so the sixteen largest are zeros of both signs
            let pool = if round < 200 {
                [1.0_f32, 0.0, -0.0, 2.5, -3.0, f32::NAN, f32::NEG_INFINITY]
            } else {
                [-1.0_f32, 0.0, -0.0, -2.5, -3.0, f32::NAN, f32::NEG_INFINITY]
            };
            let width = 40 + (next() % 30) as usize;
            let row: Vec<f32> = (0..4 * width)
                .map(|_| pool[(next() % pool.len() as u64) as usize])
                .collect();
            // the one-card pick: the 16 largest, lower index first among equals, no NaN and no negative infinity
            let mut whole: Vec<(u32, f32)> = row
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.is_nan() && **v > f32::NEG_INFINITY)
                .map(|(i, v)| (i as u32, *v))
                .collect();
            whole.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
            let mut expected = [(0u32, f32::NEG_INFINITY); SELECTOR_TOP_K];
            for (slot, offer) in expected.iter_mut().zip(whole) {
                *slot = offer;
            }
            for blocks in [1usize, 2, 4] {
                let each = row.len() / blocks;
                let mut offers = Vec::new();
                for block in 0..blocks {
                    // what a card answers for its block: its own 16, indices from its first row
                    let mut local: Vec<(u32, f32)> = row[block * each..(block + 1) * each]
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| !v.is_nan() && **v > f32::NEG_INFINITY)
                        .map(|(i, v)| (i as u32, *v))
                        .collect();
                    local.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
                    local.truncate(SELECTOR_TOP_K);
                    offers.extend(
                        local
                            .into_iter()
                            .map(|(i, v)| ((block * each) as u32 + i, v)),
                    );
                }
                let merged = merge_candidates(&offers);
                assert_eq!(merged.len(), expected.len());
                for (got, want) in merged.iter().zip(&expected) {
                    assert_eq!(got.0, want.0, "round {round}, {blocks} blocks");
                    assert_eq!(
                        got.1.to_bits(),
                        want.1.to_bits(),
                        "round {round}, {blocks} blocks"
                    );
                }
            }
        }
    }
}
