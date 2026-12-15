// =============================================================================
// File: slots.rs
// Description: How many requests a server holds in flight at once, derived from the memory its
//              model's placement reports describe rather than from an operator's number
//              (TF-P02-026, dynamic pool phase 1): the largest slot count whose fitted pool still
//              holds a reference request for every slot, up to an internal ceiling.
// Example: let fit = slots::fit_slots(ceiling, stop, reference, |slots| pool_at(slots))?;
// =============================================================================

//! **A slot is not free, so its count is a memory decision.** Each slot a model is cut for costs
//! card memory before it holds one block of cache: a block-table region, its rows of the decode and
//! verify buffers, a drafter's ring, and on a hybrid model its recurrent state and verify shadow
//! (about 300 MiB on one card for Qwen 3.8 27B, the price of some 300 cache blocks). The pool and
//! the slots share one card, so more slots is less pool. The rule here picks the largest count
//! `S` whose pool — fitted to what the card has once the weights, the working set of `S` slots and
//! the drafter of `S` slots are on it — still holds `S` reference requests
//! ([`reference_blocks`]): concurrency is what the card can serve, not an operator's guess.
//!
//! **The ceiling is internal and never an option** ([`SLOT_CEILING`]): 128, the deployment's own
//! bound on concurrent requests, which every pass the serving shapes over that many requests holds
//! (TF-P02-026, 128 clients). vLLM's `max_num_seqs` is the same kind of bound.
//!
//! **What the count no longer fixes.** A request's window is not the pool divided by the slots: the
//! pool is shared, a request may hold as much of it as the window allows, and one that cannot be
//! promised its blocks now waits for them instead of being refused (`tools/tenta`'s serve round).

use std::io;

/// **The most requests a server holds in flight at once, whatever its memory** (TF-P02-026).
///
/// One hundred and twenty-eight (TF-P02-026, 128 clients; it was sixty-four, the verify word's
/// rows a call). Every pass the serving shapes over that many live requests holds them: a plain
/// batched step carries one row a request and the AMD engines step up to `BATCH_TILE` (256) seats
/// in one dispatch, and a verify round is cut into [`crate::execute::VERIFY_ROUND_CALLS`] calls of
/// at most `tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS` rows
/// ([`crate::execute::SPECULATION_ROUND_MOST_ROWS`]), with every request's share of the round
/// shaped so that its runs fit them — a request drafts nothing beside sixty-three others. It is
/// the deployment's hard bound on concurrent requests too (`tools/tenta`'s
/// `MAX_SEATS_THIS_DEPLOYMENT_ALLOWS`), and not an operator setting: the memory decides below it.
pub const SLOT_CEILING: usize = 128;

const _: () = assert!(
    SLOT_CEILING <= crate::execute::SPECULATION_ROUND_MOST_ROWS
        && crate::execute::SPECULATION_PASS_DEFAULT_ROWS as u64
            == tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS
        && crate::execute::SPECULATION_PASS_MOST_ROWS as u64
            == tenta_device::plugin::repr::SPECULATIVE_VERIFY_MOST_ROWS
);

/// **Why the slot count stopped where it did**, as the start-up line names it.
///
/// **Used only for a backend that declares ABI 41 group 38 `SeatLifecycle` absent** (ADR-0067): a
/// backend that hands seats out on demand has no count to derive, and a request waits for memory,
/// not for a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotStop {
    /// One more slot and the pool would not hold a reference request for every slot.
    Memory,
    /// [`SLOT_CEILING`].
    Ceiling,
    /// The model's tensor group compresses its exchange, which it does for passes of at most
    /// [`crate::execute::COMPRESSED_EXCHANGE_PASS_ROWS`] rows: more slots would form wider passes,
    /// whose exchange is not compressed, and a request's tokens would depend on its neighbours.
    CompressedExchange,
    /// The backend answered no working set for one more slot.
    ModelLimit,
    /// **The drafter's room** (ADR-0057): one more slot and the drafter's own plan, which is cut for
    /// the count chosen, would find no room beside the target on its card, and the server would
    /// serve without it.
    DrafterRoom,
    /// **The drafter's room, kept by the operator** (TF-P02-132): as [`Self::DrafterRoom`], where
    /// keeping the drafter leaves fewer than half the slots the memory serves without it, which by
    /// default yields to concurrency, and the operator wrote `--drafter on`.
    DrafterForced,
    /// **A pool the operator declared** (`--kv-positions`), which the slots' windows together must
    /// address: the count is raised to cover it ([`SlotFit::covering`]), and requests past what the
    /// pool holds wait for its blocks.
    DeclaredPool,
}

impl SlotStop {
    /// The word on the start-up line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Memory => "memory",
            Self::Ceiling => "internal-ceiling",
            Self::CompressedExchange => "compressed-exchange",
            Self::ModelLimit => "model-limit",
            Self::DrafterRoom => "drafter-room",
            Self::DrafterForced => "drafter-forced",
            Self::DeclaredPool => "declared-pool",
        }
    }
}

/// **The slot count a server derived, and why it stopped there.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotFit {
    /// How many requests the server holds in flight at once.
    pub slots: usize,
    /// Why not one more.
    pub stop: SlotStop,
    /// The pool blocks predicted beside `slots` slots.
    pub pool_blocks: u64,
    /// The pool blocks predicted beside one slot.
    pub pool_blocks_at_one: u64,
    /// The blocks one reference request is promised ([`reference_blocks`]).
    pub reference_blocks: u64,
    /// The blocks one request at the whole declared window is promised, which the pool holds too.
    pub window_blocks: u64,
    /// The ceiling the search ran under: [`SLOT_CEILING`], or the compressed exchange's width.
    pub ceiling: usize,
    /// **Whether the card's pool holds them at the whole declared window**: a reference request a
    /// slot and one request at the whole window, at `slots`. False on a card too small for one
    /// whole window beside one slot, which keeps the host allowance it always had and serves the
    /// window its pool leaves.
    pub holds: bool,
}

impl SlotFit {
    /// **The same fit, with at least as many slots as a declared pool of `pool_blocks` needs for
    /// every block to lie in some slot's window of `window_blocks`** (the backend cuts no pool
    /// larger than the slots' windows together), at most `ceiling`.
    #[must_use]
    pub fn covering(mut self, pool_blocks: u64, window_blocks: u64) -> Self {
        let needed = usize::try_from(pool_blocks.div_ceil(window_blocks.max(1)))
            .unwrap_or(usize::MAX)
            .min(self.ceiling);
        if needed > self.slots {
            self.slots = needed;
            self.stop = SlotStop::DeclaredPool;
            self.pool_blocks = pool_blocks;
        }
        self
    }

    /// **The start-up line**: `tenta serve slots=N stopped=<why> ...`, with the figures the count
    /// was derived from.
    #[must_use]
    pub fn line(&self, model: &str) -> String {
        format!(
            "tenta serve slots={} stopped={} ceiling={} reference_blocks={} window_blocks={} \
             predicted_pool_blocks={} predicted_pool_blocks_at_one_slot={} on_card={} \
             model={model}",
            self.slots,
            self.stop.name(),
            self.ceiling,
            self.reference_blocks,
            self.window_blocks,
            self.pool_blocks,
            self.pool_blocks_at_one,
            self.holds,
        )
    }
}

/// The grid unit a reference request's prompt is sized in: a pass wider than it is cut at the
/// grid to what the pool offers (ABI 34 in-pass snapshots), so no slot has to hold a whole wide
/// pass and the slot count does not fall with the pass width.
pub const REFERENCE_CHUNK: usize = 256;

/// **The blocks one reference request is promised**: a prompt of one prefill chunk, an answer of
/// the server's output ceiling and the padding admission charges (`execute.rs::promise_for`
/// promises `prompt + max_tokens + 1` and at least `prompt + padding`) — at most the declared
/// window, because a fitted pool is never cut past every slot's whole window
/// (`WindowShape::fitted_pool_positions`) — in whole blocks. A server whose window is shorter than
/// a reference request is sized for its window.
///
/// **`padding_cap` is the backend's choice of how much padding a slot is counted for**
/// (`tenta`'s `backend::reference_padding_cap`): a chunk (the prompt) above [`REFERENCE_CHUNK`] that
/// is a multiple of it is counted as [`REFERENCE_CHUNK`], and a padding above `padding_cap` that is
/// a multiple of [`REFERENCE_CHUNK`] is counted as `padding_cap`. With `padding_cap` =
/// [`REFERENCE_CHUNK`] this is the rule the derivation has always had; `usize::MAX` counts the
/// whole padding, which is what admission promises a backend whose snapshot store does not
/// snapshot inside a pass (`execute.rs::opening_padding`): the AMD pair, whose drafter rings had
/// shrunk the pool to 3,973 blocks beside 79 slots derived for 49-block requests, while admission
/// promised each 128-160 (one or two of 32 clients waited 13 s for blocks).
#[must_use]
pub const fn reference_blocks(
    window: usize,
    max_output_tokens: usize,
    prefill_chunk: usize,
    padding: usize,
    block_positions: usize,
    padding_cap: usize,
) -> u64 {
    let prefill_chunk =
        if prefill_chunk > REFERENCE_CHUNK && prefill_chunk.is_multiple_of(REFERENCE_CHUNK) {
            REFERENCE_CHUNK
        } else {
            prefill_chunk
        };
    let padding = if padding > padding_cap && padding.is_multiple_of(REFERENCE_CHUNK) {
        padding_cap
    } else {
        padding
    };
    let request = prefill_chunk
        .saturating_add(max_output_tokens)
        .saturating_add(1)
        .saturating_add(padding);
    let request = if request < window { request } else { window };
    let block = if block_positions == 0 {
        1
    } else {
        block_positions
    };
    request.div_ceil(block) as u64
}

/// **The positions the pool keeps for one long request beside the slots** (owner decision of
/// 2026-11-01): the slot count reserves room for one request of this many positions, not for one at
/// the whole declared window (262,144 on a Qwen 3.8 default), which cost a 24 GB card about five
/// slots. A request longer than the reserve is promised its blocks when the pool has them and waits
/// at the head of its queue until then (ADR-0055), instead of having room held for it.
pub const WHOLE_WINDOW_RESERVE_POSITIONS: usize = 16_384;

/// The reserve's positions, at most the whole window of `window` positions: what the caller counts in its pool's
/// blocks ([`PoolBlocks::request`]).
#[must_use]
pub const fn reserve_positions(window: usize) -> usize {
    if window < WHOLE_WINDOW_RESERVE_POSITIONS {
        window
    } else {
        WHOLE_WINDOW_RESERVE_POSITIONS
    }
}

/// **The blocks a slot count is weighed in** (ADR-0069 amendment of 2026-12-05): a pool of one lane in blocks of a
/// position's every row, as every count was; a pool laid out by lanes (a ring model's: Gemma 4) in lane blocks, a
/// request counted as the device promises it ([`crate::execute::request_blocks_of`]: each full lane its reach, each ring
/// at most its bound for the prompt word `W` its rings are cut for), and a pool the backend answered in blocks of a
/// position's every row as `L` lane blocks each. Counted as one lane, NVIDIA's Gemma 4 31B pair was cut for 5 seats of
/// 4,096 positions (every lane's whole window, 2,816 lane blocks a seat) where its ranks held 14,080 lane blocks and a
/// seat at that window is promised 1,546.
#[derive(Clone, Copy, Debug)]
pub struct PoolBlocks<'lanes> {
    block_positions: usize,
    lanes: Option<(&'lanes crate::execute::KvLanes, usize)>,
}

impl<'lanes> PoolBlocks<'lanes> {
    /// Blocks of `block_positions` positions, over `lanes` and their rings' word `W` where the pool is laid out by
    /// lanes.
    #[must_use]
    pub const fn new(
        block_positions: usize,
        lanes: Option<(&'lanes crate::execute::KvLanes, usize)>,
    ) -> Self {
        Self {
            block_positions,
            lanes,
        }
    }

    /// **The blocks a request reaching `positions` from position zero is promised.**
    #[must_use]
    pub fn request(&self, positions: usize) -> u64 {
        crate::execute::request_blocks_of(
            self.lanes.map(|(lanes, _)| lanes),
            self.lanes.map_or(0, |(_, word)| word),
            positions,
            self.block_positions.max(1),
        )
        .total() as u64
    }

    /// **A request of `blocks` blocks of a position's every row, in this count's blocks**: the positions those blocks
    /// cover, counted as [`Self::request`] counts them (a counted group's reference request is named in such blocks).
    #[must_use]
    pub fn request_of_whole_blocks(&self, blocks: u64) -> u64 {
        self.request(
            usize::try_from(blocks)
                .unwrap_or(usize::MAX)
                .saturating_mul(self.block_positions.max(1)),
        )
    }

    /// **A pool of `blocks` blocks of a position's every row, in this count's blocks**: `L` lane blocks each.
    #[must_use]
    pub fn of_whole_positions(&self, blocks: u64) -> u64 {
        blocks.saturating_mul(
            self.lanes
                .map_or(1, |(lanes, _)| lanes.lanes().len() as u64),
        )
    }

    /// **The blocks the smallest pool of one request reaching `reach` keeps past the whole-position blocks of `counted`
    /// positions**, in this count's blocks: the request as the device promises it ([`Self::request`]: a full lane its
    /// reach, each ring its bound) rounded up to whole extents of `extent` blocks (a device that backs its pool in extents
    /// maps no block past the last whole one), less the whole-position blocks a count of one lane charges for `counted`
    /// positions ([`Self::of_whole_positions`]), the floor's own count. Gemma 4 31B at a word of 1,024 and one request at
    /// one chunk and its padding (2,048 positions, `reach` and `counted` alike): 1,418 lane blocks, 1,536 in NVIDIA's
    /// extents of 256, where 128 whole blocks counted 1,408; one request of a whole window of 34,816 positions at a word of
    /// 256 beside those 128 whole blocks: 2,176 full-lane blocks and ten rings of 81, 3,072 in extents, 1,664 past them.
    /// Zero for a pool of one lane in extents of one block where `reach` is `counted`.
    #[must_use]
    pub fn floor_past_whole(&self, reach: usize, counted: usize, extent: u64) -> u64 {
        let extent = extent.max(1);
        let whole = self.of_whole_positions(counted.div_ceil(self.block_positions.max(1)) as u64);
        self.request(reach)
            .div_ceil(extent)
            .saturating_mul(extent)
            .saturating_sub(whole)
    }

    /// **The bytes the smallest pool of a pool laid out by lanes keeps past the smallest cache's whole blocks** (the
    /// coordinator's ruling of 2026-12-12, Gemma 4 31B's 8-bit release on one R9700: the floor's lone request reached two
    /// prompt chunks, so the split kept 28.5 GB of weights on the card, left a pool of 517 lane blocks and refused every
    /// request, a 2K prompt among them): one lone request reaching `reach` positions where the plan names one, else
    /// [`RING_FLOOR_PROMPT_POSITIONS`] and the chunk's padding and the top-up quantum
    /// ([`ring_floor_reach`]), counted as the device promises it (every sliding lane's ring at its bound for the word, every
    /// full lane its reach) in whole extents of `extent` blocks, less the whole blocks of `counted` positions the
    /// smallest cache already holds, at a lane block's bytes; never past the pool's own reach, `most_pool_bytes` (ABI 74;
    /// zero no bound), less those whole blocks' bytes. Zero for a pool of one lane, whose split is what it was.
    #[must_use]
    pub fn ring_floor_past_whole(
        &self,
        reach: Option<usize>,
        (chunk, counted): (usize, usize),
        extent: u64,
        whole_block_bytes: u64,
        most_pool_bytes: u64,
    ) -> u64 {
        if self.lanes.is_none() {
            return 0;
        }
        let past = self
            .floor_past_whole(reach.unwrap_or(ring_floor_reach(chunk)), counted, extent)
            .saturating_mul(self.block_bytes(whole_block_bytes));
        if most_pool_bytes == 0 {
            return past;
        }
        let whole = (counted.div_ceil(self.block_positions.max(1)) as u64)
            .saturating_mul(whole_block_bytes);
        past.min(most_pool_bytes.saturating_sub(whole))
    }

    /// **The bytes one of this count's blocks costs**, of a whole-position block's `whole_block_bytes`: a lane's share,
    /// `1 / L` of it (a model's lanes are cut to one width of rows, `KvRows::lanes`).
    #[must_use]
    pub fn block_bytes(&self, whole_block_bytes: u64) -> u64 {
        whole_block_bytes
            / self
                .lanes
                .map_or(1, |(lanes, _)| lanes.lanes().len().max(1) as u64)
    }
}

/// **The prompt a pool laid out by lanes keeps room for at its smallest** (the coordinator's ruling of 2026-12-12): a
/// lone request of a 2K prompt, so a start whose weights leave the card still answers one (its rings stay on the card,
/// so the smallest cache's two chunks of whole blocks hold no ring a prompt of more than one word needs).
pub const RING_FLOOR_PROMPT_POSITIONS: usize = 2_048;

/// **The positions the ring floor's lone request reaches** ([`PoolBlocks::ring_floor_past_whole`]): its prompt
/// ([`RING_FLOOR_PROMPT_POSITIONS`]), the prompt chunk's padding and the top-up quantum, as admission promises them.
#[must_use]
pub const fn ring_floor_reach(chunk: usize) -> usize {
    RING_FLOOR_PROMPT_POSITIONS
        .saturating_add(chunk)
        .saturating_add(crate::execute::TOP_UP_QUANTUM)
}

/// **The prompt words a pool of ring lanes may be cut for** (`tenta_pool_runtime::RING_PROMPT_WORDS`), widest first.
pub use tenta_pool_runtime::RING_PROMPT_WORDS;

/// **The word [`ring_prompt_word`] chose, and whether its pool holds the whole window.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingWord {
    /// The rows of one seat's prompt pass the rings are bound to.
    pub word: usize,
    /// Whether the plan at `word` holds one request of the whole served window beside one seat's rings; `false` where no
    /// word of the table does, and `word` is the narrowest, whose rings leave a request the most of the pool.
    pub holds_the_window: bool,
}

/// **The prompt word of a pool of ring lanes, chosen once at the start by its room** (the coordinator's order of
/// 2026-12-08: a request too big for the card waits or is served slower, never refused): the widest of `words` (widest
/// first, [`RING_PROMPT_WORDS`] up to the composition's pass) whose plan holds one request of the whole served window
/// beside one seat's rings (`holds(word)`: the plan at that word, its smallest pool that request counted as the device
/// promises it, [`PoolBlocks::floor_past_whole`]), else the narrowest. A function of the pool's room alone, never of a
/// request or a batch: the seal binds the rings to it for the server's life. `None` for no word.
///
/// # Errors
///
/// What `holds` refuses other than an answer.
pub fn ring_prompt_word<E>(
    words: &[usize],
    mut holds: impl FnMut(usize) -> Result<bool, E>,
) -> Result<Option<RingWord>, E> {
    for &word in words {
        if holds(word)? {
            return Ok(Some(RingWord {
                word,
                holds_the_window: true,
            }));
        }
    }
    Ok(words.last().map(|&word| RingWord {
        word,
        holds_the_window: false,
    }))
}

/// **The lanes each rank of a group of `ranks` lays its pool out by** (ADR-0069 amendment of 2026-12-05): a layered
/// shape's (Gemma 4's) pool shape by the shared rule a backend lays its pool by
/// ([`tenta_tensor_parallel::residency::layered_pool_shape`]: a sliced group's the model's, a rank's own cut otherwise),
/// its rows grouped by window
/// ([`tenta_pool_runtime::KvRows::lanes`]); the model's own lanes for one card and for a shape of one width. A group's
/// seats are counted in these, never in the model's (a rank's lanes may group otherwise than the model's, and counted in
/// the model's a group would see more than its rank's pool). `None` for a shape that states no rows.
///
/// # Errors
///
/// The shared rule's refusal of a rank's cut, or ranks whose lanes differ (they cut one table).
pub fn rank_lanes(
    shape: &tenta_core_types::ModelShape,
    ranks: usize,
) -> Result<Option<crate::execute::KvLanes>, tenta_tensor_parallel::residency::RankCutRefusal> {
    use tenta_tensor_parallel::residency::{RankCutRefusal, layered_pool_shape};
    let lanes_of = |shape: &tenta_core_types::ModelShape| {
        tenta_pool_runtime::KvRows::of(shape).map(|rows| rows.lanes())
    };
    if ranks < 2 || shape.kv_layout.is_none() {
        return Ok(lanes_of(shape));
    }
    let lanes = (0..ranks)
        .map(|rank| layered_pool_shape(shape, rank, ranks).map(|pooled| lanes_of(&pooled)))
        .collect::<Result<Vec<_>, _>>()?;
    match lanes.split_first() {
        Some((first, rest)) if rest.iter().all(|other| other == first) => Ok(first.clone()),
        _ => Err(RankCutRefusal::Layout),
    }
}

/// **The positions a block of the table of a group of `ranks` holds**, from the device's block `block` (its placement
/// capabilities'): a layered shape (Gemma 4's) cut in sequence slices lays its group's table in blocks of `16 · s`
/// positions, each rank its own sixteen rows of a block (ADR-0049 amendment of 2026-12-12, decision 1,
/// [`tenta_tensor_parallel::residency::layered_block_positions`]), so every count of a group's pool on the host (a
/// request's figure, the drafter's seat, a prefix's spill and store room) reads that block; `block` for one card, a shape
/// of one width, and a group every layer of which is cut by key heads.
#[must_use]
pub fn table_block_positions(
    shape: &tenta_core_types::ModelShape,
    ranks: usize,
    block: usize,
) -> usize {
    if ranks < 2 || shape.kv_layout.is_none() {
        return block;
    }
    let facts = tenta_tensor_parallel::residency::ShapeFacts::of_dense(shape);
    block * tenta_tensor_parallel::residency::layered_slices(&facts, ranks)
}

/// **The sequence slices of a group of `ranks` over the wire's shape** ([`table_block_positions`] as the placement reads
/// the shape, `ShapeFacts::of_abi`): a sliced group's table block is the device's times these; one where the shape does
/// not read (nothing is sliced then).
#[must_use]
pub fn table_slices(shape: &tenta_device::plugin::repr::ModelShapeRepr, ranks: usize) -> usize {
    tenta_tensor_parallel::residency::ShapeFacts::of_abi(
        shape,
        tenta_tensor_parallel::residency::ShardEngine::Dense,
    )
    .map_or(1, |facts| {
        tenta_tensor_parallel::residency::layered_slices(&facts, ranks)
    })
}

/// **The largest slot count in `1..=ceiling` whose pool holds a reference request a slot.**
///
/// `pool_at(s)` answers the blocks the pool would hold beside `s` slots — the card less the
/// weights, the working set the backend reports for `s` slots and the drafter of `s` slots — or
/// `None` where the backend answers no working set for `s` slots. The pool must also still hold one
/// request of `reserve_blocks` ([`reserve_positions`]: [`WHOLE_WINDOW_RESERVE_POSITIONS`], at most the
/// whole declared window `window_blocks`), so deriving more slots never takes away a long request
/// the pool held up to that length: on the pair at 262,144 positions a slot costs some 770 blocks,
/// and the thirty-four slots the reference requests alone allow would leave no room for one such
/// request. A request past the reserve waits for blocks rather than being refused.
/// The pool shrinks
/// as slots grow,
/// so the search is a bisection over a predicate that holds up to some count and fails past it;
/// one slot is always the answer when nothing larger holds, because a server holds at least one
/// request (a pool too small for even that is the served-window rule's refusal, unchanged).
/// `at_ceiling` names why the ceiling binds when it does.
///
/// # Errors
///
/// What `pool_at` refuses other than an unanswered count, and a ceiling of zero.
///
/// **Only for a backend that declares ABI 41 group 38 `SeatLifecycle` absent** (ADR-0067): every
/// seat of such a backend is provisioned at load, so the count is a memory decision made here. A
/// backend that hands seats out on demand never calls it.
pub fn fit_slots(
    ceiling: usize,
    at_ceiling: SlotStop,
    reference_blocks: u64,
    window_blocks: u64,
    reserve_blocks: u64,
    mut pool_at: impl FnMut(usize) -> io::Result<Option<u64>>,
) -> io::Result<SlotFit> {
    if ceiling == 0 {
        return Err(io::Error::other("a slot ceiling of none"));
    }
    let at_one = pool_at(1)?
        .ok_or_else(|| io::Error::other("the backend answered no working set for one slot"))?;
    // **One request at the whole window, or at what one slot's pool holds of it**: a card that
    // cannot hold the declared window even beside one slot serves the narrower window its pool
    // leaves (the served-window rule), and the slots are counted against that window, not refused
    // down to one (review M1)
    let whole = window_blocks.min(reserve_blocks).min(at_one);
    let holds = |slots: usize, pool: u64| {
        pool >= (slots as u64).saturating_mul(reference_blocks).max(whole)
    };
    let mut fit = SlotFit {
        slots: 1,
        stop: SlotStop::Memory,
        pool_blocks: at_one,
        pool_blocks_at_one: at_one,
        reference_blocks,
        window_blocks,
        ceiling,
        holds: false,
    };
    if !holds(1, at_one) {
        if ceiling == 1 {
            fit.stop = at_ceiling;
        }
        return Ok(fit);
    }
    fit.holds = at_one >= window_blocks;
    // `good` holds; everything past `bad` fails; `stop` is why `bad` fails.
    let mut good = 1;
    let mut bad = ceiling + 1;
    let mut stop = at_ceiling;
    while bad - good > 1 {
        let probe = good + (bad - good) / 2;
        match pool_at(probe)? {
            Some(pool) if holds(probe, pool) => {
                good = probe;
                fit.pool_blocks = pool;
            }
            Some(_) => {
                bad = probe;
                stop = SlotStop::Memory;
            }
            None => {
                bad = probe;
                stop = SlotStop::ModelLimit;
            }
        }
    }
    fit.slots = good;
    fit.stop = stop;
    Ok(fit)
}

#[cfg(test)]
mod tests {
    use super::{
        PoolBlocks, REFERENCE_CHUNK, RING_PROMPT_WORDS, RingWord, SLOT_CEILING, SlotStop,
        fit_slots, rank_lanes, reference_blocks, reserve_positions, ring_floor_reach,
        ring_prompt_word, table_block_positions,
    };

    /// A card of `room` blocks where each slot costs `per_slot` blocks of working set.
    fn card(room: u64, per_slot: u64) -> impl FnMut(usize) -> std::io::Result<Option<u64>> {
        move |slots| Ok(Some(room.saturating_sub(per_slot * slots as u64)))
    }

    /// **The count is the largest whose pool holds a reference request a slot**: on a card of
    /// 32,000 block-equivalents where a slot costs 300 and a request 272, fifty-five slots (55 ×
    /// 572 = 31,460) and not fifty-six. **Mutation caught:** a search that stops at the first
    /// failing probe, or that compares the pool with one request rather than one a slot.
    #[test]
    fn the_slots_are_the_largest_count_the_pool_serves() {
        let fit = fit_slots(
            SLOT_CEILING,
            SlotStop::Ceiling,
            272,
            0,
            0,
            card(32_000, 300),
        )
        .unwrap();
        assert_eq!(fit.slots, 55);
        assert_eq!(fit.stop, SlotStop::Memory);
        assert_eq!(fit.pool_blocks, 32_000 - 55 * 300);
        assert_eq!(fit.pool_blocks_at_one, 32_000 - 300);
        for slots in 1..=SLOT_CEILING {
            let pool = 32_000_u64.saturating_sub(300 * slots as u64);
            assert_eq!(pool >= slots as u64 * 272, slots <= 55, "{slots}");
        }
    }

    /// **A model whose slots cost nothing stops at the ceiling, and a tight card at one slot.**
    #[test]
    fn a_free_slot_stops_at_the_ceiling_and_a_full_card_at_one() {
        let fit = fit_slots(SLOT_CEILING, SlotStop::Ceiling, 100, 0, 0, card(1 << 20, 1)).unwrap();
        assert_eq!((fit.slots, fit.stop), (SLOT_CEILING, SlotStop::Ceiling));
        let fit = fit_slots(
            32,
            SlotStop::CompressedExchange,
            100,
            0,
            0,
            card(1 << 20, 1),
        )
        .unwrap();
        assert_eq!((fit.slots, fit.stop), (32, SlotStop::CompressedExchange));
        let fit = fit_slots(SLOT_CEILING, SlotStop::Ceiling, 100, 0, 0, card(150, 10)).unwrap();
        assert_eq!((fit.slots, fit.stop), (1, SlotStop::Memory));
        let fit = fit_slots(SLOT_CEILING, SlotStop::Ceiling, 100, 0, 0, card(50, 10)).unwrap();
        assert_eq!(
            (fit.slots, fit.stop),
            (1, SlotStop::Memory),
            "a pool short of one request"
        );
    }

    /// **The pool still holds one request at the whole window**: the pair at 262,144 positions,
    /// 35,396 blocks at one slot and 772 a slot more, keeps 16,401 blocks for one whole-window
    /// request, which is 25 slots, not the 34 the reference requests alone would give.
    /// **Mutation caught:** the whole window left out of the predicate.
    #[test]
    fn the_pool_keeps_one_whole_window_request() {
        let card = |slots: usize| Ok(Some(35_396_u64.saturating_sub(772 * (slots as u64 - 1))));
        let short = fit_slots(SLOT_CEILING, SlotStop::Ceiling, 289, 0, 0, card).unwrap();
        assert_eq!(short.slots, 34);
        let fit = fit_slots(SLOT_CEILING, SlotStop::Ceiling, 289, 16_401, 16_401, card).unwrap();
        assert_eq!((fit.slots, fit.stop), (25, SlotStop::Memory));
        assert!(
            fit.pool_blocks >= 16_401 && 35_396 - 772 * 25 < 16_401,
            "{fit:?}"
        );
    }

    /// **A 24 GB card keeps room for 16,384 positions, not the whole default window**: 3,300 blocks at
    /// one slot, 137 a slot more (a 27B seat: its recurrent state and its share of the pool), 49
    /// blocks a reference request, a window of 1,750 blocks. Held to the whole window the pool fits
    /// 12 slots; held to the 1,024 blocks of 16,384 positions, 17.
    /// **Mutation caught:** the reserve ignored (the whole window used again).
    #[test]
    fn a_24_gb_card_reserves_16k_positions_not_the_whole_window() {
        let card = |slots: usize| Ok(Some(3_300_u64.saturating_sub(137 * (slots as u64 - 1))));
        assert_eq!(reserve_positions(262_144).div_ceil(16), 1_024);
        assert_eq!(
            reserve_positions(1_600).div_ceil(16),
            100,
            "never past the window"
        );
        let old = fit_slots(SLOT_CEILING, SlotStop::Ceiling, 49, 1_750, 1_750, card).unwrap();
        let new = fit_slots(SLOT_CEILING, SlotStop::Ceiling, 49, 1_750, 1_024, card).unwrap();
        assert_eq!((old.slots, new.slots), (12, 17), "{old:?} {new:?}");
        assert!(
            new.pool_blocks >= 1_024 && 3_300 - 137 * 17 < 1_024 + 137,
            "{new:?}"
        );
    }

    /// **A declared pool the derived slots' windows cannot all address raises the count**: 512
    /// blocks over windows of 184 needs three slots, though two reference requests are all it holds.
    #[test]
    fn a_declared_pool_is_covered_by_the_slots_windows() {
        let fit = fit_slots(SLOT_CEILING, SlotStop::Ceiling, 184, 184, 184, |_| {
            Ok(Some(512))
        })
        .unwrap();
        assert_eq!(fit.slots, 2);
        let covered = fit.covering(512, 184);
        assert_eq!((covered.slots, covered.stop), (3, SlotStop::DeclaredPool));
        assert_eq!(
            fit.covering(300, 184).slots,
            2,
            "a pool two windows address keeps the fit"
        );
        assert_eq!(
            fit.covering(1 << 20, 1).slots,
            SLOT_CEILING,
            "never past the ceiling"
        );
    }

    /// **The start line names the figures the count was derived from.**
    #[test]
    fn the_start_line_names_the_fits_figures() {
        let fit = fit_slots(SLOT_CEILING, SlotStop::Ceiling, 97, 128, 128, |slots| {
            Ok(Some(
                (774 + 163 * 9_u64.saturating_sub(slots as u64)).min(1_038),
            ))
        })
        .unwrap();
        assert_eq!((fit.slots, fit.pool_blocks), (8, 937));
        assert_eq!(
            fit.line("q"),
            "tenta serve slots=8 stopped=memory ceiling=128 reference_blocks=97 window_blocks=128 \
             predicted_pool_blocks=937 predicted_pool_blocks_at_one_slot=1038 on_card=true model=q"
        );
    }

    /// **A count the backend answers no working set for is the model's limit.**
    #[test]
    fn an_unanswered_count_is_the_model_limit() {
        let fit = fit_slots(SLOT_CEILING, SlotStop::Ceiling, 10, 0, 0, |slots| {
            Ok((slots <= 12).then_some(1_000_000))
        })
        .unwrap();
        assert_eq!((fit.slots, fit.stop), (12, SlotStop::ModelLimit));
        assert!(fit_slots(SLOT_CEILING, SlotStop::Ceiling, 10, 0, 0, |_| Ok(None)).is_err());
        assert!(fit_slots(0, SlotStop::Ceiling, 10, 0, 0, card(1, 1)).is_err());
    }

    /// The rule the derivation had before the AMD change, kept here as the reference the unchanged
    /// backends are held to (the code `reference_blocks` had before the AMD change).
    fn the_rule_before(
        window: usize,
        max_output_tokens: usize,
        prefill_chunk: usize,
        padding: usize,
        block_positions: usize,
    ) -> u64 {
        let chunk = if prefill_chunk > 256 && prefill_chunk.is_multiple_of(256) {
            256
        } else {
            prefill_chunk
        };
        let padding = if padding > 256 && padding.is_multiple_of(256) {
            256
        } else {
            padding
        };
        let request = (chunk + max_output_tokens + 1 + padding).min(window);
        request.div_ceil(block_positions.max(1)) as u64
    }

    /// **A reference request is one chunk of prompt, the output ceiling and the padding, at most
    /// the window**, in whole blocks.
    #[test]
    fn a_reference_request_is_a_chunk_and_the_output_ceiling() {
        // 256 + 4096 + 1 positions and 256 of padding: 4,609 positions, 289 blocks of sixteen
        assert_eq!(
            reference_blocks(262_144, 4_096, 256, 256, 16, REFERENCE_CHUNK),
            289
        );
        // a window shorter than that: the window, which is all a fitted pool cuts a slot
        assert_eq!(
            reference_blocks(2_944, 4_096, 256, 256, 16, REFERENCE_CHUNK),
            2_944 / 16
        );
        assert_eq!(
            reference_blocks(8_192, 4_096, 2_048, 2_048, 16, REFERENCE_CHUNK),
            289
        );
        // a wide pass is sized by its grid: the slot count of a 1,024-row pass equals the 256 one
        assert_eq!(
            reference_blocks(262_144, 4_096, 1_024, 1_024, 16, REFERENCE_CHUNK),
            reference_blocks(262_144, 4_096, 256, 256, 16, REFERENCE_CHUNK)
        );
    }

    /// **Every backend but the AMD pair keeps the derivation it had** (CPU, Apple GPU, NVIDIA with
    /// its grid of 256: all `padding_cap = REFERENCE_CHUNK`): the function is equal to the previous
    /// rule on every combination of windows, output ceilings, chunks and paddings these servers run,
    /// the CPU's 256 chunk, the Apple 512-row pass, the NVIDIA 1,024-row pass and the AMD 2,048
    /// chunk included. **Mutation caught:** any change of the capped rule.
    #[test]
    fn the_other_backends_derive_exactly_as_before() {
        for window in [2_048, 2_944, 8_192, 16_384, 65_536, 262_144] {
            for output in [128, 256, 1_024, 4_096] {
                for chunk in [128, 256, 512, 1_024, 2_048] {
                    for padding in [0, 16, 128, 256, 512, 1_024, 2_048, 2_000] {
                        for block in [16, 128] {
                            assert_eq!(
                                reference_blocks(
                                    window,
                                    output,
                                    chunk,
                                    padding,
                                    block,
                                    REFERENCE_CHUNK
                                ),
                                the_rule_before(window, output, chunk, padding, block),
                                "{window} {output} {chunk} {padding} {block}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// **The AMD pair counts the padding admission promises** (`padding_cap = usize::MAX`): a
    /// 2,048-token padding makes the reference request 256 + 256 + 1 + 2,048 positions, 161 blocks
    /// where the window allows it and the window (128 blocks at 2,048 positions) where it does not,
    /// against the 49 blocks the cap derived. The result is equal, for every input, to the
    /// derivation of the build that measured it (`86fef0237`: the chunk capped at 256, the padding
    /// whole). **Mutation caught:** capping the AMD padding, or capping its chunk differently.
    #[test]
    fn the_amd_pair_counts_the_whole_padding() {
        assert_eq!(
            reference_blocks(2_048, 256, 2_048, 2_048, 16, usize::MAX),
            128
        );
        assert_eq!(
            reference_blocks(8_192, 256, 2_048, 2_048, 16, usize::MAX),
            161
        );
        assert_eq!(
            reference_blocks(8_192, 256, 2_048, 2_048, 16, REFERENCE_CHUNK),
            49
        );
        for window in [2_048, 8_192, 16_384, 262_144] {
            for output in [256, 4_096] {
                for chunk in [256_usize, 2_048] {
                    for padding in [256, 2_048, 2_000] {
                        let chunk_counted = if chunk > 256 && chunk.is_multiple_of(256) {
                            256
                        } else {
                            chunk
                        };
                        let request: usize = chunk_counted + output + 1 + padding;
                        let whole = request.min(window).div_ceil(16) as u64;
                        assert_eq!(
                            reference_blocks(window, output, chunk, padding, 16, usize::MAX),
                            whole,
                            "{window} {output} {chunk} {padding}"
                        );
                    }
                }
            }
        }
    }

    /// **The slot count of the AMD pair with the DFlash 2 drafter keeps every measured client
    /// count seated, and its pool promises them all** (the measured start lines, 2026-11-06): the
    /// memory-fitted pool is 3,973 blocks at 79 slots and loses a drafter ring of 354 blocks a
    /// slot (94.37 MB over 266,326 B), and a fitted pool is never cut past every slot's whole
    /// window. The 49-block reference derived 79 slots and a pool that promises 31 requests of the
    /// window; the real promise derives fewer slots, at least the 58 the previous binary ran, each
    /// with its blocks, so 8, 16 and 32 clients are all promised at once.
    #[test]
    fn the_amd_pair_slot_count_is_derived_for_the_promised_request() {
        let window_blocks = 128_u64;
        let pool_at = |slots: usize| -> std::io::Result<Option<u64>> {
            let memory = (3_973_i64 + 354 * (79 - slots as i64)).max(0) as u64;
            Ok(Some(memory.min(slots as u64 * window_blocks)))
        };
        let derive = |reference: u64| {
            fit_slots(
                SLOT_CEILING,
                SlotStop::Ceiling,
                reference,
                window_blocks,
                reserve_positions(window_blocks as usize * 16).div_ceil(16) as u64,
                pool_at,
            )
            .unwrap()
        };
        let capped = derive(reference_blocks(
            2_048,
            256,
            2_048,
            2_048,
            16,
            REFERENCE_CHUNK,
        ));
        assert_eq!(capped.slots, 79, "the cap's derivation");
        assert!(
            capped.pool_blocks / window_blocks < 32,
            "and its pool promises fewer than 32 requests of the window"
        );
        let fixed = derive(reference_blocks(2_048, 256, 2_048, 2_048, 16, usize::MAX));
        assert!((58..=70).contains(&fixed.slots), "{}", fixed.slots);
        assert!(fixed.pool_blocks >= fixed.slots as u64 * window_blocks);
        for clients in [8_u64, 16, 32] {
            assert!(fixed.slots as u64 >= clients);
            assert!(fixed.pool_blocks >= clients * window_blocks, "{clients}");
        }
    }

    /// **A ring model's slots are counted in lane blocks** (NVIDIA's Gemma 4 31B pair at 4,096 positions, 2026-12-07: 5
    /// seats where its ranks held 14,080 lane blocks): the 31B's eleven lanes (ten rings of a 1,024 window, one full lane)
    /// with rings cut for a word of 1,024 rows promise a request of the window 256 full-lane blocks and 129 a ring,
    /// 1,546, where one lane counted 256. On a pair whose ranks hold 1,536 blocks of a position's every row less one a
    /// slot, one lane derives the 5 seats served and the lanes 10.
    ///
    /// **Mutation caught:** the pool left in blocks of a position's every row (one seat), or the rings counted at their
    /// whole reach (no `W`: 2,816 blocks a seat, 5 seats).
    #[test]
    fn a_ring_models_slots_are_counted_in_lane_blocks() {
        let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .into_iter()
            .nth(3)
            .expect("31B");
        let lanes = tenta_pool_runtime::KvRows::of(&shape)
            .expect("its rows")
            .lanes();
        assert_eq!(lanes.lanes().len(), 11);
        assert_eq!(
            lanes
                .lanes()
                .iter()
                .filter(|lane| lane.window == Some(1_024))
                .count(),
            10
        );
        let window = 4_096;
        let one = PoolBlocks::new(16, None);
        let laned = PoolBlocks::new(16, Some((&lanes, 1_024)));
        assert_eq!((one.request(window), laned.request(window)), (256, 1_546));
        assert_eq!(
            (
                one.of_whole_positions(1_536),
                laned.of_whole_positions(1_536)
            ),
            (1_536, 16_896)
        );
        let fit = |blocks: PoolBlocks<'_>| {
            let reference = blocks.request(
                reference_blocks(window, 4_096, 1_024, 1_024, 16, REFERENCE_CHUNK) as usize * 16,
            );
            let whole = blocks.request(window);
            fit_slots(
                SLOT_CEILING,
                SlotStop::Ceiling,
                reference,
                whole,
                blocks.request(reserve_positions(window)),
                |slots| {
                    Ok(Some(
                        blocks
                            .of_whole_positions(1_536 - slots as u64)
                            .min(whole * slots as u64),
                    ))
                },
            )
            .expect("a fit")
        };
        assert_eq!(fit(one).slots, 5, "one lane: every lane's whole window");
        let counted = fit(laned);
        assert_eq!((counted.slots, counted.stop), (10, SlotStop::Memory));
        assert_eq!(fit(PoolBlocks::new(16, Some((&lanes, 0)))).slots, 5, "no W");
    }

    /// **A group's seats are counted in its rank's lanes, by the shared rule's cut** (the review of 57839e55d, its High;
    /// ADR-0049 amendment of 2026-12-12): a pair that cuts every layer in sequence slices (E2B's one key head a kind, the
    /// 12B's one full key head) holds every key head over its every second block, so its rank's lanes are one card's (the
    /// table's block is twice as wide, `table_block_positions`); the pairs that split every layer by key heads (E4B's, the
    /// 31B's) lay their ranks' pools out by the model's lanes (eleven for the 31B, seven for E4B, their rows halved
    /// alike); a shape of one width is its own.
    ///
    /// **Mutation caught:** the rule cut for one card (the 31B or a shape of one width changed), or a sliced pair's rank
    /// counted with a share of its key heads.
    #[test]
    fn a_groups_seats_are_counted_in_its_ranks_lanes() {
        let shapes: Vec<_> = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .into_iter()
            .map(|(shape, _)| shape)
            .collect();
        let (e2b, e4b, twelve, thirty_one) = (shapes[0], shapes[1], shapes[2], shapes[3]);
        let lanes = |shape, ranks| {
            rank_lanes(&shape, ranks)
                .expect("a rank's cut")
                .expect("its rows")
        };
        // (a pair that cuts every layer in sequence slices caches every key head on each rank over its every second
        // block: its rank's rows, and so its lanes, are one card's; its table's block is twice as wide)
        for sliced in [e2b, twelve] {
            assert_eq!(lanes(sliced, 2), lanes(sliced, 1));
        }
        // (the 12B pair cuts its sliding layers by key heads but its full layers in two slices: its pool is still laid
        // by the model's rows, the lanes its backend allocates, `residency::layered_pool_shape`)
        let model_lanes = tenta_pool_runtime::KvRows::of(&twelve)
            .expect("its rows")
            .lanes();
        for ranks in [2, 4, 8] {
            if let Ok(Some(counted)) = rank_lanes(&twelve, ranks) {
                assert_eq!(counted, model_lanes, "the 12B group of {ranks}");
            }
        }
        assert_eq!(lanes(thirty_one, 2), lanes(thirty_one, 1));
        assert_eq!(lanes(thirty_one, 2).lanes().len(), 11);
        assert_eq!(lanes(e4b, 2).lanes().len(), 7);
        let one_width = tenta_core_types::ModelShape {
            kv_layout: None,
            ..thirty_one
        };
        assert_eq!(rank_lanes(&one_width, 2), rank_lanes(&one_width, 1));
    }

    /// **A sliced group's table block is `16 · s`** (ADR-0049 amendment of 2026-12-12): E2B's and the 12B's pairs count
    /// their pool in blocks of 32 positions, E2B's group of four in 64; E4B's and the 31B's pairs, one card and a shape of
    /// one width keep the device's 16.
    ///
    /// **Mutation caught:** a group's pool counted in the device's block where its table's is wider (a request's figure
    /// twice the device's promise), or a key-head group's block widened.
    #[test]
    fn a_sliced_groups_table_block_is_sixteen_times_its_slices() {
        let shapes: Vec<_> = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .into_iter()
            .map(|(shape, _)| shape)
            .collect();
        let (e2b, e4b, twelve, thirty_one) = (shapes[0], shapes[1], shapes[2], shapes[3]);
        assert_eq!(table_block_positions(&e2b, 2, 16), 32);
        assert_eq!(table_block_positions(&e2b, 4, 16), 64);
        assert_eq!(table_block_positions(&twelve, 2, 16), 32);
        assert_eq!(table_block_positions(&e4b, 2, 16), 16);
        assert_eq!(table_block_positions(&thirty_one, 2, 16), 16);
        assert_eq!(table_block_positions(&e2b, 1, 16), 16);
        let one_width = tenta_core_types::ModelShape {
            kv_layout: None,
            ..e2b
        };
        assert_eq!(table_block_positions(&one_width, 2, 16), 16);
    }

    /// **The smallest pool of a ring model is counted as the device promises and backs it** (NVIDIA's Gemma 4 31B on one
    /// 3090, 2026-12-07: a window cut to the floor's 128 whole blocks left 1,280 backed lane blocks and answered nothing):
    /// one request at one prompt chunk of 1,024 and its padding of a chunk (2,048 positions) is 128 full-lane blocks and
    /// each of the ten rings at the smaller of its reach and its bound for that word (128 of 129), 1,408 lane blocks, the
    /// 128 whole blocks' own count; one position past it reaches a ring's bound. NVIDIA backs whole extents of 256, so the
    /// floor is 1,536. The seat a counted exception weighs is one cut of the engine's grid and its padding (512 positions),
    /// 352 lane blocks.
    ///
    /// **Mutation caught:** the rings counted past their bound or at their whole reach, the extent rounded down, or the
    /// floor taken from the whole blocks alone (zero past them in extents of 256).
    #[test]
    fn a_ring_models_smallest_pool_is_counted_in_lane_blocks_and_whole_extents() {
        let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .into_iter()
            .nth(3)
            .expect("31B");
        let lanes = tenta_pool_runtime::KvRows::of(&shape)
            .expect("its rows")
            .lanes();
        let laned = PoolBlocks::new(16, Some((&lanes, 1_024)));
        assert_eq!(laned.request(2_048), 1_408);
        assert_eq!(laned.request(2_049), 129 + 10 * 129);
        assert_eq!(laned.request(4_096), 256 + 10 * 129);
        assert_eq!(laned.of_whole_positions(128), 1_408);
        assert_eq!(laned.floor_past_whole(2_048, 2_048, 1), 0);
        // (past its rings' bound a request is promised fewer lane blocks than its whole blocks count)
        assert_eq!(laned.floor_past_whole(4_096, 4_096, 1), 0);
        assert_eq!(laned.floor_past_whole(2_048, 2_048, 256), 1_536 - 1_408);
        assert_eq!(
            PoolBlocks::new(16, None).floor_past_whole(2_048, 2_048, 1),
            0
        );
        // (a whole window of 34,816 positions at a word of 256, beside the floor's 128 whole blocks)
        let narrow = PoolBlocks::new(16, Some((&lanes, 256)));
        assert_eq!(narrow.request(34_816), 2_176 + 10 * 81);
        assert_eq!(narrow.floor_past_whole(34_816, 2_048, 256), 3_072 - 1_408);
        assert_eq!(laned.block_bytes(11 * 1_310_720), 1_310_720);
        // (a counted exception's seat, one cut of the engine's 256 grid and its padding: `placement::smallest_promise_blocks`'
        // 32 whole blocks)
        assert_eq!(laned.request_of_whole_blocks(32), 352);
    }

    /// **The smallest pool of a ring model holds one lone 2K prompt** (the coordinator's ruling of 2026-12-12, Gemma 4 31B's
    /// 8-bit release on one R9700, whose split left 517 lane blocks and refused every request): at AMD's prompt word and
    /// chunk of 256 the floor's request reaches 2,048 positions, a chunk's padding and the 256-position quantum (2,560):
    /// 160 full-lane blocks and ten rings at their bound for the word (81 each), 970 lane blocks, of which the smallest
    /// cache's two chunks of whole blocks (32, 352 lane blocks) are already counted, so 618 lane blocks past them, at a
    /// lane block's bytes; a reach the plan names is that reach's; the pool's own reach caps it; and a pool of one lane
    /// (every model that is not Gemma 4) keeps nothing past its whole blocks, so its split does not move.
    ///
    /// **Mutation caught:** the floor's request at two chunks again (a 2K prompt's rings and full lane uncounted), the cap
    /// of `most_pool_bytes` dropped or taken over the whole blocks too, or a pool of one lane given a floor.
    #[test]
    fn a_ring_models_smallest_pool_holds_one_lone_2k_prompt() {
        let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .into_iter()
            .nth(3)
            .expect("31B");
        let lanes = tenta_pool_runtime::KvRows::of(&shape)
            .expect("its rows")
            .lanes();
        let laned = PoolBlocks::new(16, Some((&lanes, 256)));
        assert_eq!(ring_floor_reach(256), 2_560);
        assert_eq!(laned.request(2_560), 160 + 10 * 81);
        let lane_bytes = 1_310_720_u64;
        let whole = 11 * lane_bytes;
        assert_eq!(
            laned.ring_floor_past_whole(None, (256, 512), 1, whole, 0),
            (970 - 352) * lane_bytes
        );
        // (where the plan names a reach, that reach's request: a whole window of 34,816 positions)
        assert_eq!(
            laned.ring_floor_past_whole(Some(34_816), (256, 512), 1, whole, 0),
            (2_176 + 810 - 352) * lane_bytes
        );
        // (never past the pool's own reach, less the whole blocks the smallest cache holds)
        assert_eq!(
            laned.ring_floor_past_whole(None, (256, 512), 1, whole, 32 * whole + 100 * lane_bytes),
            100 * lane_bytes
        );
        // (a pool of one lane: nothing past its whole blocks, whatever the reach)
        let plain = PoolBlocks::new(16, None);
        assert_eq!(
            plain.ring_floor_past_whole(None, (256, 512), 1, whole, 0),
            0
        );
        assert_eq!(
            plain.ring_floor_past_whole(Some(34_816), (256, 512), 256, whole, 0),
            0
        );
    }

    /// **A ring pool's prompt word is the widest whose plan holds the whole window, else the narrowest** (the 31B on one
    /// 3090 at 34,816 positions, 2026-12-08: no word's pool holds a whole window's 2,176 full-lane blocks beside one seat's
    /// rings, so the rings are cut for 256, where they leave a request the most of the pool), each word asked once, widest
    /// first, and nothing asked past the first that holds; a refusal of the plan is the answer.
    ///
    /// **Mutation caught:** the narrowest taken where a wider word holds, the widest kept where none holds, or a word asked
    /// past the one chosen.
    #[test]
    fn a_ring_pools_prompt_word_is_the_widest_that_holds_the_window_else_the_narrowest() {
        let asked = std::cell::RefCell::new(Vec::new());
        let ask = |holding: &'static [usize]| {
            asked.borrow_mut().clear();
            ring_prompt_word(&RING_PROMPT_WORDS, |word| {
                asked.borrow_mut().push(word);
                Ok::<_, ()>(holding.contains(&word))
            })
            .expect("an answer")
        };
        assert_eq!(
            ask(&[1_024, 512, 256]),
            Some(RingWord {
                word: 1_024,
                holds_the_window: true
            })
        );
        assert_eq!(*asked.borrow(), [1_024]);
        assert_eq!(
            ask(&[512, 256]),
            Some(RingWord {
                word: 512,
                holds_the_window: true
            })
        );
        assert_eq!(*asked.borrow(), [1_024, 512]);
        assert_eq!(
            ask(&[]),
            Some(RingWord {
                word: 256,
                holds_the_window: false
            })
        );
        assert_eq!(*asked.borrow(), RING_PROMPT_WORDS);
        assert_eq!(
            ring_prompt_word(&[256], |_| Ok::<_, ()>(false)).expect("an answer"),
            Some(RingWord {
                word: 256,
                holds_the_window: false
            })
        );
        assert_eq!(
            ring_prompt_word(&[], |_| Ok::<_, ()>(true)).expect("an answer"),
            None
        );
        assert_eq!(
            ring_prompt_word(&RING_PROMPT_WORDS, |_| Err("unread")),
            Err("unread")
        );
    }
}
