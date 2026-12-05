// =============================================================================
// File: kv_extents.rs
// Description: The arithmetic of a key/value pool backed in extents of a device's one byte budget (ADR-0069 step 2b-0, moved from AMD's kv_budget.rs): the extents and the blocks they hand out, an extent's size under a budget, its charge, the host store's extents, the pool's layout in extents and pieces, a promise's and a reach's room, a span's and a member's range; every device constant an argument.
// Example: let laid = layout_under(&constants, Some(p), geometry, layers, block, (fit, slack), store, records);
// =============================================================================

//! **Pure arithmetic, no device.** Every function here is a function of its arguments: the pool's
//! shape, the budget, and the device's constants ([`ExtentConstants`], AMD's row its constant
//! tables verbatim), so the shared pool manager (ADR-0069) and every backend that backs its pool in
//! extents cut the same figures from the same inputs. The code moved from AMD's
//! `kernels/schedule/kv_budget.rs` with no change of arithmetic; AMD calls it in place.

use crate::{BlockTable, CacheGeometry};

/// **The device constants the extent arithmetic reads** (one row a device; AMD's row is its
/// `KV_EXTENT_BYTES`, `DEVICE_ALLOCATION_GRANULE_BYTES`, `PAGE_BYTES`, `KV_BLOCK_POSITIONS`,
/// `MOST_POOL_PIECES` and `EXTENTS_IN_P`).
///
/// **`extent_bytes` is a layout's target, not every arena's extent.** Only the layout functions
/// that cut a pool the way AMD cuts it read it ([`extent_bytes_for`], [`extent_blocks_of`],
/// [`layout_under`]): there an extent is a whole number of blocks the same in every arena
/// ([`KvExtents::extent_blocks`]), about `extent_bytes` in the widest one, so each arena's extent
/// is its own blocks' bytes. A device that cuts its extents otherwise (NVIDIA: whole granules of
/// each pool's growable extent, which hold [`KvExtents::extent_blocks`] whole blocks and a
/// remainder of a block's part, so a block can cross an extent's edge) states its [`KvExtents`]
/// and each arena's extent bytes itself; the shared pool reads the arenas' own extents and the charge passed in, so
/// no single extent size is assumed by it (ADR-0069 step 2b-2, the 3090's §6.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtentConstants {
    /// The bytes of one extent in the widest arena: what one map places at the default budget.
    pub extent_bytes: u64,
    /// The device's allocation granule: a map is charged in whole granules.
    pub granule: u64,
    /// The host page: every arena's extent is whole pages.
    pub page_bytes: u64,
    /// Positions a block holds.
    pub block_positions: usize,
    /// The most pieces a pool may place (the memory plan's M6).
    pub most_pieces: u64,
    /// The extents of every arena a budget should hold at least: the backing and the give-backs
    /// move in extents, so a budget of a few extents is cut finer than one of thousands.
    pub extents_in_p: u64,
}

/// **The blocks a seat's promise can really be backed for** under the one byte budget, once a
/// backing for it stopped short: the table's room (its backed free blocks and the host store's free
/// blocks, less every other region's unmapped promise), less the blocks of the backed extents the
/// seat's own records will take back.
///
/// `reachable` is what the budget can hand out now (its free bytes and the spare records it gives
/// back first); `records` the bytes of the records the seat will still take and does not hold (its
/// recurrent state, its verify shadow, its drafter ring), all in whole granules; `extent_bytes`
/// what one extent of every arena holds of the budget. Where the records need more than `reachable`
/// holds, they take the bytes of whole backed extents (the engine's `give_back_kv_for` gives an
/// extent back whole), so the room loses those extents' blocks. **The room never grows past the
/// backed extents**: the backing that stopped short already took every extent the budget's bytes
/// map, so bytes still free are short of one extent, or the card refused a map the budget granted,
/// and either way no more extent can be backed for the promise.
#[must_use]
pub fn promise_room(
    extents: &KvExtents,
    table_room: usize,
    reachable: u64,
    records: u64,
    extent_bytes: u64,
) -> usize {
    if reachable >= records {
        return table_room;
    }
    let backed = extents.backed.min(extents.extents);
    let short =
        usize::try_from((records - reachable).div_ceil(extent_bytes.max(1))).unwrap_or(usize::MAX);
    let taken = extents.limit(backed) - extents.limit(backed.saturating_sub(short));
    table_room.saturating_sub(taken)
}

/// **The top extents a give-back of `short` bytes past the budget's free bytes takes**, each
/// `extent_bytes` of the budget: enough to cover them, and one at least (a map the budget would
/// grant but the card refused still wants room).
#[must_use]
pub fn extents_for_bytes(short: u64, extent_bytes: u64) -> usize {
    usize::try_from(short.div_ceil(extent_bytes.max(1)))
        .unwrap_or(usize::MAX)
        .max(1)
}

/// **How the key/value pool is backed**: blocks an extent holds (the same in every arena), the
/// blocks of slack a kernel reads past the last block, the extents an arena spans and how many of
/// them are backed now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvExtents {
    pub extent_blocks: usize,
    pub slack_blocks: usize,
    pub extents: usize,
    pub pool_blocks: usize,
    pub backed: usize,
    /// **The host tier's extents** (the memory plan's section 3.6b), after the card's in every
    /// arena, placed in host memory at the cut; zero for a pool without one.
    pub host_extents: usize,
}

impl KvExtents {
    /// **The blocks the table may hand out with `backed` extents**: every block whose bytes and the
    /// slack read past it lie in backed extents, at most the pool.
    #[must_use]
    pub const fn limit(&self, backed: usize) -> usize {
        let blocks = (backed * self.extent_blocks).saturating_sub(self.slack_blocks);
        if blocks < self.pool_blocks {
            blocks
        } else {
            self.pool_blocks
        }
    }

    /// The extents backing `blocks` blocks takes (the slack past them included).
    #[must_use]
    pub const fn extents_for(&self, blocks: usize) -> usize {
        let wanted = (blocks + self.slack_blocks).div_ceil(self.extent_blocks);
        if wanted < self.extents {
            wanted
        } else {
            self.extents
        }
    }
}

/// **The most pieces the pool can place** in arenas of `arenas` spans of `span` bytes each backed
/// in extents of at most `extent` bytes, beside `records` records: the bound the memory plan's M6
/// asks for (each piece is a KFD object and a mapping of the process).
#[must_use]
pub const fn pool_pieces(arenas: u64, span: u64, extent: u64, records: u64) -> u64 {
    arenas * span.div_ceil(extent) + records
}

/// **The host tier a store of `store_bytes` holds** (the memory plan's section 3.6b, plan role
/// `kv-host-store`): whole extents of every arena (`layers` key arenas of `extent_bytes[0]` and as
/// many value arenas of `extent_bytes[1]`), and the blocks they hold less the `slack_blocks` a
/// kernel reads past the last one, at most `most_blocks`. `(extents, blocks)`, `(0, 0)` for a store
/// that holds no block.
#[must_use]
pub fn host_tier(
    store_bytes: u64,
    layers: usize,
    extent_bytes: [u64; 2],
    extent_blocks: usize,
    slack_blocks: usize,
    most_blocks: usize,
) -> (usize, usize) {
    let per_extent = layers as u64 * (extent_bytes[0] + extent_bytes[1]);
    if per_extent == 0 {
        return (0, 0);
    }
    let mut extents = usize::try_from(store_bytes / per_extent).unwrap_or(usize::MAX);
    // never more extents than the blocks it may address need
    let most_extents = (most_blocks + slack_blocks).div_ceil(extent_blocks.max(1));
    extents = extents.min(most_extents);
    let blocks = (extents * extent_blocks)
        .saturating_sub(slack_blocks)
        .min(most_blocks);
    if blocks == 0 {
        (0, 0)
    } else {
        (extents, blocks)
    }
}

/// **The widest arena's bytes of one extent under a budget of `budget` bytes over `arenas` key and
/// value arenas**: the largest power of two at most `budget / (arenas * `extents_in_p`)`, at most
/// the constants' `extent_bytes` and at least one allocation granule; the constants' `extent_bytes`
/// for a pool without a budget. A budget of 8.6 GB or more over 32 arenas keeps the constants'
/// `extent_bytes`.
#[must_use]
pub fn extent_bytes_for(constants: &ExtentConstants, budget: Option<u64>, arenas: u64) -> u64 {
    let granule = constants.granule;
    let Some(budget) = budget else {
        return constants.extent_bytes;
    };
    let share = budget / arenas.max(1).saturating_mul(constants.extents_in_p);
    if share >= constants.extent_bytes {
        return constants.extent_bytes;
    }
    if share < granule {
        return granule;
    }
    1u64 << (63 - share.leading_zeros())
}

/// **The blocks of one extent whose widest arena takes `widest` bytes** (one block at least), every
/// arena's extent whole pages: the constants' `extent_bytes` rounds up to whole pages (the default
/// extent, as it always was); a shrunken extent rounds **down**, so no arena's extent passes the
/// granules it was cut for (the budget charges a map in whole granules: 126 blocks of 16,640 bytes
/// rounded up to 128 pass 2 MiB by a page and are charged two granules an arena), and up from one
/// block only where no fewer blocks are whole pages.
#[must_use]
pub fn extent_blocks_of(constants: &ExtentConstants, block_bytes: &[u64], widest: u64) -> usize {
    let largest = block_bytes.iter().copied().max().unwrap_or(1).max(1);
    let whole = |blocks: usize| {
        block_bytes
            .iter()
            .all(|bytes| (blocks as u64 * bytes).is_multiple_of(constants.page_bytes))
    };
    let mut blocks = usize::try_from(widest / largest).unwrap_or(1).max(1);
    if widest < constants.extent_bytes {
        let mut down = blocks;
        while down > 1 && !whole(down) {
            down -= 1;
        }
        if whole(down) {
            return down;
        }
    }
    while !whole(blocks) {
        blocks += 1;
    }
    blocks
}

/// **What one extent of every one of `layers` key and value arenas charges the budget**: each
/// arena's extent of `per_extent` blocks of `block` bytes in whole allocation granules, as the
/// budget grants a map.
#[must_use]
pub fn one_extent_charge(
    constants: &ExtentConstants,
    layers: usize,
    block: [u64; 2],
    per_extent: usize,
) -> u64 {
    let granule = constants.granule;
    layers as u64
        * block
            .iter()
            .map(|bytes| (per_extent as u64 * bytes).div_ceil(granule) * granule)
            .sum::<u64>()
}

/// **The most positions one encode request reserves at once**, for every device: an encoder's seat
/// holds nothing between passes, and its encode reserves a group's positions before its pass runs
/// and gives them back after it. `packed` is the most positions the device's packed group writes
/// (AMD: two passes); `window` the seat's window (zero: none); `block_positions` the device's block.
///
/// - A bidirectional encoder reads an input whole in one pass: the packed bound under the window.
/// - A causal encoder with no continuation reader (Jina v5, the Qwen3 rerankers) runs a long input
///   over the whole window, in passes of the device's own grid: the window.
/// - A model that decodes (`continues`: its single-row pass has a reader) grows a block at a time:
///   `None`.
///
/// Whole blocks, never a function of the batch.
#[must_use]
pub const fn encode_request_positions(
    block_positions: usize,
    bidirectional: bool,
    continues: bool,
    packed: usize,
    window: usize,
) -> Option<usize> {
    let most = if bidirectional {
        if window == 0 || window > packed {
            packed
        } else {
            window
        }
    } else if !continues {
        if window == 0 { packed } else { window }
    } else {
        return None;
    };
    Some(most.next_multiple_of(block_positions))
}

/// **The extents of every arena one request needs backed at once**: one for a model whose request
/// grows a block at a time (it decodes, and waits for its next block); for an encoder, whose seat
/// holds nothing between passes and whose encode reserves a group's positions before its pass runs
/// ([`encode_request_positions`]), the extents that
/// hand out that many blocks with the slack a kernel reads past the last ([`KvExtents::limit`]).
#[must_use]
pub fn extents_of_one_request(
    constants: &ExtentConstants,
    extents: &KvExtents,
    request_positions: Option<usize>,
) -> usize {
    request_positions.map_or(1, |positions| {
        positions
            .div_ceil(constants.block_positions)
            .saturating_add(extents.slack_blocks)
            .div_ceil(extents.extent_blocks.max(1))
            .max(1)
    })
}

/// **The rows `budget` backs in whole charged extents**: the extents of `per_extent` blocks its
/// bytes pay for (each charged [`one_extent_charge`]) less the `slack_blocks` read past the last,
/// one block at least.
#[must_use]
pub fn charged_range_blocks(
    constants: &ExtentConstants,
    budget: u64,
    layers: usize,
    block: [u64; 2],
    per_extent: usize,
    slack_blocks: usize,
) -> usize {
    let extents = budget / one_extent_charge(constants, layers, block, per_extent).max(1);
    usize::try_from(extents)
        .unwrap_or(usize::MAX)
        .saturating_mul(per_extent)
        .saturating_sub(slack_blocks)
        .max(1)
}

/// **The least a one-budget pool must hold to serve one request**: the KV ring's banks, one state
/// record (a model whose seats fold a recurrence), and the key and value extents one request needs
/// backed at once (`one_request_extents`: one extent of every arena, or an encoder's
/// [`extents_of_one_request`] of them), each in whole granules. `None` where `budget` holds them,
/// else the bytes it lacks.
#[must_use]
pub fn budget_short_of_one_request(
    constants: &ExtentConstants,
    budget: u64,
    ring: u64,
    record: u64,
    one_request_extents: u64,
) -> Option<u64> {
    let granule = constants.granule;
    let needed = ring + record.div_ceil(granule) * granule + one_request_extents;
    (budget < needed).then(|| needed - budget)
}

/// **The pool's layout under `budget`**: `lay_out` at [`extent_bytes_for`]'s extent, doubled
/// while the pieces it places pass the constants' `most_pieces` and the extent is under the
/// constants' `extent_bytes` (the caller refuses a layout still past them).
#[allow(clippy::too_many_arguments)] // the pool's shape as AMD's cut names it, beside the constants
pub fn layout_under(
    constants: &ExtentConstants,
    budget: Option<u64>,
    geometry: CacheGeometry,
    layers: usize,
    block: [u64; 2],
    pool: (usize, usize),
    host_store: u64,
    record_slots: usize,
) -> BudgetLayout {
    let mut widest = extent_bytes_for(constants, budget, 2 * layers as u64);
    let (fit, slack_blocks) = pool;
    loop {
        let per_extent = extent_blocks_of(constants, &block, widest);
        // **a budget cut finer than the constants' `extent_bytes` reaches no further than it
        // backs**: the card's range is at most the rows `P` backs in whole charged extents
        // ([`charged_range_blocks`]), a function of `P` and the shape alone (so the members of a
        // group agree), and the pieces of a small budget's extents over a card's whole fit stay
        // few; a default budget keeps the card's fit
        let pool = match budget {
            Some(budget) if widest < constants.extent_bytes => (
                fit.min(charged_range_blocks(
                    constants,
                    budget,
                    layers,
                    block,
                    per_extent,
                    slack_blocks,
                )),
                slack_blocks,
            ),
            _ => (fit, slack_blocks),
        };
        let laid = lay_out(
            geometry,
            layers,
            block,
            pool,
            per_extent,
            host_store,
            record_slots,
        );
        if laid.pieces <= constants.most_pieces || widest >= constants.extent_bytes {
            return laid;
        }
        widest *= 2;
    }
}

/// What `lay_out` answers: the pool's extents at one extent size.
pub struct BudgetLayout {
    pub per_extent: usize,
    pub extents: usize,
    pub host_table: Option<BlockTable>,
    pub host_extents: usize,
    /// The store slots the host extents hold (the table gets its store once they are registered).
    pub host_blocks: usize,
    pub pool: usize,
    pub spans: [u64; 2],
    pub pieces: u64,
}

/// **The pool's extents at `per_extent` blocks an extent**: the card's extents over `pool` blocks
/// and their slack, then the host store after them (the memory plan's section 3.6b): store ids from
/// the card's last extent's end on, so the store's first slot is the first block of its first
/// extent in every arena. The table is cut over every card id up to there, at most what the
/// geometry addresses: where that is short of the card's last extent the card keeps one extent
/// fewer, and the limit keeps the card's ids past the pool out of reach. Answers the pieces the
/// layout places.
fn lay_out(
    geometry: CacheGeometry,
    layers: usize,
    block: [u64; 2],
    (pool, slack_blocks): (usize, usize),
    per_extent: usize,
    host_store: u64,
    record_slots: usize,
) -> BudgetLayout {
    let mut extents = (pool + slack_blocks).div_ceil(per_extent).max(1);
    let mut host_table = None;
    let mut host_extents = 0;
    let mut host_blocks = 0;
    let mut pool = pool;
    if host_store > 0 {
        // **a card past the table's reach leaves the store its ids** (only a card past it: a card inside it is laid
        // out as before, and the store takes the ids left) (the review of AMD's ring switch's fixes): the
        // store's ids follow the card's, so a card pool cut at the table's reach left the store none and the planned
        // store was given back whole; the card keeps at least half the reach and gives the store what it asks within
        // the rest
        let (_, store_wants) = host_tier(
            host_store,
            layers,
            block.map(|block| per_extent as u64 * block),
            per_extent,
            slack_blocks,
            BlockTable::MOST_ADDRESSABLE_BLOCKS,
        );
        let card_reach = BlockTable::MOST_ADDRESSABLE_BLOCKS
            .saturating_sub(store_wants)
            .max(BlockTable::MOST_ADDRESSABLE_BLOCKS / 2);
        let mut card = if extents * per_extent > BlockTable::MOST_ADDRESSABLE_BLOCKS {
            extents.min((card_reach / per_extent).max(1))
        } else {
            extents
        };
        let table = loop {
            match BlockTable::pooled(geometry, card * per_extent) {
                Ok(table) => break Some(table),
                Err(_) if card > 1 => card -= 1,
                Err(_) => break None,
            }
        };
        if let Some(table) = table {
            let host_from = card * per_extent;
            (host_extents, host_blocks) = host_tier(
                host_store,
                layers,
                block.map(|block| per_extent as u64 * block),
                per_extent,
                slack_blocks,
                BlockTable::MOST_ADDRESSABLE_BLOCKS.saturating_sub(host_from),
            );
            if host_blocks > 0 {
                extents = card;
                pool = pool.min(host_from - slack_blocks);
                host_table = Some(table);
            }
        }
    }
    let slots = extents + host_extents;
    let spans = block.map(|block| slots as u64 * per_extent as u64 * block);
    let pieces = pool_pieces(
        2 * layers as u64,
        spans[0].max(spans[1]),
        per_extent as u64 * block[0].max(block[1]),
        record_slots as u64,
    );
    BudgetLayout {
        per_extent,
        extents,
        host_table,
        host_extents,
        host_blocks,
        pool,
        spans,
        pieces,
    }
}

/// **The blocks a seat holding `held` still lacks to reach `reach` positions.**
#[must_use]
pub const fn held_short(constants: &ExtentConstants, held: usize, reach: usize) -> usize {
    reach
        .div_ceil(constants.block_positions)
        .saturating_sub(held)
}

/// **How many blocks a mapping through `reach` of a seat holding `held` blocks is short** of the
/// `room` it may take now, `None` where it fits (the engine's `room_for_reach`).
pub fn reach_shortfall(
    constants: &ExtentConstants,
    held: usize,
    reach: usize,
    room: usize,
) -> Option<usize> {
    let wanted = held_short(constants, held, reach);
    (wanted > room).then(|| wanted - room)
}

/// **The attention layers a span's stages price their one budget range over** (the span under one
/// budget): the most any stage caches, so every stage cuts the same block count from the one `P`.
#[must_use]
pub fn span_range_layers(stage_layers: &[usize]) -> usize {
    stage_layers.iter().copied().max().unwrap_or(0)
}

/// **The attention layers a cut's budget range is priced over**: a span's figure where its stages
/// named one ([`span_range_layers`]), the cut's `own` otherwise.
///
/// The range is priced from `P` alone, not from `min(P, account cap)`: no AMD account is capped
/// below `P` today (the host's `caps_an_account` does not list AMD yet); once it does, a capped
/// stage's range should be priced from the cap.
#[must_use]
pub fn range_layers(own: usize, span: Option<usize>) -> usize {
    span.unwrap_or(own)
}

/// **The blocks `budget` bytes could back** over `layers` attention layers whose blocks cost
/// `block` bytes in their key and value arenas: the one byte budget's address range of a member of
/// a tensor group across plugin instances (AMD's `range_from_budget`), a function of
/// the budget and the rank's shape alone, so every member cuts the same table from the same `P`; at
/// least one block, at most `most` (every seat's whole window, within what the table addresses).
#[must_use]
pub fn budget_range_blocks(budget: u64, layers: usize, block: [u64; 2], most: usize) -> usize {
    let per_block = (layers as u64).saturating_mul(block[0] + block[1]).max(1);
    usize::try_from(budget / per_block)
        .unwrap_or(usize::MAX)
        .clamp(1, most.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **One encode request is what an encode reserves**, on AMD's row (a block of 16, a packed
    /// group of two passes): a bidirectional encoder's packed bound under the window, a causal
    /// encoder's whole window (Jina's 40,960), a model that decodes none.
    ///
    /// **Mutation caught:** the pass in place of the packed bound, a causal encoder sized by its
    /// pass, or no rounding to whole blocks.
    #[test]
    fn one_encode_request_is_what_an_encode_reserves() {
        let reserve = |bidirectional, continues, pass: usize, window| {
            encode_request_positions(16, bidirectional, continues, 2 * pass, window)
        };
        assert_eq!(reserve(true, false, 8_192, 8_192), Some(8_192));
        assert_eq!(reserve(true, false, 4_096, 8_192), Some(8_192));
        assert_eq!(reserve(true, false, 4_096, 0), Some(8_192));
        assert_eq!(reserve(true, false, 512, 300), Some(304));
        assert_eq!(reserve(false, false, 256, 40_960), Some(40_960));
        assert_eq!(reserve(false, false, 256, 100), Some(112));
        assert_eq!(reserve(false, true, 256, 262_144), None);
    }

    /// **AMD's row of the constants** (`backends/amd`, its constant tables verbatim): the figures
    /// these tests were written against before the arithmetic moved here.
    const AMD: ExtentConstants = ExtentConstants {
        extent_bytes: 32 << 20,
        granule: 2 << 20,
        page_bytes: 4096,
        block_positions: 16,
        most_pieces: 16_384,
        extents_in_p: 8,
    };

    /// **The extent shrinks with `P` and keeps its size at a default `P`**: no budget and a budget
    /// of 8 GiB or more over 32 arenas keep 32 MiB; 4 GB over 32 arenas is 8 MiB (15.6 MB a share,
    /// the power of two below); a few hundred MB, or nothing, is one granule. **Mutation.** Round
    /// the share up, drop the floor or the ceiling: a figure moves.
    #[test]
    fn the_extent_shrinks_with_the_budget() {
        assert_eq!(extent_bytes_for(&AMD, None, 32), AMD.extent_bytes);
        assert_eq!(
            extent_bytes_for(&AMD, Some(16_115_276_185), 32),
            AMD.extent_bytes
        );
        assert_eq!(extent_bytes_for(&AMD, Some(8 << 30), 32), AMD.extent_bytes);
        assert_eq!(extent_bytes_for(&AMD, Some((8 << 30) - 1), 32), 16 << 20);
        assert_eq!(extent_bytes_for(&AMD, Some(4_000_000_000), 32), 8 << 20);
        assert_eq!(extent_bytes_for(&AMD, Some(500_000_000), 32), 2 << 20);
        assert_eq!(extent_bytes_for(&AMD, Some(0), 32), 2 << 20);
    }

    /// **A budget that cannot serve one request lacks named bytes**: the 27B on one card at P =
    /// 238,198,528 (a 100,663,296-byte ring, a 156,893,184-byte state record, one extent of 32
    /// arenas of one granule, 67,108,864) lacks 86,860,032 bytes (the record rounds up to
    /// 157,286,400); at 398,198,528 it lacks none. **Mutation.** Leave out the ring or the record:
    /// the first figure moves.
    #[test]
    fn a_budget_short_of_one_request_names_the_bytes_it_lacks() {
        assert_eq!(
            budget_short_of_one_request(&AMD, 238_198_528, 100_663_296, 156_893_184, 67_108_864),
            Some(86_860_032)
        );
        assert_eq!(
            budget_short_of_one_request(&AMD, 398_198_528, 100_663_296, 156_893_184, 67_108_864),
            None
        );
        assert_eq!(
            one_extent_charge(&AMD, 16, [16_640, 16_640], 112),
            67_108_864
        );
    }

    /// **An encoder's one request is the positions its encode reserves**: a model that grows a
    /// block at a time needs one extent; 8,192 positions (512 blocks) over extents of 112 blocks
    /// with 2 blocks of slack need 5 (514 blocks), 2,048 positions (128 blocks) 2, and 1,760
    /// positions (110 blocks, an extent with its slack) 1. **Mutation.** Leave the slack out: 1,792
    /// positions (112 blocks) answer 1, whose last block the table cannot hand out.
    #[test]
    fn an_encoders_one_request_is_the_extents_of_its_reservation() {
        let extents = KvExtents {
            extent_blocks: 112,
            slack_blocks: 2,
            extents: 64,
            pool_blocks: 64 * 112 - 2,
            backed: 0,
            host_extents: 0,
        };
        assert_eq!(extents_of_one_request(&AMD, &extents, None), 1);
        assert_eq!(extents_of_one_request(&AMD, &extents, Some(8_192)), 5);
        assert_eq!(extents_of_one_request(&AMD, &extents, Some(2_048)), 2);
        assert_eq!(extents_of_one_request(&AMD, &extents, Some(1_760)), 1);
        assert_eq!(extents_of_one_request(&AMD, &extents, Some(1_792)), 2);
        assert!(extents.limit(extents_of_one_request(&AMD, &extents, Some(1_792))) >= 112);
    }

    /// **A shrunken extent stays within the granules it was cut for**: 2 MiB over 16,640-byte
    /// blocks is 112 blocks (1,863,680 bytes, one granule), never 128 (2,129,920 bytes, two); the
    /// default 32 MiB keeps its own figure (2,016 blocks, already whole pages); a block wider than
    /// the extent is one block made whole pages. **Mutation.** Round a shrunken extent up: the
    /// first figure moves.
    #[test]
    fn a_shrunken_extent_stays_within_its_granules() {
        assert_eq!(extent_blocks_of(&AMD, &[16_640, 16_640], 2 << 20), 112);
        assert_eq!(
            extent_blocks_of(&AMD, &[16_640, 16_640], AMD.extent_bytes),
            2_016
        );
        assert_eq!(extent_blocks_of(&AMD, &[3 << 20, 3 << 20], 2 << 20), 1);
    }

    /// **A small `P` is cut in small extents, and a store's pieces stay bounded**: the 27B's FP8
    /// cache on one card (16 attention layers, 16,640 bytes a block a half) over a card fit of
    /// 100,000 blocks: at the default `P` an extent is 32 MiB in its widest arena and the range the
    /// fit, as before; at 600 MB an extent is 112 blocks inside one granule an arena, one extent of
    /// every arena is charged 64 MiB, and the range is the 8 such extents `P` pays for less the
    /// slack; beside a 47 GB store the granule's extents would place more than the constants'
    /// `most_pieces` pieces, so the extent is doubled until they fit.
    /// **Mutation.** Keep 32 MiB at every budget, keep the fit's range, or skip the doubling: this
    /// fails.
    #[test]
    fn a_small_budget_is_cut_in_small_extents_with_bounded_pieces() {
        let geometry = CacheGeometry::new(262_144, 128, 2 * 256 * 4, 16).expect("a geometry");
        let block = [16_640, 16_640];
        let at = |budget: Option<u64>, store: u64| {
            layout_under(
                &AMD,
                budget,
                geometry,
                16,
                block,
                (100_000, 2),
                store,
                1_024,
            )
        };
        let default = at(Some(13_000_000_000), 0);
        assert_eq!(
            default.per_extent,
            extent_blocks_of(&AMD, &block, AMD.extent_bytes)
        );
        assert_eq!(default.pool, 100_000);
        let small = at(Some(600_000_000), 0);
        assert_eq!(small.per_extent, extent_blocks_of(&AMD, &block, 2 << 20));
        assert_eq!(small.pool, 8 * 112 - 2);
        assert!(small.per_extent < default.per_extent);
        assert!(small.pieces <= AMD.most_pieces);
        let stored = at(Some(600_000_000), 47_000_000_000);
        assert!(stored.host_extents > 0);
        assert!(stored.pieces <= AMD.most_pieces, "{} pieces", stored.pieces);
        assert!(stored.per_extent > small.per_extent);
    }

    /// **A card pool past the table's reach leaves the store its ids** (the review of AMD's ring switch's fixes): a
    /// lane's small blocks over a 26 GB card are more than the 2^17 the table addresses, and a store's ids follow the
    /// card's, so the card cut at the reach left a planned store none and it was given back. The card now keeps the
    /// reach less what the store asks, at least half of it; a pool inside the reach is laid out as before.
    ///
    /// **Mutation caught:** the card cut at the whole reach: the store gets no extent; the cut taken by every card
    /// beside a store: a card inside the reach loses extents.
    #[test]
    fn a_card_past_the_tables_reach_leaves_the_store_its_ids() {
        let geometry = CacheGeometry::new(262_144, 128, 2 * 256 * 4, 16).expect("a geometry");
        let block = [4_096, 4_096];
        let at = |fit: usize, store: u64| {
            layout_under(&AMD, None, geometry, 16, block, (fit, 2), store, 1_024)
        };
        let per_extent = extent_blocks_of(&AMD, &block, AMD.extent_bytes);
        assert_eq!(per_extent, 8_192);
        let one_extent_of_every_arena = 16 * 2 * per_extent as u64 * 4_096;
        let past = at(200_000, 2 * one_extent_of_every_arena);
        assert_eq!(past.host_extents, 2, "the store's two extents");
        assert_eq!(past.host_blocks, 2 * per_extent - 2);
        assert!(
            past.extents * per_extent + past.host_blocks <= BlockTable::MOST_ADDRESSABLE_BLOCKS
        );
        assert_eq!(past.extents, 14, "the card keeps the rest of the reach");
        // a store past half the reach is cut to the rest; the card keeps half
        let wide = at(200_000, 64 * one_extent_of_every_arena);
        assert_eq!(wide.extents, 8);
        assert_eq!(
            (wide.host_extents, wide.host_blocks),
            (9, BlockTable::MOST_ADDRESSABLE_BLOCKS / 2),
            "the rest of the reach, an extent more for the slack"
        );
        // a pool and a store inside the reach are as before
        let inside = at(50_000, 2 * one_extent_of_every_arena);
        assert_eq!(inside.extents, 50_002_usize.div_ceil(per_extent));
        assert_eq!(inside.host_extents, 2);
        // a pool inside the reach keeps its extents though the store it is given would pass it (the review): the
        // store takes the ids the card leaves
        let near = at(100_000, 8 * one_extent_of_every_arena);
        assert_eq!(near.extents, 100_002_usize.div_ceil(per_extent));
        assert_eq!(
            (near.host_extents, near.host_blocks),
            (4, BlockTable::MOST_ADDRESSABLE_BLOCKS - 13 * per_extent),
            "the ids the card leaves, an extent more for the slack"
        );
    }

    /// **An extent is whole pages in every arena and about 32 MiB in the widest**: the 27B's FP8
    /// cache on one card (32 KiB a block a half) and on a pair rank (16 KiB), and a width that does
    /// not divide a page, which rounds up.
    #[test]
    fn an_extent_is_whole_pages_in_every_arena() {
        assert_eq!(
            extent_blocks_of(&AMD, &[32 << 10, 32 << 10], AMD.extent_bytes),
            1_024
        );
        assert_eq!(
            extent_blocks_of(&AMD, &[16 << 10, 16 << 10], AMD.extent_bytes),
            2_048
        );
        let odd = extent_blocks_of(&AMD, &[3_000, 1_500], AMD.extent_bytes);
        assert!((odd as u64 * 3_000).is_multiple_of(AMD.page_bytes));
        assert!((odd as u64 * 1_500).is_multiple_of(AMD.page_bytes));
    }

    /// **The limit backed extents give is their blocks less the slack, at most the pool**, and the
    /// extents a count of blocks takes cover it and its slack.
    #[test]
    fn backed_extents_give_their_blocks_less_the_slack() {
        let extents = KvExtents {
            extent_blocks: 1_024,
            slack_blocks: 1,
            extents: 10,
            pool_blocks: 9_000,
            backed: 0,
            host_extents: 0,
        };
        assert_eq!(extents.limit(0), 0);
        assert_eq!(extents.limit(1), 1_023);
        assert_eq!(extents.limit(10), 9_000);
        assert_eq!(extents.extents_for(0), 1);
        assert_eq!(extents.extents_for(1_023), 1);
        assert_eq!(extents.extents_for(1_024), 2);
        assert_eq!(extents.extents_for(100_000), 10);
    }

    /// **A refused promise answers the blocks `P` really backs for its seat** (`promise_room`), on
    /// the 27B's one-card figures (1,024 blocks an extent, one block of slack, a 1 GiB extent over
    /// its 32 arenas, a 150 MiB state record and a 46 MiB DSpine ring, granule-whole), once a
    /// backing for the promise stopped short with 20 extents mapped:
    ///
    /// - 0.4 GiB still free: the shadow and the ring fit it, the room is the table's and no more.
    /// - Bytes past several extents still free (the card refused a map the budget granted): still
    ///   the table's room, never extents no map can back.
    /// - 64 MiB free: the records take one whole backed extent, 1,024 blocks fewer.
    /// - Records past every backed extent leave nothing; another region's unmapped promise is
    ///   already off the table's room; a host store's free blocks in it need no byte of `P`.
    ///
    /// **Mutation caught:** the room grown by the free bytes (the second case answers past the
    /// table), the records not taken off (64 MiB free answers the table's room), or the shortfall's
    /// extents rounded down (64 MiB free answers the table's room).
    #[test]
    fn a_refused_promise_answers_what_the_budget_backs_for_its_seat() {
        const MIB: u64 = 1 << 20;
        let extents = KvExtents {
            extent_blocks: 1_024,
            slack_blocks: 1,
            extents: 64,
            pool_blocks: 65_000,
            backed: 20,
            host_extents: 0,
        };
        let extent = 1_024 * MIB;
        let records = 150 * MIB + 46 * MIB;
        let table = extents.limit(20);
        assert_eq!(
            promise_room(&extents, table, 400 * MIB, records, extent),
            table
        );
        assert_eq!(
            promise_room(&extents, table, 5 * extent, records, extent),
            table
        );
        assert_eq!(
            promise_room(&extents, table, 64 * MIB, records, extent),
            table - 1_024
        );
        // two extents' worth short takes two
        assert_eq!(
            promise_room(&extents, table, 0, extent + MIB, extent),
            table - 2 * 1_024
        );
        assert_eq!(
            promise_room(&extents, table - 5_000, 64 * MIB, records, extent),
            table - 5_000 - 1_024
        );
        assert_eq!(promise_room(&extents, 100, 0, 30 * extent, extent), 0);
        assert_eq!(
            promise_room(&extents, table + 4_000, 400 * MIB, records, extent),
            table + 4_000
        );
        // a fresh pool (nothing backed) answers the table's room less nothing it could take back
        let fresh = KvExtents {
            backed: 0,
            ..extents
        };
        assert_eq!(promise_room(&fresh, 0, 64 * MIB, records, extent), 0);
    }

    /// **A record that finds the budget out takes back only the extents it needs**
    /// (`extents_for_bytes`): the 27B's 150 MiB state record against 1 GiB extents with 40 MiB free
    /// is one extent, a 2.5 GiB need is three, and a need the free bytes cover still gives one (the
    /// card refused a map the budget granted).
    ///
    /// **Mutation caught:** rounding down (the 2.5 GiB need gives two), no floor of one (a covered
    /// need gives none and the map fails again), or the whole pool (every case answers the pool).
    #[test]
    fn a_record_takes_back_only_the_extents_it_needs() {
        const MIB: u64 = 1 << 20;
        let extent = 1_024 * MIB;
        assert_eq!(extents_for_bytes(150 * MIB - 40 * MIB, extent), 1);
        assert_eq!(extents_for_bytes(2_560 * MIB, extent), 3);
        assert_eq!(extents_for_bytes(2 * extent, extent), 2);
        assert_eq!(extents_for_bytes(0, extent), 1);
        assert_eq!(extents_for_bytes(5, 0), 5);
    }

    /// **The worst case of pieces is bounded** (the memory plan's M6): a 64 GiB pool of the 27B's
    /// 32 arenas on one card in 32 MiB extents and 1,088 records (1,024 ids and 64 shadows) is
    /// 3,136 pieces, far below the process's default 65,530 mappings; a 2 MiB granule a piece would
    /// have been 33,856.
    #[test]
    fn the_worst_case_of_pieces_is_bounded() {
        let span = (64_u64 << 30) / 32;
        assert_eq!(pool_pieces(32, span, AMD.extent_bytes, 1_088), 3_136);
        assert_eq!(pool_pieces(32, span, 2 << 20, 1_088), 33_856);
        assert!(pool_pieces(32, span, AMD.extent_bytes, 1_088) <= AMD.most_pieces);
    }

    /// **A member's range is what its budget backs**: 16 attention layers at 16 KiB a block a half
    /// over 5,202,032,721 bytes is 9,922 blocks (rounded down); a budget past every seat's window
    /// is that window, and none is one block. **Mutation.** Read a card, or round up: the figure
    /// moves.
    #[test]
    fn a_members_range_is_the_blocks_its_budget_backs() {
        let block = [16 << 10, 16 << 10];
        assert_eq!(
            budget_range_blocks(5_202_032_721, 16, block, 1 << 17),
            9_922
        );
        assert_eq!(budget_range_blocks(u64::MAX, 16, block, 1 << 17), 1 << 17);
        assert_eq!(budget_range_blocks(0, 16, block, 1 << 17), 1);
    }

    /// **The stages of a span cut one range from one `P`** (the span under one budget): each stage
    /// prices its range over `range_layers(its own layers, the span's figure)`, the span's figure
    /// the most any stage caches (`span_range_layers`), so every stage's range is the same block
    /// count, at most the id bound's windows, and no stage's arenas cost more than `P` of its own
    /// card; a cut alone keeps its own layers.
    ///
    /// **Mutation.** Answer a stage's own layers from `range_layers`, or the least from
    /// `span_range_layers`: the stages cut different tables (or one passes `P`), and this fails.
    #[test]
    fn a_spans_stages_cut_one_range_from_one_budget() {
        let p = 15_580_022_374_u64;
        let block = [16_640_u64, 16_640];
        let stages = [4_usize, 12];
        let whole = 1 << 17;
        let span = span_range_layers(&stages);
        assert_eq!(span, 12, "the most any stage caches");
        assert_eq!(span_range_layers(&[]), 0);
        assert_eq!(
            range_layers(4, None),
            4,
            "a cut alone prices its own layers"
        );
        let ranges: Vec<usize> = stages
            .iter()
            .map(|own| budget_range_blocks(p, range_layers(*own, Some(span)), block, whole))
            .collect();
        assert!(
            ranges.windows(2).all(|pair| pair[0] == pair[1]),
            "{ranges:?}"
        );
        for (layers, blocks) in stages.iter().zip(&ranges) {
            assert!(*blocks as u64 * *layers as u64 * (block[0] + block[1]) <= p);
        }
        assert!(
            ranges[0] < whole,
            "the range is P's, below the id bound's windows"
        );
        assert_eq!(
            budget_range_blocks(u64::MAX, span, block, 4_096),
            4_096,
            "the id bound"
        );
    }

    /// **A reach the seat's room holds fits; past it, the shortfall is the blocks over.** A prompt
    /// of 512 positions from nothing wants 32 blocks: twenty of room are twelve short, thirty-two
    /// are none; a seat that holds sixteen wants sixteen more.
    ///
    /// **Mutation.** Compare the reach's positions instead of its blocks, or forget what the seat
    /// holds: an assertion fails.
    #[test]
    fn a_reach_past_the_seats_room_is_short_by_the_blocks_over() {
        assert_eq!(reach_shortfall(&AMD, 0, 512, 20), Some(12));
        assert_eq!(reach_shortfall(&AMD, 0, 512, 32), None);
        assert_eq!(reach_shortfall(&AMD, 16, 512, 16), None);
        assert_eq!(reach_shortfall(&AMD, 16, 512, 15), Some(1));
        assert_eq!(reach_shortfall(&AMD, 0, 1, 0), Some(1));
        assert_eq!(reach_shortfall(&AMD, 32, 512, 0), None);
    }
}
