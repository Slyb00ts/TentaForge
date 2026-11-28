// =============================================================================
// File: relocate.rs
// Description: The shared pool's relocation and trims (ADR-0069 slice 2b-4b-1): single-holder blocks moved below a boundary in the block table, a chain of moves composed into one and any other overlap refused by name, the moves and the give-back made by one cut of the device (PoolCut), the moved rows sent after it; the extents the blocks in use no longer need given back beside another workspace of the card (a trim, a spill on the host's word), with one bounded compaction; the relocation of the top extent a card test asks.
// Example: let (relocated, given) = pool.relocate_and_cut(&mut device, &mut order, Some(boundary), Give::For(bytes), &chain, (reach, whole))?;
// =============================================================================

//! **What moved here** (slice 2b-4b-1 of `evidence/TF-P02-104/adr0069-step2b-plan-20261119.md`,
//! row 2b-4): AMD's `relocate_kv`, `relocate_kv_from`, `give_back_unneeded_extents`,
//! `bounded_compaction_boundary`, `trim_shared_tail`, `compaction_boundary` and
//! `spill_compaction_bound`, each the statement sequence of `kv_budget.rs` before the move but for
//! where the calls go: the block table relocates first (top down, a block an import chain holds
//! skipped), the moves and the give-back are **one cut** of the device ([`PoolCut::cut_to`]), and the
//! moved rows are sent after it. AMD keeps its hooks: the spare records given back before a trim,
//! the hold of the promised records after it, a draft run ahead read before a room road.
//!
//! **What differs in calls, never in bits** (the evidence of the slice lists them): the wait before
//! the table relocates is AMD's, and the cut adds one more before its first copy, on an idle queue;
//! one wait after the copies where nothing is given back; a move's copy of an arena of no bytes is
//! not made; a row is sent after every move's copies rather than after its own (a copy refused at
//! move k leaves the rows of the moves before it unsent too, torn either way).

use crate::device::{BlockMove, Cut, CutError, PoolCut};
use crate::refusal::PoolRefusal;
use crate::renumber::CutMoves;
use crate::seat_pool::{SeatPool, extent_index};
use crate::views::{BlockMoveOrder, RowTable};
use std::collections::{BTreeMap, BTreeSet};
use tenta_cache::capacity::MappedRow;
use tenta_cache::kv_extents::KvExtents;

/// **What a relocation gives back after its moves** ([`SeatPool::relocate_and_cut`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Give {
    /// Nothing: the moves alone (a card test's relocation of the top extent).
    None,
    /// The top extents no block is held in or promised from, keeping at least this many backed
    /// ([`SeatPool::give_back_kv_past`]).
    Past(usize),
    /// [`Self::Past`] on a room road (another workspace of the card, a spill on the host's word):
    /// the growth's margin cleared once the table has relocated ([`SeatPool::clear_ahead`]).
    RoomPast(usize),
    /// Only the top extents whose bytes cover this many bytes beside the budget's free bytes
    /// ([`SeatPool::give_back_kv_for`]).
    For(u64),
}

/// **What the block table's relocation did** ([`SeatPool::relocate_from`]): the moves the device
/// makes (a chain composed into one move), the rows to send after them, and the table's relocations
/// counted one a block moved (what AMD's log line counts).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Relocation {
    pub moves: Vec<BlockMove>,
    pub rows: Vec<MappedRow>,
    pub append_rows: Vec<MappedRow>,
    pub relocated: usize,
}

/// **A relocation the block table refused partway** ([`SeatPool::relocate_from`]): the refusal and
/// the relocations the table had already made (a refusal after one is torn, [`CutError::Torn`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelocationRefused {
    pub refusal: PoolRefusal,
    pub relocated: usize,
}

/// **What a card test's relocation of the top extent answered** ([`SeatPool::relocate_kv`]).
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relocated {
    /// The blocks moved.
    Moved(usize),
    /// A chained pass, a draft run ahead or a verify waiting for its commit is in flight: nothing
    /// moved (AMD answers it `ResourceBusy`).
    InFlight,
}

/// **The moves of a list of relocations, a chain composed into one** (`A -> t`, then `t -> u`, is
/// `A -> u`: the bytes the table names at `u` are `A`'s, and `t` is free again), in the order each
/// chain began. The result is **disjoint**; any other overlap (a block both a source and a target,
/// two moves sharing a source or a target, a move onto itself) is refused by name, since its copies
/// would read bytes an earlier copy of the same cut wrote. **Defensive today**: the table relocates
/// each block onto the lowest free block below it, so one relocation makes no chain; a relocation
/// policy that chose otherwise would be composed here rather than copied twice.
///
/// # Errors
/// [`PoolRefusal::Fault`] naming the block where the moves overlap.
pub fn compose_moves(relocations: &[(u32, u32)]) -> Result<Vec<BlockMove>, PoolRefusal> {
    let mut moves: Vec<BlockMove> = Vec::new();
    // where each chain stands now: its target, and the move it is
    let mut standing: BTreeMap<u32, usize> = BTreeMap::new();
    for &(from, to) in relocations {
        if let Some(at) = standing.remove(&from) {
            if let Some(chain) = moves.get_mut(at) {
                chain.to = to;
            }
            standing.insert(to, at);
        } else {
            standing.insert(to, moves.len());
            moves.push(BlockMove { from, to });
        }
    }
    let fault = |detail: String| PoolRefusal::Fault {
        detail: format!("relocation: {detail}"),
    };
    let mut sources = BTreeSet::new();
    let mut targets = BTreeSet::new();
    for one in &moves {
        if one.from == one.to {
            return Err(fault(format!("block {} moves onto itself", one.from)));
        }
        if !sources.insert(one.from) {
            return Err(fault(format!(
                "block {} is the source of two moves",
                one.from
            )));
        }
        if !targets.insert(one.to) {
            return Err(fault(format!(
                "block {} is the target of two moves",
                one.to
            )));
        }
    }
    if let Some(both) = sources.intersection(&targets).next() {
        return Err(fault(format!(
            "block {both} is the source of one move and the target of another"
        )));
    }
    Ok(moves)
}

/// **The most blocks one compaction after a spill on the host's word moves** (ABI 56
/// `spill_seat` beside another workspace of the card): the blocks the spill itself moved and at
/// most one extent's blocks. A relocated block costs one card copy a key and value arena (32 on the
/// 27B, each `extent bytes / extent blocks`, 32 KiB) and one block-table row, copied a block at a
/// time; so the compaction copies no more than the spill moved to host memory, and empties at most
/// one extent past the ones the spill emptied itself. Where the freed blocks are scattered and a
/// top extent holds more single-holder blocks than that, no extent is compacted for the ask (the
/// whole-pool compaction of a release, [`SeatPool::trim_shared_tail`], is not run).
#[must_use]
pub const fn spill_compaction_bound(moved: usize, extent_blocks: usize) -> usize {
    if moved < extent_blocks {
        moved
    } else {
        extent_blocks
    }
}

/// **Where one bounded compaction starts**: the lowest boundary `extents.limit(e)`, `e` in
/// `candidates` (the extents the blocks in use need up to those the held range spans), past which
/// every held card block below `held` has one holder (`holders`), those blocks number at most
/// `most_moves`, and as many blocks below the boundary are free; `None` where none does (a shared
/// block in a top extent keeps every boundary below it). Walked from the top down, each block past
/// the lowest boundary read once and the free blocks below each candidate counted again: a scan of
/// the table, no copy.
pub fn compaction_boundary(
    extents: KvExtents,
    candidates: std::ops::Range<usize>,
    held: usize,
    most_moves: usize,
    holders: impl Fn(usize) -> u32,
) -> Option<usize> {
    let mut moves = 0_usize;
    let mut upper = held;
    let mut best = None;
    for extent in candidates.rev() {
        let boundary = extents.limit(extent);
        for block in boundary..upper {
            match holders(block) {
                0 => {}
                1 => moves += 1,
                // a shared block stays where it is: no extent at or below it empties
                _ => return best,
            }
        }
        upper = upper.min(boundary);
        if moves > most_moves {
            break;
        }
        let free_below = (0..boundary).filter(|&block| holders(block) == 0).count();
        if free_below >= moves {
            best = Some(boundary);
        }
    }
    best
}

impl SeatPool {
    /// **Moves every single-holder block at or past block `boundary` onto the lowest free block below
    /// it, in the block table alone** (AMD's `relocate_kv_from` loop, top down): a block shared,
    /// frozen, planned for a spill, held by an import chain (`chain_blocks`, ABI 60: a later window's
    /// copies write the blocks the chain names) or without a free block below it stays. Answers the
    /// moves the device is to make (composed, [`compose_moves`]), the rows each relocation answered in
    /// order, and a grid card's append rows. Nothing is copied or sent here.
    ///
    /// # Errors
    /// The table's refusal of a relocation, or moves that overlap ([`compose_moves`]), with the
    /// relocations the table had made by then.
    pub fn relocate_from(
        &mut self,
        boundary: usize,
        chain_blocks: &BTreeSet<u32>,
    ) -> Result<Relocation, RelocationRefused> {
        let mut relocation = Relocation::default();
        if self.extents.is_none() {
            return Ok(relocation);
        }
        let held = self.table.held_extent();
        let mut raw: Vec<(u32, u32)> = Vec::new();
        for from in (boundary..held).rev() {
            if u32::try_from(from).is_ok_and(|block| chain_blocks.contains(&block)) {
                continue;
            }
            let refused =
                |refusal: PoolRefusal, relocated: usize| RelocationRefused { refusal, relocated };
            let block = u32::try_from(from).map_err(|_| {
                refused(
                    PoolRefusal::Fault {
                        detail: "relocation: a block past u32".to_owned(),
                    },
                    relocation.relocated,
                )
            })?;
            let Some((row, to)) = self
                .table
                .relocate(block)
                .map_err(|refusal| refused(PoolRefusal::Table(refusal), relocation.relocated))?
            else {
                continue;
            };
            raw.push((block, to));
            relocation.rows.push(row);
            if let Some(append) = self.table.take_append() {
                relocation.append_rows.push(append);
            }
            relocation.relocated += 1;
        }
        relocation.moves = compose_moves(&raw).map_err(|refusal| RelocationRefused {
            refusal,
            relocated: relocation.relocated,
        })?;
        Ok(relocation)
    }

    /// **Relocates past `boundary` and gives back by `give`, the moves and the give-back one cut**
    /// (AMD's `relocate_kv_from` then its give-back):
    ///
    /// 1. with a boundary and no copy job pending ([`BlockMoveOrder::jobs_idle`]: a relocation moves
    ///    single-holder blocks an export's copies may read, so it waits for no move), the copy queue
    ///    checked ([`BlockMoveOrder::order_before_block_moves`] of nothing: a queue lost uncertainly
    ///    moves no block) and every plan in flight waited (the compute order quiesced, on a device
    ///    whose arenas move its copy jobs settled too), **both before the table moves anything**, so
    ///    a refusal of either is the device's own with nothing moved; then the table's relocation
    ///    ([`Self::relocate_from`]);
    /// 2. the give-back's keep ([`Self::plan_give_back`], `Give::For`'s floor from the bytes, the
    ///    growth's margin cleared);
    /// 3. one [`PoolCut::cut_to`] of the moves and the keep, none where there is neither;
    /// 4. the extents backed the cut's answer, then every relocation's row sent
    ///    ([`crate::ComputeOrder::send_row`], the pool's table, then a grid card's append rows).
    ///
    /// `(spill_reach, whole_on_one_card)` are [`Self::give_back_kv_past`]'s. Answers `(blocks
    /// relocated, extents given back)`.
    ///
    /// # Errors
    /// The queue's refusal (nothing moved), the table's, a wait, a copy, an unmap or a row refused;
    /// a failure once the table moved is the device's fencing class ([`crate::DeviceErrors::torn`]).
    pub fn relocate_and_cut<D, O>(
        &mut self,
        device: &mut D,
        order: &mut O,
        boundary: Option<usize>,
        give: Give,
        chain_blocks: &BTreeSet<u32>,
        reach: (usize, bool),
    ) -> Result<(usize, usize), D::Error>
    where
        D: PoolCut,
        O: BlockMoveOrder<Error = D::Error>,
    {
        self.relocate_and_cut_moving(device, order, boundary, give, chain_blocks, reach)
            .map(|cut| (cut.relocated, cut.given))
    }

    /// **[`Self::relocate_and_cut`], answering the moves it made** ([`CutMoves`]): a device whose relocation moves
    /// blocks other words name (prefix handles, seat images being received; [`crate::RelocationRule::RenumberBelow`])
    /// renames them from the moves. The relocation is the device's rule ([`PoolCut::relocation_rule`]).
    ///
    /// # Errors
    /// As [`Self::relocate_and_cut`].
    pub fn relocate_and_cut_moving<D, O>(
        &mut self,
        device: &mut D,
        order: &mut O,
        boundary: Option<usize>,
        give: Give,
        chain_blocks: &BTreeSet<u32>,
        (spill_reach, whole_on_one_card): (usize, bool),
    ) -> Result<CutMoves, D::Error>
    where
        D: PoolCut,
        O: BlockMoveOrder<Error = D::Error>,
    {
        let Some(extents) = self.extents else {
            return Ok(CutMoves::default());
        };
        let mut relocation = Relocation::default();
        if let Some(boundary) = boundary
            && order.jobs_idle()
        {
            // nothing of the table has moved yet: a refusal here is the device's own
            order.order_before_block_moves(&[])?;
            // **every plan in flight finished before the table moves** (AMD's `finish_pending` and
            // `wait_behind` before its first `table.relocate`): a wait that fails, an earlier plan's
            // failure or a timeout, is the device's own with nothing moved, never a torn table; the
            // cut's own wait before its first copy then finds the queue idle
            if device.caps().arenas_move {
                crate::seat_pool::recut_wait(device)?;
            } else {
                device.quiesce()?;
            }
            relocation = self
                .relocate_by(device.relocation_rule(), boundary, chain_blocks)
                .map_err(|refused| {
                    let error = D::pool_refusal(refused.refusal);
                    if refused.relocated > 0 {
                        D::torn(error)
                    } else {
                        error
                    }
                })?;
        }
        let moved = !relocation.moves.is_empty();
        let torn = |error: D::Error| if moved { D::torn(error) } else { error };
        let floor = match give {
            Give::None => None,
            Give::Past(floor) => Some(floor),
            Give::RoomPast(floor) => {
                // a room road: the growth's margin goes, after the relocation as before
                self.clear_ahead();
                Some(floor)
            }
            Give::For(bytes) => self.floor_for_bytes(&*device, bytes),
        };
        let keep = match floor {
            Some(floor) => self
                .plan_give_back(&*device, floor, spill_reach, whole_on_one_card)
                .map_err(torn)?,
            None => None,
        };
        if !moved && keep.is_none() {
            return Ok(CutMoves {
                relocated: relocation.relocated,
                given: 0,
                moves: relocation.moves,
            });
        }
        let done = device
            .cut_to(Cut {
                backed: extent_index(extents.backed),
                keep: extent_index(keep.unwrap_or(extents.backed)),
                moves: &relocation.moves,
            })
            .map_err(CutError::into_device::<D>)?;
        // the extents the device holds now, whatever a row send answers next
        self.set_backed(done);
        // the rows name the moves' targets only once their bytes are there
        for row in &relocation.rows {
            if let Some(bytes) = row.to_send() {
                device
                    .send_row(RowTable::Pool, row.at(), bytes)
                    .map_err(torn)?;
            }
        }
        for row in &relocation.append_rows {
            if let Some(bytes) = row.to_send() {
                device
                    .send_row(RowTable::GridAppend, row.at(), bytes)
                    .map_err(torn)?;
            }
        }
        Ok(CutMoves {
            relocated: relocation.relocated,
            given: done.given as usize,
            moves: relocation.moves,
        })
    }

    /// **Moves every single-holder block in the top backed extent below it** (a card test's
    /// relocation, the memory plan's section 3.4), so a give-back can unmap that extent: refused
    /// ([`Relocated::InFlight`]) with nothing moved while a chained pass, a draft run ahead or a
    /// verify waiting for its commit is in flight (this road's own caution; a room road settles a
    /// draft run ahead and moves blocks beside a verify waiting for its commit). Answers the blocks
    /// moved; nothing is given back ([`Give::None`]).
    ///
    /// # Errors
    /// As [`Self::relocate_and_cut`].
    pub fn relocate_kv<D, O>(
        &mut self,
        device: &mut D,
        order: &mut O,
        chain_blocks: &BTreeSet<u32>,
    ) -> Result<Relocated, D::Error>
    where
        D: PoolCut,
        O: BlockMoveOrder<Error = D::Error>,
    {
        let Some(extents) = self.extents else {
            return Ok(Relocated::Moved(0));
        };
        if !device.in_flight().at_rest() {
            return Ok(Relocated::InFlight);
        }
        let Some(top) = extents.backed.checked_sub(1) else {
            return Ok(Relocated::Moved(0));
        };
        let (moved, _) = self.relocate_and_cut(
            device,
            order,
            Some(extents.limit(top)),
            Give::None,
            chain_blocks,
            (0, false),
        )?;
        Ok(Relocated::Moved(moved))
    }

    /// **Gives back the extents the card's blocks in use no longer need** beside another workspace
    /// of the card (a trim, a spill on the host's word): at rest (no chained pass, draft run ahead or
    /// verify waiting for its commit), the single-holder blocks past the extents the blocks in use
    /// need are moved below them (a host store's blocks sit past the card's extents, so relocation
    /// moves card blocks alone, with a store as without), then every top extent no block is held in
    /// or promised from is given back ([`Self::relocate_and_cut`] with `Give::RoomPast(0)`, the
    /// growth's margin cleared after the relocation: a room road), and what the card retired credited
    /// ([`crate::PoolArena::retired`]) where an extent went. With `most_moves` (a spill on the host's word)
    /// the compaction moves at most that many blocks: it empties the lowest top extents whose held
    /// blocks are all single-holder, number at most `most_moves` and find as many free blocks below
    /// them ([`Self::bounded_compaction_boundary`]), and none where no extent qualifies. Away from
    /// rest only the top extents already empty go. `(blocks relocated, extents given back)`.
    ///
    /// # Errors
    /// As [`Self::relocate_and_cut`].
    pub fn give_back_unneeded_extents<D, O>(
        &mut self,
        device: &mut D,
        order: &mut O,
        most_moves: Option<usize>,
        chain_blocks: &BTreeSet<u32>,
        reach: (usize, bool),
    ) -> Result<(usize, usize), D::Error>
    where
        D: PoolCut,
        O: BlockMoveOrder<Error = D::Error>,
    {
        let Some(extents) = self.extents else {
            return Ok((0, 0));
        };
        let at_rest = device.in_flight().at_rest();
        let keep = extents.extents_for(self.table.blocks_in_use());
        let held_extents = extents.extents_for(self.table.held_extent());
        let boundary = if at_rest && held_extents > keep {
            match most_moves {
                None => Some(extents.limit(keep)),
                Some(most) => self.bounded_compaction_boundary(extents, keep, held_extents, most),
            }
        } else {
            None
        };
        let (relocated, given) = self.relocate_and_cut(
            device,
            order,
            boundary,
            Give::RoomPast(0),
            chain_blocks,
            reach,
        )?;
        // **the unmapped extents settle now**, so the other workspaces see their bytes: an unmapped
        // piece stays charged until the card retires it, which a later map of this pool alone would
        // otherwise ask for
        if given > 0 {
            let _ = device.retired();
        }
        Ok((relocated, given))
    }

    /// **Where one bounded compaction starts** ([`Self::give_back_unneeded_extents`] for a spill on
    /// the host's word): [`compaction_boundary`] over this pool's table.
    #[must_use]
    pub fn bounded_compaction_boundary(
        &self,
        extents: KvExtents,
        keep: usize,
        held_extents: usize,
        most_moves: usize,
    ) -> Option<usize> {
        compaction_boundary(
            extents,
            keep..held_extents,
            self.table.held_extent(),
            most_moves,
            |block| self.table.holders(u32::try_from(block).unwrap_or(u32::MAX)),
        )
    }

    /// **Gives the pool's backed tail back where another workspace shares the card** (the memory
    /// plan's A12, at a release, a truncation or a dropped prefix): on a model whole on this card
    /// ([`Self::shares_one_card`]) and backed in extents, [`Self::give_back_unneeded_extents`] with
    /// no bound on its compaction; a pool alone on its card keeps its tail mapped (the next growth
    /// would map it again), and a pool cut at its size has none. The engine gives its spare records
    /// back before and states its hold again after (AMD's hooks). Answers the extents given back.
    ///
    /// # Errors
    /// As [`Self::relocate_and_cut`].
    pub fn trim_shared_tail<D, O>(
        &mut self,
        device: &mut D,
        order: &mut O,
        chain_blocks: &BTreeSet<u32>,
        (spill_reach, whole_on_one_card): (usize, bool),
    ) -> Result<usize, D::Error>
    where
        D: PoolCut,
        O: BlockMoveOrder<Error = D::Error>,
    {
        if !self.shares_one_card(device.account(), whole_on_one_card) || self.extents.is_none() {
            return Ok(0);
        }
        let (_, given) = self.give_back_unneeded_extents(
            device,
            order,
            None,
            chain_blocks,
            (spill_reach, whole_on_one_card),
        )?;
        Ok(given)
    }
}
