// =============================================================================
// File: seats.rs
// Description: What the seats of a NemoChonk target keep on each card: a record of the recurrent layers, blocks of the sparse layers' cache, and the lists that name them.
// Example: let place = seats.reserve(seat, positions)?; seats.store(layer, seat, first, &codes)?;
// =============================================================================

//! **A record** holds the state matrices of a card's heads, layer behind layer, and then the past rows of their
//! convolutions. **A block** holds [`BLOCK_POSITIONS`] positions of the keys, the values and the index rows of all sparse
//! layers. It has the same number on every card, and each card's part of it has the card's own positions: runs of sixteen
//! lie on the cards in turn. The last card also has the index rows of all of them. So one list of numbers a seat leads
//! every program to all the seat keeps, and the programs find the list and the record in an *entry* of
//! [`ENTRY_BYTES`].
//!
//! **Memory.** Both are taken from a card's byte budget as seats ask for them, on all cards or on none, and stay backed when
//! a seat is done: the next one maps nothing. What lies idle is given back only once the other kind is short of room, or for
//! another workspace of the card ([`SeatRoom::trim`]). Which record is whose the shared table says
//! ([`tenta_pool_runtime::PoolRecords`]). [`SHADOWS`] records are always backed beside the seats' own: a prompt that may
//! stop inside its layers walks on a copy, and the copy becomes the seat's record once the last layer has run. One more
//! holds zeros, which a card copies over the record of a seat that starts.

use super::sparse::{HEADS, NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, SCORED_POSITIONS};
use super::{NANO, PAIR_CARDS, other, refused};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::{MemoryBuffer, PoolLedger, SlotArena};
use crate::submit::NativeContext;
use std::io;
use std::ops::Range;
use tenta_cache::capacity::{BlockTable, CacheGeometry};
use tenta_pool_runtime::records::{RecordCaps, RecordKind, RecordTable, TakeOutcome};
use tenta_pool_runtime::{PoolRecords, RecordRule};
use tenta_tensor_parallel::nemochonk::NanoGdpLayout;
use tenta_tensor_parallel::partition::{GRID_BLOCK_POSITIONS, block_slice, slice_compact_row};

/// Positions of a block, over all cards, and the sparse layers it has a part for.
pub(crate) const BLOCK_POSITIONS: usize = 32;
const SPARSE_LAYERS: usize = 8;
/// Bytes of the codes of a key, of a value and of an index row, and of the unit in which a list of positions counts.
const CODES: usize = 256;
const UNIT_BYTES: usize = CODES;
/// Blocks of one piece of card memory. A piece is a whole number of huge pages on either card of a pair.
pub(super) const EXTENT_BLOCKS: usize = 64;
/// Bytes of a row's entry: the addresses of the seat's record, of its list of blocks, and of the places of the codes and
/// of the index row of the row's own position.
pub(super) const ENTRY_BYTES: usize = 32;
/// The words of a list that a program reads whatever the seat holds.
const LIST_WORDS: usize = NANO_CHOSEN_POSITIONS / GRID_BLOCK_POSITIONS;
/// The blocks a wave of the scores reads at once.
const SCORED_BLOCKS: usize = SCORED_POSITIONS / BLOCK_POSITIONS;
/// The seats a prompt pass that may stop inside its layers walks at the most, each on a copy of its record.
pub(crate) const SHADOWS: usize = 4;
/// What a card's budget keeps free beside what it lends the rows of a verify. Seats that grow take of this first, so that
/// memory taken back from the rows is not lent again before a seat has gone.
pub(super) const LOAN_SPARE: u64 = 64 << 20;
/// The records that are backed whoever holds a seat: the copies, and the one of zeros.
pub(super) const STANDING_RECORDS: usize = SHADOWS + 1;
const _: () =
    assert!(NANO.query_heads == HEADS && BLOCK_POSITIONS == PAIR_CARDS * GRID_BLOCK_POSITIONS);

/// One card's part of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CacheBlock {
    /// The card's own positions of a block.
    pub(super) places: usize,
    /// Whether the card has the index rows.
    indexed: bool,
}

impl CacheBlock {
    pub(super) const fn of(rank: usize, cards: usize) -> Self {
        Self {
            places: BLOCK_POSITIONS / cards,
            indexed: rank + 1 == cards,
        }
    }
    /// Where the keys, the values and the index rows of the sparse layer `ordinal` begin in the part.
    pub(super) const fn keys(self, ordinal: usize) -> usize {
        ordinal * self.places * 2 * CODES
    }
    pub(super) const fn values(self, ordinal: usize) -> usize {
        self.keys(ordinal) + self.places * CODES
    }
    pub(super) const fn index(self, ordinal: usize) -> usize {
        self.keys(SPARSE_LAYERS) + ordinal * BLOCK_POSITIONS * NANO_INDEX_COLUMNS
    }
    pub(super) const fn bytes(self) -> usize {
        self.index(if self.indexed { SPARSE_LAYERS } else { 0 })
    }
    /// The distance of two blocks in positions of 256 codes.
    pub(super) const fn units(self) -> usize {
        self.bytes() / UNIT_BYTES
    }
    /// The number by which a list names the card's own position `row` of a seat with these blocks.
    pub(super) fn slot(self, blocks: &[u32], row: usize) -> Option<u32> {
        let block = *blocks.get(row / self.places)? as usize;
        u32::try_from(block * self.units() + row % self.places).ok()
    }
    /// Room for whatever a program stores at a place that is another card's.
    pub(super) const SCRAP_BYTES: usize = Self::of(0, 1).bytes();
}

/// One card's part of a record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RecordShape {
    states: usize,
    pub(super) bytes: usize,
}

impl RecordShape {
    /// The part of a card whose heads have this layout.
    pub(super) fn of(layout: &NanoGdpLayout) -> Self {
        let [states, histories] = layout.lengths();
        Self {
            states,
            bytes: states + histories,
        }
    }
    /// Where the matrices and the past rows of a layer lie.
    pub(super) fn layer(
        self,
        layout: &NanoGdpLayout,
        layer: usize,
    ) -> io::Result<[Range<usize>; 2]> {
        let [state, past] = layout.ranges(layer).map_err(other)?;
        let past = self.states + past.start..self.states + past.end;
        if state.end > self.states || past.end > self.bytes {
            return Err(refused("a recurrent layer past its record"));
        }
        Ok([state, past])
    }
}

/// What the seats may hold of each card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SeatRoomShape {
    /// Seats, and the positions of the longest one.
    pub(super) seats: usize,
    pub(super) window: usize,
    /// Blocks of the pool.
    pub(super) blocks: usize,
}

impl SeatRoomShape {
    /// The room of `seats` seats that all may fill their window, as far as a table of blocks reaches. Only what the seats
    /// take of it is backed.
    pub(super) const fn whole(seats: usize, window: usize) -> Self {
        let most = BlockTable::MOST_ADDRESSABLE_BLOCKS;
        let blocks = seats * window.div_ceil(BLOCK_POSITIONS);
        Self {
            seats,
            window,
            blocks: if blocks < most { blocks } else { most },
        }
    }
    /// The words of a seat's list.
    const fn list_words(&self) -> usize {
        let blocks = self.window.div_ceil(BLOCK_POSITIONS);
        let words = blocks.next_multiple_of(SCORED_BLOCKS);
        if words < LIST_WORDS {
            LIST_WORDS
        } else {
            words
        }
    }
    /// The bytes of the lists of all seats, on every card.
    pub(super) const fn list_bytes(&self) -> u64 {
        (self.seats * self.list_words() * 4) as u64
    }
    /// The pieces of the blocks, and the bytes of one on a card.
    pub(super) const fn extents(&self) -> usize {
        self.blocks.div_ceil(EXTENT_BLOCKS)
    }
    pub(super) const fn extent_bytes(shape: CacheBlock) -> u64 {
        (EXTENT_BLOCKS * shape.bytes()) as u64
    }
}

/// What the seats keep on one card.
struct SeatCard {
    context: NativeContext,
    budget: Option<PoolLedger>,
    shape: CacheBlock,
    blocks: SlotArena,
    /// None on a card that steps no heads.
    records: Option<SlotArena>,
    record: RecordShape,
    lists: MemoryBuffer,
    /// What the card's budget lends the rows of a verify, and has back when a seat is short.
    lent: u64,
}

/// The blocks a seat lacks, and those there are for it, which are fewer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shortage {
    pub(crate) wanted: usize,
    pub(crate) free: usize,
}

/// A copy of a card's record: where to, where from, and its bytes.
pub(super) type RecordCopy = (u64, u64, usize);

/// Memory that every card has or none.
#[derive(Clone, Copy, Debug)]
enum Piece {
    Blocks(usize),
    Record(usize),
}

/// The seats of a target on all of its cards.
pub(super) struct SeatRoom {
    shape: SeatRoomShape,
    cards: Vec<SeatCard>,
    table: BlockTable,
    /// The pieces of the blocks that have memory: the first ones.
    backed: usize,
    records: PoolRecords,
    /// The number of the record of zeros.
    zeros: usize,
    /// The blocks of each seat, as the cards' lists name them, and the positions it is promised.
    rows: Vec<Vec<u32>>,
    promised: Vec<usize>,
    /// The blocks a lone seat could have when the room was opened.
    most: usize,
}

impl SeatRoom {
    /// Reserves the room and backs the [`STANDING_RECORDS`] of it. `records` has the layout of each card that steps heads.
    /// What is backed is taken from the card's account in `budgets`, where it has one.
    pub(super) fn open(
        runners: &[&DispatchRunner],
        shape: SeatRoomShape,
        records: &[NanoGdpLayout],
        budgets: &[Option<PoolLedger>],
    ) -> io::Result<Self> {
        if shape.seats == 0 || shape.blocks == 0 || !(1..=PAIR_CARDS).contains(&runners.len()) {
            return Err(refused("no seats, or seats on no card"));
        }
        let slots = shape.seats + STANDING_RECORDS;
        let mut cards = Vec::with_capacity(runners.len());
        for (rank, runner) in runners.iter().enumerate() {
            let context = runner.context();
            let budget = budgets.get(rank).cloned().flatten();
            let arena = |pieces: usize, bytes: u64| match budget.clone() {
                Some(budget) => SlotArena::reserve_under(context, pieces, bytes, budget),
                None => SlotArena::reserve(context, pieces, bytes),
            };
            let part = CacheBlock::of(rank, runners.len());
            let record = records.get(rank).map(RecordShape::of).unwrap_or_default();
            let mut lists = runner.allocate_device(shape.list_bytes())?;
            lists.zero()?;
            cards.push(SeatCard {
                blocks: arena(shape.extents(), SeatRoomShape::extent_bytes(part))?,
                records: (record.bytes > 0)
                    .then(|| arena(slots, record.bytes as u64))
                    .transpose()?,
                context: context.clone(),
                shape: part,
                record,
                lists,
                budget,
                lent: 0,
            });
        }
        let window = shape.window.next_multiple_of(BLOCK_POSITIONS);
        let geometry =
            CacheGeometry::new(window, shape.seats, 1, BLOCK_POSITIONS).map_err(other)?;
        let mut table = BlockTable::pooled(geometry, shape.blocks).map_err(other)?;
        table.limit_blocks(0).map_err(other)?;
        let zeros = shape.seats + SHADOWS;
        let caps = RecordCaps::counted(shape.seats, SHADOWS, 0, 0);
        let mut room = Self {
            shape,
            cards,
            table,
            backed: 0,
            records: PoolRecords::new(shape.seats, caps, RecordRule::default()),
            zeros,
            rows: vec![Vec::new(); shape.seats],
            promised: vec![0; shape.seats],
            most: 0,
        };
        for slot in (0..SHADOWS).chain([zeros]) {
            if !room.place(Piece::Record(slot))? {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "NemoChonk: no room for the records of a prompt that stops",
                ));
            }
        }
        for card in &mut room.cards {
            if let Some(records) = &mut card.records {
                records.zero(zeros)?;
            }
        }
        let first = room.acquire(0)?;
        room.most = room.free();
        room.retire(0);
        if !first || room.most == 0 {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "NemoChonk: no room for a seat",
            ));
        }
        Ok(room)
    }

    pub(super) const fn shape(&self) -> SeatRoomShape {
        self.shape
    }

    /// The cards the seats lie on.
    pub(super) fn cards(&self) -> usize {
        self.cards.len()
    }

    /// Where the blocks of the pool begin on a card.
    pub(super) fn blocks(&self, rank: usize) -> u64 {
        self.cards[rank].blocks.va()
    }

    // ---- memory ----------------------------------------------------------------------------------

    /// Backs a piece on every card, or on none where one is short of room.
    fn place(&mut self, piece: Piece) -> io::Result<bool> {
        for rank in 0..self.cards.len() {
            let SeatCard {
                context,
                blocks,
                records,
                ..
            } = &mut self.cards[rank];
            let (arena, slot) = match piece {
                Piece::Blocks(slot) => (blocks, slot),
                Piece::Record(slot) => match records {
                    Some(records) => (records, slot),
                    None => continue,
                },
            };
            if arena.holds_parked() {
                arena.trim(context);
            }
            match arena.map(context, slot) {
                Ok(_) => {}
                Err(error) if short(&error) => {
                    self.take_away(piece, rank)?;
                    return Ok(false);
                }
                Err(error) => return Err(error),
            }
        }
        Ok(true)
    }

    /// Gives a piece back on the first `ranks` cards.
    fn take_away(&mut self, piece: Piece, ranks: usize) -> io::Result<()> {
        for card in &mut self.cards[..ranks] {
            match (piece, &mut card.records) {
                (Piece::Blocks(slot), _) => card.blocks.unmap(&card.context, slot)?,
                (Piece::Record(slot), Some(records)) => records.unmap(&card.context, slot)?,
                (Piece::Record(_), None) => false,
            };
        }
        Ok(())
    }

    /// The backed records nobody holds, past those a stopped prompt has to find.
    fn idle_records(&self) -> Vec<usize> {
        let free = self.records.free_slots(RecordTable::States);
        let kept = SHADOWS - self.records.held(RecordKind::Shadow);
        let free = free.into_iter().map(|slot| slot as usize);
        let backed = free.filter(|&slot| backed(&self.cards, slot));
        backed.skip(kept).collect()
    }

    /// The pieces of the blocks that have memory and hold nothing: the last ones.
    fn idle_extents(&self) -> usize {
        self.backed - self.table.held_extent().div_ceil(EXTENT_BLOCKS)
    }

    /// Gives an idle record back, if there is one.
    fn give_record(&mut self) -> io::Result<bool> {
        let Some(&slot) = self.idle_records().last() else {
            return Ok(false);
        };
        self.take_away(Piece::Record(slot), self.cards.len())?;
        Ok(true)
    }

    /// Gives an idle piece of the blocks back, if there is one.
    fn give_extent(&mut self) -> io::Result<bool> {
        if self.idle_extents() == 0 {
            return Ok(false);
        }
        self.reach(self.backed - 1)?;
        self.take_away(Piece::Blocks(self.backed), self.cards.len())?;
        Ok(true)
    }

    /// Lets the table hand out the blocks of the first `extents` pieces.
    fn reach(&mut self, extents: usize) -> io::Result<()> {
        let blocks = (extents * EXTENT_BLOCKS).min(self.shape.blocks);
        self.table.limit_blocks(blocks).map_err(other)?;
        self.backed = extents;
        Ok(())
    }

    /// Gives back what lies idle where another workspace draws on a card's budget.
    pub(super) fn trim(&mut self) -> io::Result<()> {
        if self.shared() {
            while self.give_extent()? || self.give_record()? {}
        }
        Ok(())
    }

    /// Each card's account of its byte budget, if it has one.
    pub(super) fn budgets(&self) -> Vec<Option<PoolLedger>> {
        self.cards.iter().map(|card| card.budget.clone()).collect()
    }

    /// Whether another workspace draws on a card's budget.
    pub(super) fn shared(&self) -> bool {
        let mut budgets = self.cards.iter().filter_map(|card| card.budget.as_ref());
        budgets.any(|budget| budget.shared())
    }

    /// Whether a budget lacks `bytes` a card for the rows of a verify and [`LOAN_SPARE`] beside them, `idle` bytes a card given
    /// back.
    fn lacks(&self, bytes: &[u64], idle: impl Fn(&SeatCard) -> u64) -> bool {
        self.cards.iter().zip(bytes).any(|(card, bytes)| {
            let budget = card.budget.as_ref();
            budget.is_some_and(|budget| budget.available() + idle(card) < bytes + LOAN_SPARE)
        })
    }

    /// Whether the seats leave that much, with all that lies idle given back.
    pub(super) fn leaves(&self, bytes: &[u64]) -> bool {
        let pieces = [self.idle_records().len(), self.idle_extents()].map(|count| count as u64);
        !self.lacks(bytes, |card| {
            pieces[0] * card.record_charge() + pieces[1] * card.blocks.slot_charge()
        })
    }

    /// Gives idle memory back until every budget has `bytes` a card for the rows of a verify and [`LOAN_SPARE`] beside them.
    /// The answer is false, with nothing given, where all that lies idle is not enough.
    pub(super) fn make_way(&mut self, bytes: &[u64]) -> io::Result<bool> {
        if !self.leaves(bytes) {
            return Ok(false);
        }
        while self.lacks(bytes, |_| 0) {
            if !self.give_extent()? && !self.give_record()? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Notes what the budgets lend the rows of a verify, `bytes` a card. Seats count on it as on what lies idle.
    pub(super) fn lends(&mut self, bytes: &[u64]) {
        for (card, &bytes) in self.cards.iter_mut().zip(bytes) {
            card.lent = if card.budget.is_some() { bytes } else { 0 };
        }
    }

    /// How many more pieces of `charge` bytes a card every budget could back, `idle` bytes a card given back.
    fn pieces(&self, charge: impl Fn(&SeatCard) -> u64, idle: impl Fn(&SeatCard) -> u64) -> usize {
        let cards = self.cards.iter().filter(|card| charge(card) > 0);
        let room = cards.filter_map(|card| {
            let budget = card.budget.as_ref()?;
            Some((budget.available() + card.lent + idle(card)) / charge(card))
        });
        room.min().map_or(usize::MAX, |pieces| {
            usize::try_from(pieces).unwrap_or(usize::MAX)
        })
    }

    /// The blocks a seat could take now.
    pub(super) fn free(&self) -> usize {
        let records = self.idle_records().len() as u64;
        let more = self.pieces(
            |card| card.blocks.slot_charge(),
            |card| records * card.record_charge(),
        );
        let extents = self.backed.saturating_add(more).min(self.shape.extents());
        let blocks = (extents * EXTENT_BLOCKS).min(self.shape.blocks);
        self.table.free_blocks() + blocks - self.table.block_limit()
    }

    /// The blocks a lone seat could have when the room was opened.
    pub(super) const fn most(&self) -> usize {
        self.most
    }

    /// The records [`Self::acquire`] could back now, and the bytes of one over all cards.
    pub(super) fn record_supply(&self) -> (usize, u64) {
        let extents = self.idle_extents() as u64;
        let more = self.pieces(SeatCard::record_charge, |card| {
            extents * card.blocks.slot_charge()
        });
        let bytes = self.cards.iter().map(SeatCard::record_charge).sum();
        (self.idle_records().len().saturating_add(more), bytes)
    }

    // ---- the seats -------------------------------------------------------------------------------

    /// Gives a seat its record. The answer is false, with nothing taken, where the cards have no memory for one.
    pub(super) fn acquire(&mut self, seat: usize) -> io::Result<bool> {
        if self.records.slot(RecordKind::State, seat).is_some() {
            return Ok(true);
        }
        // The copies of a stopped prompt keep their memory, so a seat takes another record once no more than those are idle.
        let idle = self.idle_records().first().copied();
        let cards = &self.cards;
        let taken = { &mut self.records }.take_preferring(RecordKind::State, seat, |slot| {
            idle.map_or(!backed(cards, slot as usize), |idle| idle == slot as usize)
        });
        let TakeOutcome::Taken { slot, .. } = taken else {
            return Err(refused("a seat that is none"));
        };
        let slot = slot as usize;
        while idle.is_none() && !self.place(Piece::Record(slot))? {
            if !self.give_extent()? {
                self.records.give(RecordKind::State, seat);
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Takes a seat's record back. The seat holds no block.
    pub(super) fn retire(&mut self, seat: usize) {
        self.lapse(seat);
        self.records.give(RecordKind::State, seat);
    }

    /// Promises a seat the blocks of its first `positions` positions, or answers what is missing with nothing taken. What a
    /// seat has beyond them and beyond the `held` positions it stores goes back.
    pub(super) fn promise(
        &mut self,
        seat: usize,
        positions: usize,
        held: usize,
    ) -> io::Result<Option<Shortage>> {
        let positions = positions.min(self.shape.window);
        if let Some(shortage) = self.reserve(seat, positions)? {
            return Ok(Some(shortage));
        }
        self.promised[seat] = positions;
        self.keep(seat, held.max(positions))?;
        Ok(None)
    }

    /// Whether a promise takes nothing from the seat and no memory from the cards.
    pub(super) fn grows_in_place(&self, seat: usize, positions: usize) -> bool {
        let needed = positions.min(self.shape.window).div_ceil(BLOCK_POSITIONS);
        let held = self.rows[seat].len();
        needed >= held && needed - held <= self.table.free_blocks()
    }

    /// Gives a seat the blocks of its first `positions` positions, or answers what is missing with nothing taken.
    pub(super) fn reserve(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> io::Result<Option<Shortage>> {
        if seat >= self.shape.seats || positions > self.shape.window {
            return Err(refused("a seat that is none, or positions past its window"));
        }
        let held = self.rows[seat].len();
        let needed = positions.div_ceil(BLOCK_POSITIONS);
        if needed <= held {
            return Ok(None);
        }
        let wanted = needed - held;
        while self.table.free_blocks() < wanted {
            let next = self.backed;
            let backed = next < self.shape.extents() && self.place(Piece::Blocks(next))?;
            if backed {
                self.reach(next + 1)?;
            } else if next == self.shape.extents() || !self.give_record()? {
                let free = self.free().min(wanted - 1);
                return Ok(Some(Shortage { wanted, free }));
            }
        }
        self.table.map_through(seat, positions).map_err(other)?;
        for block in held..needed {
            let mapped = self.table.mapped(seat, block).map_err(other)?;
            let mapped = mapped.ok_or_else(|| refused("a seat without its block"))?;
            self.rows[seat].push(mapped);
        }
        self.list(seat, held)?;
        Ok(None)
    }

    /// Takes back the blocks of a seat behind its first `positions` positions. The answer is how many.
    fn keep(&mut self, seat: usize, positions: usize) -> io::Result<usize> {
        let given = self.table.truncate(seat, positions).map_err(other)?;
        if given > 0 {
            let kept = self.rows[seat].len() - given;
            self.rows[seat].truncate(kept);
            self.list(seat, kept)?;
        }
        Ok(given)
    }

    /// Writes the words of a seat's list from the block `from` on, on every card.
    fn list(&mut self, seat: usize, from: usize) -> io::Result<()> {
        let row = &self.rows[seat];
        let Some(&first) = row.first() else {
            return Ok(());
        };
        // What a program reads of a list behind the seat's own blocks names one that has memory.
        let words = row.len().next_multiple_of(SCORED_BLOCKS).max(LIST_WORDS);
        let padded = row.iter().copied().chain(std::iter::repeat(first));
        let bytes = { padded.take(words).skip(from) }.flat_map(u32::to_le_bytes);
        let bytes = bytes.collect::<Vec<_>>();
        let place = (seat * self.shape.list_words() + from) * 4;
        for card in &mut self.cards {
            card.lists.write(place, &bytes)?;
        }
        Ok(())
    }

    /// Empties a seat for another prompt: its positions go, and so do its blocks but for those it is promised. The answer is
    /// how many went.
    pub(super) fn clear(&mut self, seat: usize) -> io::Result<usize> {
        self.lapse(seat);
        self.keep(seat, self.promised[seat])
    }

    /// The blocks a seat has.
    pub(super) fn held(&self, seat: usize) -> usize {
        self.rows[seat].len()
    }

    // ---- the records -----------------------------------------------------------------------------

    /// The record a seat's programs step: the copy a prompt walks on, or its own.
    fn walked(&self, seat: usize) -> Option<usize> {
        let slot = |kind| self.records.slot(kind, seat);
        let slot = slot(RecordKind::Shadow).or_else(|| slot(RecordKind::State));
        slot.map(|slot| slot as usize)
    }

    /// The copies of one record over another on every card that has them.
    fn copies(&self, to: usize, from: usize) -> Vec<Option<RecordCopy>> {
        let cards = self.cards.iter().map(|card| {
            let records = card.records.as_ref()?;
            Some((
                records.slot_va(to),
                records.slot_va(from),
                card.record.bytes,
            ))
        });
        cards.collect()
    }

    /// The copies that make the record of a seat zeros, a card, which a seat that stores nothing needs before its first pass.
    pub(super) fn started(&self, seat: usize) -> io::Result<Vec<Option<RecordCopy>>> {
        let own = self.records.slot(RecordKind::State, seat);
        let own = own.ok_or_else(|| refused("a seat without its record"))?;
        Ok(self.copies(own as usize, self.zeros))
    }

    /// Gives a seat a copy of its record, which its programs step from now on until [`Self::adopt`] or [`Self::lapse`]. The
    /// answer is what makes the copy, a card.
    pub(super) fn walk(&mut self, seat: usize) -> io::Result<Vec<Option<RecordCopy>>> {
        let own = self.records.slot(RecordKind::State, seat);
        let own = own.ok_or_else(|| refused("a seat without its record"))? as usize;
        let cards = &self.cards;
        let taken = { &mut self.records }.take_preferring(RecordKind::Shadow, seat, |slot| {
            backed(cards, slot as usize)
        });
        match taken {
            TakeOutcome::Taken { slot, .. } if backed(&self.cards, slot as usize) => {
                Ok(self.copies(slot as usize, own))
            }
            _ => {
                self.lapse(seat);
                Err(refused("a prompt that may stop, and no copy left for it"))
            }
        }
    }

    /// Makes the copy a seat walks on its record.
    pub(super) fn adopt(&mut self, seat: usize) {
        self.records.adopt(seat);
    }

    /// Lets the copy a seat walks on go. Its record is what it was.
    pub(super) fn lapse(&mut self, seat: usize) {
        self.records.give(RecordKind::Shadow, seat);
    }

    /// The addresses of the seat's record and of its list on a card.
    pub(super) fn entry(&self, rank: usize, seat: usize) -> [u64; 2] {
        let card = &self.cards[rank];
        let record = card.records.as_ref().zip(self.walked(seat));
        let record = record.map_or(0, |(records, slot)| records.slot_va(slot));
        let list = card.lists.va() + (seat * self.shape.list_words() * 4) as u64;
        [record, list]
    }

    /// The entry of a row on a card: the seat's two addresses, and the places of the row's own `position`, or `scrap` for
    /// what the card does not keep of it.
    pub(super) fn row_entry(
        &self,
        rank: usize,
        seat: usize,
        position: usize,
        scrap: u64,
    ) -> io::Result<[u8; ENTRY_BYTES]> {
        let cards = self.cards.len();
        let shape = self.cards[rank].shape;
        let block = self.rows[seat].get(position / BLOCK_POSITIONS);
        let block = *block.ok_or_else(|| refused("a position without its block"))? as usize;
        let first = self.blocks(rank) + (block * shape.bytes()) as u64;
        let within = position % BLOCK_POSITIONS;
        let own = block_slice(position / GRID_BLOCK_POSITIONS, cards) == rank;
        let codes = if own {
            first + (slice_compact_row(within, cards) * CODES) as u64
        } else {
            scrap
        };
        let index = if shape.indexed {
            first + (within * NANO_INDEX_COLUMNS) as u64
        } else {
            scrap
        };
        let [record, list] = self.entry(rank, seat);
        let mut bytes = [0; ENTRY_BYTES];
        let words = [record, list, codes, index];
        for (part, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            *part = word.to_le_bytes();
        }
        Ok(bytes)
    }

    /// The first `count` of the card's own positions of a seat, as a list names them.
    pub(super) fn ordered(&self, rank: usize, seat: usize, count: usize) -> io::Result<Vec<u32>> {
        let shape = self.cards[rank].shape;
        let slots = (0..count).map(|row| shape.slot(&self.rows[seat], row));
        slots
            .collect::<Option<_>>()
            .ok_or_else(|| refused("a position without its block"))
    }

    /// Stores the coded rows of positions `first` and on of a seat for the sparse layer `ordinal`, runs of them at a time.
    /// No packet in flight reads them.
    pub(super) fn store(
        &mut self,
        ordinal: usize,
        (seat, first): (usize, usize),
        codes: &[[u8; 640]],
    ) -> io::Result<()> {
        let cards = self.cards.len();
        let end = first + codes.len();
        let Self {
            cards: held, rows, ..
        } = self;
        let mut position = first;
        while position < end {
            let block = rows[seat].get(position / BLOCK_POSITIONS);
            let block = *block.ok_or_else(|| refused("a position without its block"))? as usize;
            let within = position % BLOCK_POSITIONS;
            let next = end.min((position / GRID_BLOCK_POSITIONS + 1) * GRID_BLOCK_POSITIONS);
            let run = &codes[position - first..next - first];
            let part = |columns: Range<usize>| {
                let mut part = Vec::with_capacity(run.len() * columns.len());
                run.iter()
                    .for_each(|row| part.extend_from_slice(&row[columns.clone()]));
                part
            };
            let own = &mut held[block_slice(position / GRID_BLOCK_POSITIONS, cards)];
            let place = slice_compact_row(within, cards) * CODES;
            own.write(block, own.shape.keys(ordinal) + place, &part(0..256))?;
            own.write(block, own.shape.values(ordinal) + place, &part(256..512))?;
            let last = &mut held[cards - 1];
            let place = last.shape.index(ordinal) + within * NANO_INDEX_COLUMNS;
            last.write(block, place, &part(512..640))?;
            position = next;
        }
        Ok(())
    }
}

/// Whether a record has memory on every card that has records.
fn backed(cards: &[SeatCard], slot: usize) -> bool {
    let mut records = cards.iter().filter_map(|card| card.records.as_ref());
    records.all(|records| records.is_mapped(slot))
}

/// Whether a card had no room for a piece, or has not given the memory of an earlier one back yet.
pub(super) fn short(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::OutOfMemory | io::ErrorKind::ResourceBusy
    )
}

impl SeatCard {
    /// What the card's budget grants for a record. None on a card that has none.
    fn record_charge(&self) -> u64 {
        self.records.as_ref().map_or(0, SlotArena::slot_charge)
    }
    /// Writes bytes at a place of a block.
    fn write(&mut self, block: usize, place: usize, bytes: &[u8]) -> io::Result<()> {
        let within = block % EXTENT_BLOCKS * self.shape.bytes() + place;
        self.blocks.write(block / EXTENT_BLOCKS, within, bytes)
    }
}

#[cfg(test)]
impl SeatRoom {
    /// The card's part of a record.
    pub(super) fn record(&self, rank: usize) -> RecordShape {
        self.cards[rank].record
    }
    /// Makes the first state matrix of a seat's record hold a value that is no number.
    pub(super) fn spoil(&mut self, rank: usize, seat: usize) -> io::Result<()> {
        let slot = self.walked(seat);
        let records = self.cards[rank].records.as_mut().zip(slot);
        let (records, slot) = records.ok_or_else(|| refused("no record of the seat"))?;
        records.write(slot, 0, &f32::NAN.to_le_bytes())
    }
    pub(super) fn read_record(
        &self,
        rank: usize,
        seat: usize,
        at: usize,
        into: &mut [u8],
    ) -> io::Result<()> {
        let records = self.cards[rank].records.as_ref().zip(self.walked(seat));
        let (records, slot) = records.ok_or_else(|| refused("no record of the seat"))?;
        records.read(slot, at, into)
    }
    /// A card's codes of a seat's first `positions` positions in their order: the keys, the values and the index rows of a
    /// sparse layer.
    pub(super) fn read_codes(
        &self,
        rank: usize,
        seat: usize,
        ordinal: usize,
        positions: usize,
    ) -> io::Result<[Vec<u8>; 3]> {
        let (card, cards) = (&self.cards[rank], self.cards.len());
        let shape = card.shape;
        let mut codes = [const { Vec::new() }; 3];
        for position in 0..positions {
            let block = self.rows[seat][position / BLOCK_POSITIONS] as usize;
            let within = position % BLOCK_POSITIONS;
            let own = block_slice(position / GRID_BLOCK_POSITIONS, cards) == rank;
            let place = slice_compact_row(within, cards) * CODES;
            let places = [
                (own, shape.keys(ordinal) + place, CODES),
                (own, shape.values(ordinal) + place, CODES),
                (
                    shape.indexed,
                    shape.index(ordinal) + within * NANO_INDEX_COLUMNS,
                    NANO_INDEX_COLUMNS,
                ),
            ];
            for (codes, (kept, place, bytes)) in codes.iter_mut().zip(places) {
                if kept {
                    let mut row = vec![0; bytes];
                    let within = block % EXTENT_BLOCKS * shape.bytes() + place;
                    card.blocks.read(block / EXTENT_BLOCKS, within, &mut row)?;
                    codes.extend(row);
                }
            }
        }
        Ok(codes)
    }
}

#[test]
fn the_parts_of_a_block_have_the_agreed_bytes() {
    assert_eq!(CacheBlock::of(0, 2).bytes(), 65_536);
    assert_eq!(CacheBlock::of(1, 2).bytes(), 98_304);
    assert!(CacheBlock::of(1, 2).bytes() <= CacheBlock::SCRAP_BYTES);
    for rank in 0..2 {
        let bytes = SeatRoomShape::extent_bytes(CacheBlock::of(rank, 2));
        assert_eq!(bytes % (2 << 20), 0);
    }
    let shape = CacheBlock::of(1, 2);
    assert_eq!(shape.slot(&[7, 3], 17), Some(3 * 384 + 1));
    assert_eq!(shape.slot(&[7, 3], 32), None);
}
