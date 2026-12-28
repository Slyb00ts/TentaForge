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
//! **The prediction head** ([`super::head`]) is one more sparse layer, whole on the last card. While it is attached every
//! block also has a part for it there ([`CacheBlock::HEAD`]), in pieces of its own beside the others, so a handle of a prefix
//! has the head's rows of its positions as it has the layers'. A position the head has not read is made zeros before anybody
//! may see it ([`SeatRoom::blank`]).
//!
//! **Memory.** Both are taken from a card's byte budget as seats ask for them, on all cards or on none, and stay backed when
//! a seat is done: the next one maps nothing. What lies idle is given back only once the other kind is short of room, or for
//! another workspace of the card ([`SeatRoom::trim`]). Which record is whose the shared table says
//! ([`tenta_pool_runtime::PoolRecords`]). [`SHADOWS`] records are always backed beside the seats' own: a prompt that may
//! stop inside its layers walks on a copy, and the copy becomes the seat's record once the last layer has run. One more
//! holds zeros, which a card copies over the record of a seat that starts.
//!
//! **A state inside a pass** goes to a record of its own ([`KEPT_RECORDS`] of them, [`KEPT_STANDING`] always backed) and from there to the host pages of a prefix
//! handle, on the card's copy queue while the next pass runs ([`super::landings`]).

use super::landings::Landings;
use super::sparse::{HEADS, NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, SCORED_POSITIONS};
use super::{NANO, PAIR_CARDS, other, refused};
use crate::kernels::qwen::DispatchRunner;
use crate::kernels::transfer::block_runs;
use crate::memory::{MemoryBuffer, PoolLedger, SlotArena};
use crate::submit::NativeContext;
use std::io;
use std::ops::Range;
use tenta_cache::capacity::{BlockTable, CacheGeometry};
use tenta_pool_runtime::records::{RecordCaps, RecordKind, RecordTable, TakeOutcome};
use tenta_pool_runtime::{PoolRecords, RecordRule};
use tenta_schedule::nemochonk::gives_prefixes_for;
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
/// Pieces of the blocks that share one piece of the head's memory. A piece's own part would be 1.25 MiB of huge pages of two;
/// that of eight is five whole ones.
const HEAD_EXTENTS: usize = 8;
/// Bytes of a row's entry: the addresses of the seat's record, of its list of blocks, and of the places of the codes and
/// of the index row of the row's own position.
pub(super) const ENTRY_BYTES: usize = 32;
/// The words of a list that a program reads whatever the seat holds.
const LIST_WORDS: usize = NANO_CHOSEN_POSITIONS / GRID_BLOCK_POSITIONS;
/// The blocks a wave of the scores reads at once.
const SCORED_BLOCKS: usize = SCORED_POSITIONS / BLOCK_POSITIONS;
/// The seats a prompt pass that may stop inside its layers walks at the most, each on a copy of its record.
pub(crate) const SHADOWS: usize = 4;
/// What a card's budget keeps free beside what it lends the wide blocks of a prompt. Seats that grow take of this first, so that
/// memory taken back from the blocks is not lent again before a seat has gone.
pub(super) const LOAN_SPARE: u64 = 64 << 20;
/// The least of a card's budget, in loans to the wide blocks, whose cached prefixes give way to one. A default start of the pair has
/// room for seven of them on the card that has the least: a seventh of what is cached goes, the oldest first.
const LOANS_IN_A_POOL: u64 = 6;
/// The records that are backed whoever holds a seat: the copies, the one of zeros, and the first of the kept ones.
pub(super) const STANDING_RECORDS: usize = SHADOWS + 1 + KEPT_STANDING;
/// The prompts of which a state inside their last pass is kept at a time.
pub(super) const KEPT_RECORDS: usize = 8;
/// **Those of them that always have memory**, one for each prompt of a call: the short ends of a crowd's prompts run together and
/// end together. Another has it from the first time it is needed until somebody else needs the memory, and a pool full of cached
/// prefixes gives none. Without standing ones 139 of 231 prompts of a crowd left no handle, and their next turns found
/// nothing (`evidence/TF-P02-142/amd-kept-records-20261228.md`). The four take the room of two chats of 8,000 tokens.
pub(super) const KEPT_STANDING: usize = SHADOWS;
const _: () =
    assert!(NANO.query_heads == HEADS && BLOCK_POSITIONS == PAIR_CARDS * GRID_BLOCK_POSITIONS);

/// One card's part of a block, or the prediction head's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CacheBlock {
    /// The positions of a block whose keys and values lie behind each other.
    pub(super) places: usize,
    /// The planes of keys and values, and of index rows: one for each sparse layer that has them here.
    planes: usize,
    indexes: usize,
}

impl CacheBlock {
    pub(super) const fn of(rank: usize, cards: usize) -> Self {
        Self {
            places: BLOCK_POSITIONS / cards,
            planes: SPARSE_LAYERS,
            indexes: if rank + 1 == cards { SPARSE_LAYERS } else { 0 },
        }
    }
    /// The head's part of a block. Its two runs of sixteen positions are planes of their own, as if either lay on a card of
    /// a pair, so the programs that choose for a pair and attend on its cards do so for the head on one.
    pub(super) const HEAD: Self = Self {
        places: GRID_BLOCK_POSITIONS,
        planes: PAIR_CARDS,
        indexes: 1,
    };
    /// Where the keys, the values and the index rows of the sparse layer `ordinal` begin in the part.
    pub(super) const fn keys(self, ordinal: usize) -> usize {
        ordinal * self.places * 2 * CODES
    }
    pub(super) const fn values(self, ordinal: usize) -> usize {
        self.keys(ordinal) + self.places * CODES
    }
    pub(super) const fn index(self, ordinal: usize) -> usize {
        self.keys(self.planes) + ordinal * BLOCK_POSITIONS * NANO_INDEX_COLUMNS
    }
    pub(super) const fn bytes(self) -> usize {
        self.index(self.indexes)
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
    /// The pieces of the head's memory beside `extents` pieces of the blocks, and the bytes of one.
    pub(super) const fn head_pieces(extents: usize) -> usize {
        extents.div_ceil(HEAD_EXTENTS)
    }
    pub(super) const HEAD_PIECE_BYTES: u64 =
        HEAD_EXTENTS as u64 * Self::extent_bytes(CacheBlock::HEAD);
}

/// What the seats keep on one card.
struct SeatCard {
    context: NativeContext,
    budget: Option<PoolLedger>,
    shape: CacheBlock,
    blocks: SlotArena,
    /// The head's part of the blocks, on the last card while a head is attached: a piece for [`HEAD_EXTENTS`] of theirs, with
    /// memory while one of them has some.
    head: Option<SlotArena>,
    /// None on a card that steps no heads.
    records: Option<SlotArena>,
    record: RecordShape,
    lists: MemoryBuffer,
    /// What the card's budget lends the rows of a verify, and has back when a seat is short.
    lent: u64,
}

/// Where the head's part of the blocks begins, by address.
#[derive(Clone, Copy, Debug)]
pub(super) struct HeadHomes {
    /// The keys and the values of the first and of the second sixteen positions of a block.
    pub(super) runs: [(u64, u64); PAIR_CARDS],
    pub(super) index: u64,
}

/// Where a card keeps the blocks of the cache, by address and bytes a block: one lies behind the other by its number.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockHomes {
    pub(crate) blocks: (u64, usize),
    /// The head's part of them, on the card that keeps it.
    pub(crate) head: Option<(u64, usize)>,
    /// The addresses of the first two records of seats, on a card that steps heads, and the bytes of one.
    pub(crate) records: Option<(u64, u64)>,
    pub(crate) record: usize,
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

/// What a record for a state inside a pass holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Kept {
    /// Nothing anybody asks for.
    #[default]
    Free,
    /// The state of a seat that a call under way writes.
    Written { seat: usize },
    /// The state of a seat at a position in front of where it stands.
    Whole { seat: usize, positions: usize },
    /// What a handle's pages get. Nobody asks for it here any more, but it is read until the landing is over.
    Leaving { landing: u64 },
}

impl Kept {
    fn seat(self) -> Option<usize> {
        match self {
            Self::Free | Self::Leaving { .. } => None,
            Self::Written { seat } | Self::Whole { seat, .. } => Some(seat),
        }
    }
}

/// The seats of a target on all of its cards.
pub(super) struct SeatRoom {
    /// In front of the records, which it reads.
    landings: Landings,
    shape: SeatRoomShape,
    cards: Vec<SeatCard>,
    table: BlockTable,
    /// Which pieces of the blocks have memory. The table hands out no block of the others.
    backed: Vec<bool>,
    records: PoolRecords,
    /// The number of the record of zeros. The kept ones lie behind it.
    zeros: usize,
    kept: [Kept; KEPT_RECORDS],
    /// The blocks of each seat, as the cards' lists name them, and the positions it is promised.
    rows: Vec<Vec<u32>>,
    promised: Vec<usize>,
    /// The first position of each seat behind all that the head has read or [`Self::blank`] has emptied.
    viewed: Vec<usize>,
    /// The blocks a lone seat could have when the room was opened, or when a head came or went.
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
        let slots = shape.seats + SHADOWS + 1 + KEPT_RECORDS;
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
                head: None,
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
        if !table.keep_back(0..shape.blocks) {
            return Err(refused("a new pool that holds a block"));
        }
        let zeros = shape.seats + SHADOWS;
        let caps = RecordCaps::counted(shape.seats, SHADOWS, 0, 0);
        let mut room = Self {
            landings: Landings::default(),
            shape,
            cards,
            table,
            backed: vec![false; shape.extents()],
            records: PoolRecords::new(shape.seats, caps, RecordRule::default()),
            zeros,
            kept: Default::default(),
            rows: vec![Vec::new(); shape.seats],
            promised: vec![0; shape.seats],
            viewed: vec![0; shape.seats],
            most: 0,
        };
        for slot in (0..SHADOWS).chain(zeros..=zeros + KEPT_STANDING) {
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
            let (context, arenas) = self.cards[rank].arenas(piece);
            let mut placed = Ok(());
            for (arena, slot) in arenas.into_iter().flatten() {
                if arena.holds_parked() {
                    arena.trim(context);
                }
                placed = placed.and_then(|()| arena.map(context, slot).map(drop));
            }
            match placed {
                Ok(()) => {}
                Err(error) if short(&error) => {
                    self.take_away(piece, rank + 1)?;
                    return Ok(false);
                }
                Err(error) => return Err(error),
            }
        }
        Ok(true)
    }

    /// Gives a piece back on the first `ranks` cards, as far as they have it. One of the blocks is no longer among the backed
    /// ones, and the head's piece stays while another that shares it is.
    fn take_away(&mut self, piece: Piece, ranks: usize) -> io::Result<()> {
        let shared = match piece {
            Piece::Blocks(extent) => {
                let group = extent / HEAD_EXTENTS;
                self.backed_extents().any(|at| at / HEAD_EXTENTS == group)
            }
            Piece::Record(_) => false,
        };
        for card in &mut self.cards[..ranks] {
            let (context, [own, head]) = card.arenas(piece);
            for (arena, slot) in [own, head.filter(|_| !shared)].into_iter().flatten() {
                if arena.is_mapped(slot) {
                    arena.unmap(context, slot)?;
                }
            }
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

    /// The blocks of a piece.
    const fn blocks_in(&self, extent: usize) -> Range<usize> {
        let end = (extent + 1) * EXTENT_BLOCKS;
        let most = self.shape.blocks;
        extent * EXTENT_BLOCKS..if end < most { end } else { most }
    }

    /// The pieces of the blocks that have memory.
    fn backed_extents(&self) -> impl DoubleEndedIterator<Item = usize> {
        let pieces = self.backed.iter().enumerate();
        pieces.filter(|(_, backed)| **backed).map(|(at, _)| at)
    }

    /// Those of them that hold nothing, wherever they lie.
    fn idle_extents(&self) -> impl DoubleEndedIterator<Item = usize> {
        let held = |block: usize| self.table.holders(block as u32) > 0;
        self.backed_extents()
            .filter(move |extent| !self.blocks_in(*extent).any(held))
    }

    /// The kept records with memory that no call writes. A state one holds goes with it, and its prompt then has no handle.
    fn idle_kept(&self) -> impl Iterator<Item = usize> {
        let idle = self.kept.iter().enumerate();
        let idle = idle.filter(|(_, kept)| !matches!(kept, Kept::Written { .. }));
        idle.map(|(at, _)| at)
            .filter(|at| backed(&self.cards, self.zeros + 1 + at))
    }

    /// Those of them that may give their memory back: the ones past [`KEPT_STANDING`].
    fn kept_to_give(&self) -> impl Iterator<Item = usize> {
        self.idle_kept().filter(|&at| at >= KEPT_STANDING)
    }

    /// How many records could go back.
    fn idle_pieces(&self) -> usize {
        self.idle_records().len() + self.kept_to_give().count()
    }

    /// Gives an idle record back, if there is one.
    fn give_record(&mut self) -> io::Result<bool> {
        let own = self.idle_records().last().copied();
        let kept = self.kept_to_give().last();
        let slot = match (own, kept) {
            (Some(slot), _) => slot,
            (None, Some(at)) => {
                self.land()?;
                self.kept[at] = Kept::Free;
                self.zeros + 1 + at
            }
            (None, None) => return Ok(false),
        };
        self.take_away(Piece::Record(slot), self.cards.len())?;
        Ok(true)
    }

    /// Gives an idle piece of the blocks back, the last one, if there is one.
    fn give_extent(&mut self) -> io::Result<bool> {
        let Some(extent) = self.idle_extents().next_back() else {
            return Ok(false);
        };
        if !self.table.keep_back(self.blocks_in(extent)) {
            return Err(refused(
                "an idle piece of the pool with a block that is held",
            ));
        }
        self.backed[extent] = false;
        self.take_away(Piece::Blocks(extent), self.cards.len())?;
        Ok(true)
    }

    /// Backs the first piece of the blocks that has no memory. The answer is false where there is none, or no room for it.
    fn back_extent(&mut self) -> io::Result<bool> {
        let Some(extent) = self.backed.iter().position(|backed| !backed) else {
            return Ok(false);
        };
        if !self.place(Piece::Blocks(extent))? {
            return Ok(false);
        }
        if !self.table.hand_back(self.blocks_in(extent)) {
            return Err(refused(
                "a piece of the pool without memory that a seat holds",
            ));
        }
        self.backed[extent] = true;
        Ok(true)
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

    /// Whether a budget lacks `bytes` a card for the wide blocks and [`LOAN_SPARE`] beside them, `idle` bytes a card given
    /// back.
    fn lacks(&self, bytes: &[u64], idle: impl Fn(&SeatCard) -> u64) -> bool {
        self.cards.iter().zip(bytes).any(|(card, bytes)| {
            let budget = card.budget.as_ref();
            budget.is_some_and(|budget| budget.available() + idle(card) < bytes + LOAN_SPARE)
        })
    }

    /// Backed pieces of the blocks, counted, and the head's pieces that no other backed one shares with them.
    fn count(&self, extents: impl Iterator<Item = usize>) -> [u64; 2] {
        let mut stay = self.backed.clone();
        let extents = extents.inspect(|&extent| stay[extent] = false).count();
        let groups = self.backed.chunks(HEAD_EXTENTS);
        let groups = groups.zip(stay.chunks(HEAD_EXTENTS));
        let heads = groups.filter(|(before, stay)| before.contains(&true) && !stay.contains(&true));
        [extents as u64, heads.count() as u64]
    }

    /// What lies idle on each card, what it lends the wide blocks included.
    fn idle(&self) -> impl Fn(&SeatCard) -> u64 + use<> {
        let records = self.idle_pieces() as u64;
        let extents = self.count(self.idle_extents());
        move |card| card.lent + records * card.record_charge() + card.blocks_charge(extents)
    }

    /// What each card's budget has free and what lies idle there, for a line of the log.
    pub(super) fn idle_bytes(&self) -> Vec<u64> {
        let idle = self.idle();
        let free = |card: &SeatCard| card.budget.as_ref().map_or(0, PoolLedger::available);
        self.cards
            .iter()
            .map(|card| free(card) + idle(card))
            .collect()
    }

    /// Whether a request of the seat is promised anything.
    pub(super) fn is_promised(&self, seat: usize) -> bool {
        self.promised
            .get(seat)
            .is_some_and(|&promised| promised > 0)
    }

    /// Whether the seats leave that much, with all that lies idle given back.
    pub(super) fn leaves(&self, bytes: &[u64]) -> bool {
        !self.lacks(bytes, self.idle())
    }

    /// The blocks that cached prefixes hold and no seat does.
    pub(super) fn cached(&self) -> usize {
        let mut own = vec![false; self.shape.blocks];
        for &block in self.rows.iter().flatten() {
            own[block as usize] = true;
        }
        let blocks = own.iter().enumerate();
        blocks
            .filter(|&(block, own)| !own && self.table.holders(block as u32) > 0)
            .count()
    }

    /// **What a lone seat lacks of its first `positions` positions and the wide blocks' memory beside them**, `bytes` a card, with the
    /// blocks that cached prefixes hold: where these give way to it. None where the cards have both, where another seat is
    /// promised anything, where a card's budget has no room for [`LOANS_IN_A_POOL`], and where prefixes hold less than twice what lacks.
    pub(super) fn short_of_a_loan(
        &self,
        seat: usize,
        positions: usize,
        bytes: &[u64],
    ) -> Option<(Shortage, usize)> {
        let mut others = self.promised.iter().enumerate();
        if others.any(|(other, &promised)| other != seat && promised > 0) {
            return None;
        }
        let wanted = self.wants(seat, positions);
        let idle = self
            .idle_extents()
            .map(|extent| self.blocks_in(extent).len());
        let loose = self.table.free_blocks().saturating_sub(idle.sum());
        let own = wanted.saturating_sub(loose).div_ceil(EXTENT_BLOCKS) as u64;
        let lies = self.idle();
        let mut missing = 0;
        for (card, &loan) in self.cards.iter().zip(bytes) {
            let budget = card.budget.as_ref()?;
            if !gives_prefixes_for(budget.reach(), loan, LOANS_IN_A_POOL) {
                return None;
            }
            let piece = card.blocks.slot_charge();
            let room = budget.available() + lies(card);
            let lacks = (own * piece + loan + LOAN_SPARE).saturating_sub(room);
            missing = missing.max(lacks.div_ceil(piece) as usize * EXTENT_BLOCKS);
        }
        let cached = self.cached();
        if missing == 0 || cached < 2 * missing {
            return None;
        }
        let wanted = wanted.max(missing);
        let free = wanted - missing;
        Some((Shortage { wanted, free }, cached))
    }

    /// Gives idle memory back until every budget has `bytes` a card for the wide blocks and [`LOAN_SPARE`] beside them.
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

    /// Notes what the budgets lend the wide blocks, `bytes` a card. Seats count on it as on what lies idle.
    pub(super) fn lends(&mut self, bytes: &[u64]) {
        for (card, &bytes) in self.cards.iter_mut().zip(bytes) {
            card.lent = if card.budget.is_some() { bytes } else { 0 };
        }
    }

    /// The blocks a seat could take now.
    pub(super) fn free(&self) -> usize {
        self.free_beside(0, true)
    }

    /// The blocks a seat could take now with `kept` of the idle records left where they are, and with what is lent to the wide
    /// blocks or without it.
    fn free_beside(&self, kept: usize, lent: bool) -> usize {
        let records = self.idle_pieces().saturating_sub(kept) as u64;
        let room = |card: &SeatCard| {
            let budget = card.budget.as_ref()?;
            let lent = if lent { card.lent } else { 0 };
            Some(budget.available() + lent + records * card.record_charge())
        };
        let mut rooms = self.cards.iter().map(room).collect::<Vec<_>>();
        // The first piece without memory is backed first. One of the head's comes with the first that needs it.
        let mut opened = None;
        let mut blocks = self.table.free_blocks();
        for (extent, _) in self.backed.iter().enumerate().filter(|(_, own)| !**own) {
            let group = extent / HEAD_EXTENTS;
            for (card, room) in self.cards.iter().zip(&mut rooms) {
                let bare = |head: &&SlotArena| opened != Some(group) && !head.is_mapped(group);
                let head = card
                    .head
                    .as_ref()
                    .filter(bare)
                    .map_or(0, SlotArena::slot_charge);
                let Some(room) = room else { continue };
                match room.checked_sub(card.blocks.slot_charge() + head) {
                    Some(left) => *room = left,
                    None => return blocks,
                }
            }
            opened = Some(group);
            blocks += self.blocks_in(extent).len();
        }
        blocks
    }

    /// The blocks a lone seat could have when the room was opened, or when a head came or went.
    pub(super) const fn most(&self) -> usize {
        self.most
    }

    /// The records [`Self::acquire`] could back now, and the bytes of one over all cards.
    pub(super) fn record_supply(&self) -> (usize, u64) {
        let extents = self.count(self.idle_extents());
        let kept = self.kept_to_give().count() as u64;
        let more = self.cards.iter().filter(|card| card.records.is_some());
        let more = more.filter_map(|card| {
            let room = card.budget.as_ref()?.available() + card.lent + card.blocks_charge(extents);
            Some(room / card.record_charge() + kept)
        });
        let more = more.min().unwrap_or(u64::MAX);
        let more = usize::try_from(more).unwrap_or(usize::MAX);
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
            if !self.give_extent()? && !self.give_record()? {
                self.records.give(RecordKind::State, seat);
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Takes a seat's record back. The seat holds no block.
    pub(super) fn retire(&mut self, seat: usize) {
        self.lapse(seat);
        self.forget_kept(seat);
        self.viewed[seat] = 0;
        self.records.give(RecordKind::State, seat);
    }

    /// Promises a seat the blocks of its first `positions` positions, or answers what is missing with nothing taken. What a
    /// seat has beyond them and beyond the `held` positions it stores goes back, but for what the head has read ahead.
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
        // The head may have stored the seat's next row already, in a block behind those of its positions.
        let stored = if held > 0 { self.viewed[seat] } else { 0 };
        self.keep(seat, held.max(positions).max(stored))?;
        Ok(None)
    }

    /// What a seat misses of its first `positions` positions where the records of `waiting` requests stay. Idle records and blocks
    /// have the same memory, and a record needs a whole piece of it: once a crowd's first prompts have taken the records of those
    /// behind them, the blocks that come free lie in too many pieces to give one back. Nothing is taken.
    pub(super) fn missing_beside(
        &self,
        seat: usize,
        positions: usize,
        waiting: usize,
    ) -> Option<Shortage> {
        let wanted = self.wants(seat, positions);
        if waiting == 0 || wanted <= self.table.free_blocks() {
            return None;
        }
        let free = self.free_beside(waiting, true);
        (wanted > free).then_some(Shortage { wanted, free })
    }

    /// Whether a promise that [`Self::missing_beside`] misses nothing of would take the records of `waiting` requests all the
    /// same: [`Self::reserve`] gives idle records back before anybody asks for what is lent.
    pub(super) fn needs_the_lent(&self, seat: usize, positions: usize, waiting: usize) -> bool {
        let wanted = self.wants(seat, positions);
        waiting > 0
            && wanted > self.table.free_blocks()
            && wanted > self.free_beside(waiting, false)
    }

    /// The blocks a seat lacks of its first `positions` positions.
    fn wants(&self, seat: usize, positions: usize) -> usize {
        let needed = positions.min(self.shape.window).div_ceil(BLOCK_POSITIONS);
        needed.saturating_sub(self.held(seat))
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
            let bare = self.backed.contains(&false);
            if !self.back_extent()? && !(bare && self.give_record()?) {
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

    /// Takes back the blocks of a seat behind its first `positions` positions. The answer is how many are free now: one that a
    /// handle or another seat holds too leaves the seat and stays taken.
    fn keep(&mut self, seat: usize, positions: usize) -> io::Result<usize> {
        let given = self.table.truncate(seat, positions).map_err(other)?;
        let kept = positions.div_ceil(BLOCK_POSITIONS);
        if kept < self.rows[seat].len() {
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
    /// how many went. A block that a prefix handle holds is never written again, so a seat with such blocks gives all of
    /// its own back and has the promise in others, as far as there are any: a pass takes what is missing, or is refused.
    pub(super) fn clear(&mut self, seat: usize) -> io::Result<usize> {
        self.lapse(seat);
        self.viewed[seat] = 0;
        let promised = self.promised[seat];
        if self.table.frozen_positions(seat).map_err(other)? == 0 {
            return self.keep(seat, promised);
        }
        let given = self.keep(seat, 0)?;
        self.reserve(seat, promised)?;
        Ok(given.saturating_sub(self.held(seat)))
    }

    /// The blocks a seat has.
    pub(super) fn held(&self, seat: usize) -> usize {
        self.rows[seat].len()
    }

    // ---- what a prefix handle holds --------------------------------------------------------------

    /// Holds the blocks of a seat's first `positions` positions for a handle. They are numbered alike on every card.
    pub(super) fn share(&mut self, seat: usize, positions: usize) -> io::Result<Vec<u32>> {
        self.blank(seat, positions)?;
        let shared = self.table.share(seat, positions / BLOCK_POSITIONS);
        shared.map_err(other)
    }

    /// Gives a handle's blocks back. The answer is how many nobody holds any more.
    pub(super) fn unshare(&mut self, blocks: &[u32]) -> io::Result<usize> {
        self.table.unshare(blocks).map_err(other)
    }

    /// Begins a seat that stores nothing with a handle's blocks, and has the rest of its promise behind them.
    pub(super) fn begin_with(&mut self, seat: usize, blocks: &[u32]) -> io::Result<()> {
        self.keep(seat, 0)?;
        self.table.adopt(seat, blocks).map_err(other)?;
        self.rows[seat] = blocks.to_vec();
        self.viewed[seat] = blocks.len() * BLOCK_POSITIONS;
        self.list(seat, 0)?;
        // the blocks the seat gave are more than it lacks
        self.reserve(seat, self.promised[seat]).map(|_| ())
    }

    /// How many of `blocks` have one holder.
    pub(super) fn held_alone(&self, blocks: &[u32]) -> usize {
        let alone = |block: &&u32| self.table.holders(**block) == 1;
        blocks.iter().filter(alone).count()
    }

    /// The blocks of a seat, as the cards' lists name them.
    pub(super) fn blocks_of(&self, seat: usize) -> &[u32] {
        &self.rows[seat]
    }

    /// Has a record ready for a state of the seat inside the next call, in place of one that was kept of it: one with memory, or
    /// one more, or one that is still read, or else one whose state nobody has asked for since. The answer is false where the
    /// call has them all, or where there is no memory for the first. No step may be under way.
    pub(super) fn keep_next(&mut self, seat: usize) -> io::Result<bool> {
        self.forget_kept(seat);
        self.end_landings()?;
        let free = |room: &Self| room.idle_kept().find(|&at| room.kept[at] == Kept::Free);
        let mut at = free(self);
        if at.is_none() {
            let bare = self.kept.iter().position(|kept| *kept == Kept::Free);
            if let Some(bare) = bare
                && self.back_kept(bare)?
            {
                at = Some(bare);
            }
        }
        if at.is_none() {
            self.land()?;
            at = free(self);
        }
        let Some(at) = at.or_else(|| self.idle_kept().next()) else {
            return Ok(false);
        };
        self.kept[at] = Kept::Written { seat };
        Ok(true)
    }

    /// Gives memory to the record `at` for a state that is kept. A server that has warmed its pool has all of it in blocks, so
    /// those that lie idle go for the record, and the idle records of seats, but only where they are enough.
    fn back_kept(&mut self, at: usize) -> io::Result<bool> {
        let short = |room: &Self, extents: [u64; 2], records: usize| {
            room.cards.iter().any(|card| {
                let idle = card.blocks_charge(extents) + records as u64 * card.record_charge();
                let budget = card.budget.as_ref();
                budget.is_some_and(|budget| budget.available() + idle < card.record_charge())
            })
        };
        let idle = self.count(self.idle_extents());
        if short(self, idle, self.idle_records().len()) {
            return Ok(false);
        }
        while short(self, [0; 2], 0) && (self.give_extent()? || self.give_record()?) {}
        self.place(Piece::Record(self.zeros + 1 + at))
    }

    /// The call has ended that wrote the state of the seat at `positions`, or none for a seat that ended in it.
    pub(super) fn kept_whole(&mut self, seat: usize, positions: Option<usize>) {
        if let Some(at) = self.kept_of(seat) {
            self.kept[at] = match positions {
                Some(positions) => Kept::Whole { seat, positions },
                None => Kept::Free,
            };
        }
    }

    /// Nobody asks any more for what was kept of a seat.
    pub(super) fn forget_kept(&mut self, seat: usize) {
        self.kept_whole(seat, None);
    }

    fn kept_of(&self, seat: usize) -> Option<usize> {
        self.kept.iter().position(|kept| kept.seat() == Some(seat))
    }

    /// Whether a state of the seat at `positions` is kept.
    pub(super) fn is_kept(&self, seat: usize, positions: usize) -> bool {
        self.kept.contains(&Kept::Whole { seat, positions })
    }

    /// Opens the queues on which kept states leave.
    pub(super) fn open_landings(&mut self) -> io::Result<()> {
        let heads = self.cards.iter().filter(|card| card.records.is_some());
        self.landings.open(heads.map(|card| &card.context))
    }

    /// Begins to copy what is kept of a seat to `pages`, an address a card. Nobody may read them or give them away before
    /// [`Self::land`].
    pub(super) fn leave(&mut self, seat: usize, pages: &[u64]) -> io::Result<()> {
        self.open_landings()?;
        let at = self.kept_of(seat);
        let at = at.ok_or_else(|| refused("a state that was not kept"))?;
        let places = self.record_places(seat, true)?.into_iter().zip(pages);
        let copies = places.filter_map(|(own, &page)| own.map(|(at, bytes)| (page, at, bytes)));
        let landing = self.landings.begin(&copies.collect::<Vec<_>>())?;
        self.kept[at] = Kept::Leaving { landing };
        Ok(())
    }

    /// Frees the records whose landing is over.
    pub(super) fn end_landings(&mut self) -> io::Result<()> {
        for kept in &mut self.kept {
            if let Kept::Leaving { landing } = *kept
                && self.landings.is_over(landing)?
            {
                *kept = Kept::Free;
            }
        }
        Ok(())
    }

    /// Waits until every state that left is in its pages.
    pub(super) fn land(&mut self) -> io::Result<()> {
        self.landings.settle()?;
        self.end_landings()
    }

    /// The address on a card of the record that is kept of a seat.
    pub(super) fn kept(&self, rank: usize, seat: usize) -> Option<u64> {
        let records = self.cards[rank].records.as_ref()?;
        Some(records.slot_va(self.zeros + 1 + self.kept_of(seat)?))
    }

    /// A seat's record on each card that has one, or the one that is kept of it: its address and its bytes.
    pub(super) fn record_places(
        &self,
        seat: usize,
        kept: bool,
    ) -> io::Result<Vec<Option<(u64, usize)>>> {
        let own = if kept {
            self.kept_of(seat).map(|at| self.zeros + 1 + at)
        } else {
            let own = self.records.slot(RecordKind::State, seat);
            own.map(|slot| slot as usize)
        };
        let own = own.ok_or_else(|| refused("a seat without its record"))?;
        let cards = self.cards.iter().map(|card| {
            let records = card.records.as_ref()?;
            Some((records.slot_va(own), card.record.bytes))
        });
        Ok(cards.collect())
    }

    /// The bytes of a record on each card.
    pub(super) fn record_bytes(&self) -> Vec<usize> {
        self.cards.iter().map(|card| card.record.bytes).collect()
    }

    /// Where each card keeps the blocks and the head's part of them, in the order of the ranks.
    pub(super) fn block_homes(&self) -> Vec<BlockHomes> {
        let home = |card: &SeatCard| BlockHomes {
            blocks: (card.blocks.va(), card.shape.bytes()),
            head: { card.head.as_ref() }.map(|head| (head.va(), CacheBlock::HEAD.bytes())),
            records: { card.records.as_ref() }
                .map(|records| (records.slot_va(0), records.slot_va(1))),
            record: card.records.as_ref().map_or(0, |_| card.record.bytes),
        };
        self.cards.iter().map(home).collect()
    }

    /// The number of a seat's record, which is one on all cards.
    pub(super) fn record_slot(&self, seat: usize) -> Option<u32> {
        self.records.slot(RecordKind::State, seat)
    }

    // ---- a seat that leaves its cards ------------------------------------------------------------

    /// The bytes of all that a seat of `positions` positions keeps on each card: its record, its blocks behind it, and then the
    /// head's part of them.
    pub(super) fn seat_bytes(&self, positions: usize) -> Vec<usize> {
        let blocks = positions.div_ceil(BLOCK_POSITIONS);
        let cards = self.cards.iter();
        cards
            .map(|card| {
                let head = card.head.as_ref().map_or(0, |_| CacheBlock::HEAD.bytes());
                card.record.bytes + blocks * (card.shape.bytes() + head)
            })
            .collect()
    }

    /// The copies of all that a seat of `positions` positions keeps to `pages`, an address a card, or from there where it
    /// comes back. Blocks that lie one behind the other move as one.
    pub(super) fn moved(
        &self,
        (seat, positions): (usize, usize),
        pages: &[u64],
        back: bool,
    ) -> io::Result<Vec<Vec<Option<RecordCopy>>>> {
        let blocks = positions.div_ceil(BLOCK_POSITIONS);
        let blocks = { self.rows[seat].get(..blocks) }
            .filter(|_| pages.len() == self.cards.len())
            .ok_or_else(|| {
                refused("a seat with fewer blocks than positions, or a card without its page")
            })?;
        let way = |own: u64, page: u64, bytes: usize| match back {
            false => (page, own, bytes),
            true => (own, page, bytes),
        };
        let records = self.record_places(seat, false)?.into_iter().zip(pages);
        let records = records.map(|(own, &page)| own.map(|(own, bytes)| way(own, page, bytes)));
        let mut copies = vec![records.collect::<Vec<_>>()];
        let mut at = 0;
        for (block, count) in block_runs(blocks) {
            let cards = self.cards.iter().zip(pages);
            let run = cards.map(|(card, page)| {
                let bytes = card.shape.bytes();
                let own = card.blocks.va() + u64::from(block) * bytes as u64;
                let page = page + (card.record.bytes + at * bytes) as u64;
                Some(way(own, page, count * bytes))
            });
            copies.push(run.collect());
            let cards = self.cards.iter().zip(pages);
            let run = cards.map(|(card, page)| {
                let head = card.head.as_ref()?;
                let bytes = CacheBlock::HEAD.bytes();
                let own = head.va() + u64::from(block) * bytes as u64;
                let page = page + (card.record.bytes + blocks.len() * card.shape.bytes()) as u64;
                Some(way(own, page + (at * bytes) as u64, count * bytes))
            });
            copies.push(run.collect());
            at += count;
        }
        copies.retain(|cards| cards.iter().any(Option::is_some));
        Ok(copies)
    }

    // ---- what the prediction head keeps of the seats ----------------------------------------------

    /// Has every block keep the head's rows too. The answer is false, with nothing changed, where the last card has no room for
    /// those of the blocks that hold something. No step may be under way.
    pub(super) fn open_view(&mut self) -> io::Result<bool> {
        let pieces = SeatRoomShape::head_pieces(self.shape.extents());
        let bytes = SeatRoomShape::HEAD_PIECE_BYTES;
        // What lies idle has its memory anew, with a part for the head.
        while self.give_extent()? {}
        let mut held = self
            .backed_extents()
            .map(|extent| extent / HEAD_EXTENTS)
            .collect::<Vec<_>>();
        held.dedup();
        let Some(card) = self.cards.last_mut().filter(|card| card.head.is_none()) else {
            return Err(refused("a second prediction head beside the seats"));
        };
        let mut head = match card.budget.clone() {
            Some(budget) => SlotArena::reserve_under(&card.context, pieces, bytes, budget)?,
            None => SlotArena::reserve(&card.context, pieces, bytes)?,
        };
        let placed = held.iter().try_for_each(|&piece| {
            head.map(&card.context, piece)?;
            Ok(())
        });
        card.head = Some(head);
        self.viewed.fill(0);
        match placed {
            Ok(()) => {
                self.most = self.whole();
                Ok(true)
            }
            Err(error) => {
                self.close_view();
                if short(&error) { Ok(false) } else { Err(error) }
            }
        }
    }

    /// The blocks keep the head's rows no more. No step may be under way.
    pub(super) fn close_view(&mut self) {
        if let Some(card) = self.cards.last_mut() {
            // The arena gives its pieces and their charge back.
            card.head = None;
        }
        self.most = self.whole();
    }

    /// The blocks a lone seat could have now, were it the only holder.
    fn whole(&self) -> usize {
        let held = (0..self.shape.blocks).filter(|&block| self.table.holders(block as u32) > 0);
        self.free() + held.count()
    }

    /// Where the head's rows begin on the last card: the keys and the values of either run of sixteen positions of a block, and
    /// the index rows. None without a head.
    pub(super) fn view(&self) -> Option<HeadHomes> {
        let first = self.cards.last()?.head.as_ref()?.va();
        let at = |place: usize| first + place as u64;
        let own = CacheBlock::HEAD;
        Some(HeadHomes {
            runs: [0, 1].map(|run| (at(own.keys(run)), at(own.values(run)))),
            index: at(own.index(0)),
        })
    }

    /// The entry of a row of the head: where the row before it lies, the seat's list, and the places of the codes and of the
    /// index row of its own `position`.
    pub(super) fn view_entry(
        &self,
        before: u64,
        seat: usize,
        position: usize,
    ) -> io::Result<[u8; ENTRY_BYTES]> {
        let first = self.view().ok_or_else(|| refused("a row of no head"))?;
        let block = self.rows[seat].get(position / BLOCK_POSITIONS);
        let block = *block.ok_or_else(|| refused("a position without its block"))? as usize;
        let behind = (block * CacheBlock::HEAD.bytes()) as u64;
        let within = position % BLOCK_POSITIONS;
        let (run, place) = (within / GRID_BLOCK_POSITIONS, within % GRID_BLOCK_POSITIONS);
        let [_, list] = self.entry(self.cards.len() - 1, seat);
        Ok(entry_bytes([
            before,
            list,
            first.runs[run].0 + behind + (place * CODES) as u64,
            // The store adds where the index rows begin in a block.
            first.runs[0].0 + behind + (within * NANO_INDEX_COLUMNS) as u64,
        ]))
    }

    /// Makes zeros of the head's rows that a seat has not read in front of the position `to`, so that what an earlier seat left
    /// there is nobody's. No packet in flight reads them.
    pub(super) fn blank(&mut self, seat: usize, to: usize) -> io::Result<()> {
        let from = self.viewed[seat];
        let Self {
            cards,
            rows,
            viewed,
            ..
        } = self;
        let Some(head) = cards.last_mut().and_then(|card| card.head.as_mut()) else {
            return Ok(());
        };
        const HEAD_BLOCKS: usize = HEAD_EXTENTS * EXTENT_BLOCKS;
        let own = CacheBlock::HEAD;
        for start in (from..to).filter(|at| *at == from || at.is_multiple_of(GRID_BLOCK_POSITIONS))
        {
            let end = to.min((start / GRID_BLOCK_POSITIONS + 1) * GRID_BLOCK_POSITIONS);
            let block = rows[seat].get(start / BLOCK_POSITIONS);
            let block = *block.ok_or_else(|| refused("a position without its block"))? as usize;
            let within = start % BLOCK_POSITIONS;
            let (run, place) = (within / GRID_BLOCK_POSITIONS, within % GRID_BLOCK_POSITIONS);
            let first = block % HEAD_BLOCKS * own.bytes();
            for (at, bytes) in [
                (own.keys(run) + place * CODES, CODES),
                (own.values(run) + place * CODES, CODES),
                (
                    own.index(0) + within * NANO_INDEX_COLUMNS,
                    NANO_INDEX_COLUMNS,
                ),
            ] {
                head.zero_range(block / HEAD_BLOCKS, first + at, (end - start) * bytes)?;
            }
        }
        viewed[seat] = from.max(to);
        Ok(())
    }

    /// The rows the head stored of a seat from `position` on are nobody's: the call that ran them was dropped.
    pub(super) fn unsees(&mut self, seat: usize, position: usize) {
        self.viewed[seat] = self.viewed[seat].min(position);
    }

    /// A seat has come back with the head's rows of all its positions.
    pub(super) fn came_back(&mut self, seat: usize, positions: usize) {
        self.viewed[seat] = positions;
    }

    /// The head stores the row of a seat at `position`, behind all that it has read of it before or among that.
    pub(super) fn sees(&mut self, seat: usize, position: usize) -> io::Result<()> {
        if position > self.viewed[seat] {
            self.blank(seat, position)?;
        }
        self.viewed[seat] = self.viewed[seat].max(position + 1);
        Ok(())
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
        let index = if shape.indexes > 0 {
            first + (within * NANO_INDEX_COLUMNS) as u64
        } else {
            scrap
        };
        let [record, list] = self.entry(rank, seat);
        Ok(entry_bytes([record, list, codes, index]))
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

/// The bytes of an entry.
fn entry_bytes(words: [u64; ENTRY_BYTES / 8]) -> [u8; ENTRY_BYTES] {
    let mut bytes = [0; ENTRY_BYTES];
    for (part, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(words) {
        *part = word.to_le_bytes();
    }
    bytes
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
    /// What it grants for so many pieces of the blocks, and of the head's part of them.
    fn blocks_charge(&self, [extents, heads]: [u64; 2]) -> u64 {
        let head = self.head.as_ref().map_or(0, SlotArena::slot_charge);
        extents * self.blocks.slot_charge() + heads * head
    }
    /// Where a piece lies on the card: the arenas that have a part of it, and the number of the part in each.
    fn arenas(&mut self, piece: Piece) -> (&NativeContext, [Option<(&mut SlotArena, usize)>; 2]) {
        let parts = match piece {
            Piece::Blocks(extent) => {
                let head = self.head.as_mut();
                let head = head.map(|head| (head, extent / HEAD_EXTENTS));
                [Some((&mut self.blocks, extent)), head]
            }
            Piece::Record(slot) => [self.records.as_mut().map(|own| (own, slot)), None],
        };
        (&self.context, parts)
    }
    /// Writes bytes at a place of a block.
    fn write(&mut self, block: usize, place: usize, bytes: &[u8]) -> io::Result<()> {
        let within = block % EXTENT_BLOCKS * self.shape.bytes() + place;
        self.blocks.write(block / EXTENT_BLOCKS, within, bytes)
    }
}

#[cfg(test)]
impl SeatRoom {
    /// Takes the memory of all blocks that hold nothing, as a seat that needs a record does. The answer is how many of the head's
    /// pieces went.
    pub(super) fn bare(&mut self) -> usize {
        let pieces = |room: &Self| {
            let head = room.cards.last().and_then(|card| card.head.as_ref());
            head.map_or(0, |head| {
                (0..head.slots()).filter(|&at| head.is_mapped(at)).count()
            })
        };
        let before = pieces(self);
        while self.give_extent().unwrap() {}
        before - pieces(self)
    }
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
                    shape.indexes > 0,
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
    // 640 bytes a position of the head's, whole blocks of 256 codes, and each half as its card's in a pair.
    let head = CacheBlock::HEAD;
    assert_eq!((head.bytes(), head.units()), (BLOCK_POSITIONS * 640, 80));
    assert_eq!([head.keys(1), head.values(1)], [8_192, 12_288]);
    assert_eq!(head.slot(&[7, 3], 17), Some(3 * 80 + 1));
    let pieces = [0, 1].map(|rank| SeatRoomShape::extent_bytes(CacheBlock::of(rank, 2)));
    for bytes in pieces.into_iter().chain([SeatRoomShape::HEAD_PIECE_BYTES]) {
        assert_eq!(bytes % (2 << 20), 0);
    }
    let shape = CacheBlock::of(1, 2);
    assert_eq!(shape.slot(&[7, 3], 17), Some(3 * 384 + 1));
    assert_eq!(shape.slot(&[7, 3], 32), None);
}
