// =============================================================================
// File: seats.rs
// Description: Which slots of the records and which blocks of the cache the seats of a Nano tensor group have.
// Example: let slot = seats.hold(seat)?.ok_or(short)?; seats.stands(seat, position, slot)?;
// =============================================================================

//! The slots are [`StateSlots`]: a seat brings its own, the one that its prompt walks and the one that its rows run over, or it
//! gets none and waits. The slots behind rows that may be taken back, and those of states that prompts keep on their way, are
//! lent from memory that nobody was promised, and go back when positions want it.
//!
//! **Rows without slots of their own run twice.** A run that finds none to borrow runs over a slot that its seat was promised:
//! the picks are the same, and the seat's state stays as it was. The rows that the seat keeps then run once more from that
//! state, in place. A row has the bits of a decode row in whatever pass it runs, so the state, the cache rows and the picks behind
//! them are those of a run that kept a slot a row.

use super::places::KEPT_ROWS;
use super::records::SlotRanges;
use crate::engine::EngineError;
use crate::nano_seats::NanoSeatPlaces;
use tenta_pool_runtime::state_slots::{SlotMemory, StateSlots};
use tenta_schedule::nemochonk::SNAPSHOT_GRID;
use tenta_tensor_parallel::nemochonk::group::block_positions;

/// Why a group does not name a seat.
const NO_SEAT: &str = "no such Nano seat";

/// The most slots that get memory for the rows of one call. A slot costs a card's driver a tenth of a millisecond, and the rows
/// that find none run over the slot of their seat.
const NEW_IN_A_CALL: usize = 32;

/// The rows of a seat's last verify, until the seat keeps some of them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum Tried {
    #[default]
    Nothing,
    /// One row, which the seat keeps already.
    Step,
    /// The slot behind every row.
    Behind(Vec<usize>),
    /// The words of rows that ran over a slot that is somebody else's by now.
    Again(Vec<u32>),
}

/// Where the rows of a run leave their states.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RunSlots {
    /// Every row behind itself.
    Behind(Vec<usize>),
    /// All rows over one slot, which the pass picks.
    Over,
}

#[derive(Clone, Default)]
struct Seat {
    position: usize,
    /// The slot of its state, while it holds a record.
    slot: Option<usize>,
    /// A reservation may arrive before the first step takes a state.
    promised: bool,
    /// The blocks that it was told, in the order of its positions.
    blocks: Vec<u32>,
    tried: Tried,
    /// The positions before the state that its prompt keeps on its way.
    asked: Option<usize>,
    /// Whether its last row ended a prompt as a decode row, where the prompt's other rows are those of a wide pass.
    decoded: bool,
}

/// A state that a prompt kept on its way: whose it is, the positions before it and its slot.
#[derive(Clone, Copy)]
struct Kept {
    seat: usize,
    at: usize,
    slot: usize,
    /// Whether somebody has copied it.
    read: bool,
}

/// The seats of a group, which are the same on every card.
pub(super) struct Seats<M = SlotRanges> {
    seats: Vec<Seat>,
    slots: StateSlots,
    memory: M,
    /// The slots that memory promised to nobody has room for, and those that the call which runs may still give memory to.
    room: usize,
    fresh: usize,
    /// The states that prompts kept, the oldest first.
    kept: Vec<Kept>,
    /// The positions behind a kept state from which on nobody asks for it any more: its prompt ended at most two steps of the
    /// store's grid behind it, and the page is read before the seat's first decode rows.
    late: usize,
    places: NanoSeatPlaces,
    /// The blocks that the cache has, and the positions of one.
    pool: usize,
    block: usize,
}

impl Seats {
    /// The slots that a card reserves addresses for: what the seats are promised, one a row that may be taken back and one a
    /// state that a prompt keeps.
    pub const fn slots(places: &NanoSeatPlaces) -> usize {
        StateSlots::most(places.seats, KEPT_ROWS + places.seats)
    }
}

impl<M: SlotMemory<Error = EngineError>> Seats<M> {
    /// The seats over a cache of `pool` blocks, which `ranks` cards divide.
    pub fn new(places: NanoSeatPlaces, pool: usize, ranks: usize, memory: M) -> Self {
        Self {
            seats: vec![Seat::default(); places.seats],
            slots: StateSlots::new(places.seats, KEPT_ROWS + places.seats),
            memory,
            room: usize::MAX,
            fresh: NEW_IN_A_CALL,
            kept: Vec::new(),
            late: 2 * block_positions(ranks).max(SNAPSHOT_GRID as usize),
            places,
            pool,
            block: block_positions(ranks),
        }
    }

    pub const fn memory_mut(&mut self) -> &mut M {
        &mut self.memory
    }

    /// The table of the slots, for what they count.
    pub const fn table(&self) -> &StateSlots {
        &self.slots
    }

    /// So many slots have room in memory that nobody was promised.
    pub const fn lends(&mut self, slots: usize) {
        self.room = slots;
    }

    /// The slots that [`Self::lends`] still has room for.
    pub const fn lent(&self) -> usize {
        self.room
    }

    /// A call begins, whose rows may give [`NEW_IN_A_CALL`] slots memory.
    pub const fn opens(&mut self) {
        self.fresh = NEW_IN_A_CALL;
    }

    /// The most blocks of a seat, which is what lies between two seats' blocks on a card.
    pub const fn window_blocks(&self) -> usize {
        self.places.window
    }

    pub const fn pool(&self) -> usize {
        self.pool
    }

    /// The positions of a block, of which every card keeps an equal part.
    pub const fn block(&self) -> usize {
        self.block
    }

    /// The positions that a seat may have.
    pub const fn window(&self) -> usize {
        self.places.window * self.block
    }

    /// The blocks that the seat was told, in the order of its positions.
    pub fn blocks(&self, seat: usize) -> &[u32] {
        self.seats.get(seat).map_or(&[], |seat| &seat.blocks)
    }

    fn seat(&mut self, seat: usize) -> Result<&mut Seat, EngineError> {
        Ok(self.seats.get_mut(seat).ok_or(NO_SEAT)?)
    }

    pub fn position(&self, seat: usize) -> usize {
        self.seats.get(seat).map_or(0, |seat| seat.position)
    }

    /// The slot of the seat's state.
    pub fn slot(&self, seat: usize) -> Result<usize, EngineError> {
        let slot = self.seats.get(seat).and_then(|seat| seat.slot);
        Ok(slot.ok_or("a Nano seat without a record")?)
    }

    pub fn holds(&self, seat: usize) -> bool {
        self.seats.get(seat).is_some_and(|seat| seat.slot.is_some())
    }

    /// Whether so many rows of the seat may stand behind its last one.
    pub fn takes(&self, seat: usize, rows: usize) -> bool {
        self.seats.get(seat).is_some_and(|own| {
            let end = own.position + rows;
            own.slot.is_some() && end <= self.window() && end <= own.blocks.len() * self.block
        })
    }

    /// Remember the reservation even when the seat has no record yet.
    pub fn promise(&mut self, seat: usize, promised: bool) {
        if let Some(own) = self.seats.get_mut(seat) {
            own.promised = promised;
            self.protect();
        }
    }

    fn protect(&mut self) {
        let waiting = self
            .seats
            .iter()
            .filter(|own| own.promised && own.slot.is_none());
        self.slots.protect(waiting.count());
    }

    /// A slot for a pass that is no seat's, and its way back.
    pub fn borrow(&mut self) -> Result<usize, EngineError> {
        let mut room = 1;
        let slot = self.slots.lend(1, &mut self.memory, &mut room)?;
        let slot = slot.and_then(|slots| slots.first().copied());
        Ok(slot.ok_or("no room for a Nano state")?)
    }

    pub fn give(&mut self, slot: usize) {
        self.slots.give(slot);
    }

    /// The slot that a seat's prompt walks, or one that rows run over. The seats were promised both.
    pub fn beside(&mut self) -> Result<usize, EngineError> {
        Ok(self
            .slots
            .take_beside()
            .ok_or("more work on Nano seats at once than they were promised slots for")?)
    }

    /// The slots that [`Self::beside`] still gives.
    pub fn left_beside(&self) -> usize {
        self.slots.left_beside()
    }

    /// A slot for a state that a prompt keeps on its way, where one can be lent.
    pub fn spare(&mut self) -> Result<Option<usize>, EngineError> {
        let given = self.room.min(1);
        let mut new = given;
        let slot = self.slots.lend(1, &mut self.memory, &mut new)?;
        self.room -= given - new;
        Ok(slot.and_then(|slots| slots.first().copied()))
    }

    /// Let the seat's next prompt keep the state behind its first `at` positions. Another place than before is another prompt's.
    pub fn keeps_at(&mut self, seat: usize, at: Option<usize>) {
        if let Some(own) = self.seats.get_mut(seat)
            && std::mem::replace(&mut own.asked, at) != at
        {
            self.drop_kept(|kept| kept.seat == seat);
        }
    }

    /// The positions of the seat before the state that its prompt keeps.
    pub fn asked(&self, seat: usize) -> Option<usize> {
        self.seats.get(seat).and_then(|seat| seat.asked)
    }

    /// The seat's prompt left the state behind its first `at` positions in `slot`.
    pub fn keeps(&mut self, seat: usize, at: usize, slot: usize) {
        self.drop_kept(|kept| kept.seat == seat);
        self.kept.push(Kept {
            seat,
            at,
            slot,
            read: false,
        });
    }

    /// The slot of the state that the seat's prompt kept behind its first `at` positions.
    pub fn kept(&self, seat: usize, at: usize) -> Option<usize> {
        let own = self
            .kept
            .iter()
            .find(|kept| (kept.seat, kept.at) == (seat, at));
        own.map(|kept| kept.slot)
    }

    /// Somebody has a copy of the state that the seat's prompt kept, on its way at least.
    pub fn read(&mut self, seat: usize) {
        let own = self.kept.iter_mut().filter(|kept| kept.seat == seat);
        own.for_each(|kept| kept.read = true);
    }

    fn drop_kept(&mut self, which: impl Fn(&Kept) -> bool) {
        for kept in self.kept.extract_if(.., |kept| which(kept)) {
            self.slots.give(kept.slot);
        }
    }

    /// Whether nobody asks for a kept state any more.
    fn done(seats: &[Seat], late: usize, kept: &Kept) -> bool {
        kept.read
            || seats
                .get(kept.seat)
                .is_none_or(|seat| seat.position > kept.at + late)
    }

    fn drop_done(&mut self) {
        let seats = std::mem::take(&mut self.seats);
        let late = self.late;
        self.drop_kept(|kept| Self::done(&seats, late, kept));
        self.seats = seats;
    }

    /// Whether [`Self::trim`] finds anything, so that nobody waits for the cards in vain.
    pub fn trims(&self) -> bool {
        self.slots.trims() || !self.kept.is_empty()
    }

    /// Give the cards the memory of every slot that no seat has or was promised: the kept states that somebody has read among
    /// them, and where that is nothing, the others too. No pass may use one of them. The answer is the slots that went.
    pub fn trim(&mut self) -> Result<usize, EngineError> {
        self.drop_done();
        let went = self.slots.trim(&mut self.memory)?;
        if went > 0 {
            return Ok(went);
        }
        self.drop_kept(|_| true);
        self.slots.trim(&mut self.memory)
    }

    /// Whether the seat's state is that of a longer prompt at the same row.
    pub fn stands_in_a_prompt(&self, seat: usize) -> bool {
        self.seats.get(seat).is_some_and(|seat| !seat.decoded)
    }

    /// The seat's last row ended a prompt as a decode row.
    pub fn ends_decoded(&mut self, seat: usize) -> Result<(), EngineError> {
        self.seat(seat)?.decoded = true;
        Ok(())
    }

    /// The seat goes on behind `position` rows that it did not run, on the state that a page brings.
    pub fn starts_at(&mut self, seat: usize, position: usize) -> Result<(), EngineError> {
        if position > self.window() {
            return Err(NO_SEAT.into());
        }
        self.seat(seat)?.position = position;
        Ok(())
    }

    /// Give the seat a slot for its state, with those that its work needs beside it. `None`: there is no room for them, also not
    /// in the slots of kept states, and nothing was taken.
    pub fn hold(&mut self, seat: usize) -> Result<Option<usize>, EngineError> {
        let reserved = self.seat(seat)?.promised;
        loop {
            if let Some(slot) = self.slots.take_own(&mut self.memory, reserved)? {
                self.seat(seat)?.slot = Some(slot);
                self.protect();
                return Ok(Some(slot));
            }
            let (seats, late) = (&self.seats, self.late);
            let oldest = { self.kept.iter() }.position(|kept| Self::done(seats, late, kept));
            let oldest = oldest.or_else(|| (!self.kept.is_empty()).then_some(0));
            let Some(oldest) = oldest else {
                return Ok(None);
            };
            let kept = self.kept.remove(oldest);
            self.slots.give(kept.slot);
        }
    }

    /// The seat stands at `position` with the state of `slot`, and gives the one it had back.
    pub fn stands(&mut self, seat: usize, position: usize, slot: usize) -> Result<(), EngineError> {
        let own = self.seat(seat)?;
        own.position = position;
        own.decoded = false;
        if let Some(before) = own.slot.replace(slot) {
            self.slots.adopt(before, slot);
        }
        Ok(())
    }

    /// The seat's next rows, of these words, may be taken back: where they leave their states. One row alone is a step of the
    /// seat, over its own state.
    pub fn tries(&mut self, seat: usize, words: &[u32]) -> Result<RunSlots, EngineError> {
        self.forget(seat)?;
        if words.len() == 1 {
            let slot = self.slot(seat)?;
            self.seat(seat)?.tried = Tried::Step;
            return Ok(RunSlots::Behind(vec![slot]));
        }
        let given = self.room.min(self.fresh);
        let mut new = given;
        let behind = self.slots.lend(words.len(), &mut self.memory, &mut new)?;
        self.room -= given - new;
        self.fresh -= given - new;
        let (tried, slots) = match behind {
            Some(slots) => (Tried::Behind(slots.clone()), RunSlots::Behind(slots)),
            None => (Tried::Again(words.to_vec()), RunSlots::Over),
        };
        self.seat(seat)?.tried = tried;
        Ok(slots)
    }

    /// Nobody asks for the rows of the seat's verify any more.
    pub fn forget(&mut self, seat: usize) -> Result<(), EngineError> {
        if let Tried::Behind(slots) = std::mem::take(&mut self.seat(seat)?.tried) {
            slots.into_iter().for_each(|slot| self.give(slot));
        }
        Ok(())
    }

    /// The seat keeps the first rows of its verify. The answer is the words of those that have to run once more, on the seat's
    /// own slot: the seat stands behind them once they have.
    pub fn keep(&mut self, seat: usize, rows: usize) -> Result<Vec<u32>, EngineError> {
        let own = self.seat(seat)?;
        let position = own.position + rows;
        let tried = match &own.tried {
            Tried::Nothing => 0,
            Tried::Step => {
                own.tried = Tried::Nothing;
                return if rows == 1 {
                    Ok(Vec::new())
                } else {
                    Err("a Nano seat takes a step back".into())
                };
            }
            Tried::Behind(slots) => slots.len(),
            Tried::Again(words) => words.len(),
        };
        if rows > tried {
            return Err("a Nano seat keeps more rows than it tried".into());
        }
        let mut again = Vec::new();
        match &mut own.tried {
            Tried::Behind(slots) if rows > 0 => {
                let slot = slots.remove(rows - 1);
                self.stands(seat, position, slot)?;
            }
            Tried::Again(words) => {
                again = std::mem::take(words);
                again.truncate(rows);
            }
            _ => {}
        }
        self.forget(seat)?;
        Ok(again)
    }

    /// The seat starts again at position zero.
    pub fn begin(&mut self, seat: usize) -> Result<(), EngineError> {
        self.forget(seat)?;
        self.drop_kept(|kept| kept.seat == seat);
        let own = self.seat(seat)?;
        own.position = 0;
        own.decoded = false;
        Ok(())
    }

    /// The seat gives its slots back.
    pub fn leave(&mut self, seat: usize) -> Result<(), EngineError> {
        self.begin(seat)?;
        let own = self.seat(seat)?;
        own.blocks.clear();
        own.promised = false;
        if let Some(slot) = own.slot.take() {
            self.give(slot);
        }
        self.protect();
        Ok(())
    }

    /// The seat has these blocks now. The answer is how many of the first ones it had already.
    pub fn place(&mut self, seat: usize, blocks: &[u32]) -> Result<usize, EngineError> {
        if blocks.len() > self.places.window {
            return Err("more blocks than a Nano seat's window".into());
        }
        if blocks.iter().any(|&block| block as usize >= self.pool) {
            return Err(crate::engine::POOL_FULL.into());
        }
        let own = &mut self.seat(seat)?.blocks;
        let same = own.iter().zip(blocks).take_while(|(a, b)| a == b);
        let same = same.count();
        own.truncate(same);
        own.extend(&blocks[same..]);
        Ok(same)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A memory of so many slots.
    struct Counted {
        left: usize,
    }

    impl SlotMemory for Counted {
        type Error = EngineError;

        fn map_slot(&mut self, _slot: usize) -> Result<bool, EngineError> {
            let has = self.left > 0;
            self.left -= usize::from(has);
            Ok(has)
        }

        fn unmap_slot(&mut self, _slot: usize) -> Result<(), EngineError> {
            self.left += 1;
            Ok(())
        }
    }

    fn seats(count: usize, left: usize) -> Seats<Counted> {
        let places = NanoSeatPlaces {
            seats: count,
            ..NanoSeatPlaces::alone(64)
        };
        Seats::new(places, 16, 1, Counted { left })
    }

    fn behind(seats: &mut Seats<Counted>, words: &[u32]) -> Vec<usize> {
        match seats.tries(0, words).unwrap() {
            RunSlots::Behind(slots) => slots,
            RunSlots::Over => panic!("no slot was lent"),
        }
    }

    /// A reservation ahead of a step has first claim on idle slots. Verify replays and a
    /// prompt skips its optional copy so the new seat can still take its record.
    #[test]
    fn a_promise_before_a_step_beats_every_loan() {
        let mut seats = seats(3, 6);
        seats.hold(0).unwrap().unwrap();
        seats.hold(1).unwrap().unwrap();
        seats.leave(1).unwrap();
        seats.lends(0);
        seats.promise(1, true);
        assert_eq!(seats.tries(0, &[3, 5, 7]).unwrap(), RunSlots::Over);
        assert_eq!(seats.spare().unwrap(), None);
        assert_eq!(seats.trim().unwrap(), 0);
        assert_eq!(seats.keep(0, 2).unwrap(), [3, 5]);
        assert_eq!(seats.hold(2).unwrap(), None);
        seats.hold(1).unwrap().unwrap();
        assert_eq!(seats.memory.left, 0);
        seats.leave(1).unwrap();
        seats.promise(1, true);
        seats.promise(1, false);
        assert_eq!(behind(&mut seats, &[3, 5, 7]).len(), 3);
    }

    /// A seat that keeps some rows of a verify stands on the slot behind the last of them, and every other slot is free again.
    #[test]
    fn a_seat_takes_the_slot_behind_the_rows_it_keeps() {
        let mut seats = seats(1, 100);
        seats.hold(0).unwrap().unwrap();
        seats.place(0, &[3, 1]).unwrap();
        for (kept, position) in [(2, 2), (3, 5), (0, 5), (1, 6)] {
            let tried = behind(&mut seats, &[7, 8, 9]);
            let before = seats.slot(0).unwrap();
            assert!(seats.keep(0, kept).unwrap().is_empty());
            let slot = if kept == 0 { before } else { tried[kept - 1] };
            assert_eq!(seats.slot(0).unwrap(), slot);
            assert_eq!(seats.position(0), position);
            // three of the seat, and the three that were lent once
            assert_eq!(seats.table().mapped(), 6);
        }
        assert!(seats.takes(0, 26) && !seats.takes(0, 27));
        assert!(seats.keep(0, 1).is_err());
        assert_eq!(seats.trim().unwrap(), 3);
        seats.leave(0).unwrap();
        assert_eq!((seats.trim().unwrap(), seats.table().mapped()), (3, 0));
        assert!(seats.place(0, &[16]).is_err() && seats.slot(0).is_err());
    }

    /// Rows that find no slot of their own leave the seat where it stood, and the ones that it keeps are named to run again. The
    /// seat moves once they have.
    #[test]
    fn rows_without_slots_run_again_from_the_state_before_them() {
        for (left, room) in [(3, usize::MAX), (100, 2)] {
            let mut seats = seats(1, left);
            seats.hold(0).unwrap().unwrap();
            let own = seats.slot(0).unwrap();
            for kept in 0..=3 {
                seats.lends(room);
                assert_eq!(seats.tries(0, &[7, 8, 9]).unwrap(), RunSlots::Over);
                assert_eq!(seats.keep(0, kept).unwrap(), [7, 8, 9][..kept]);
                assert_eq!((seats.slot(0).unwrap(), seats.position(0)), (own, 0));
                assert!(seats.keep(0, 1).is_err(), "rows are kept once");
            }
            seats.tries(0, &[7, 8, 9]).unwrap();
            assert!(seats.keep(0, 4).is_err());
            seats.forget(0).unwrap();
            assert!(seats.keep(0, 1).is_err());
        }
    }

    /// The rows of one call give so many slots memory at most, whatever room there is, and the next call goes on from there.
    #[test]
    fn a_call_gives_few_slots_memory() {
        let mut seats = seats(3, 1000);
        for seat in 0..3 {
            seats.hold(seat).unwrap().unwrap();
        }
        let before = seats.table().mapped();
        let words = [7; NEW_IN_A_CALL / 2];
        for (call, given) in [(0, 2), (1, 3)] {
            seats.opens();
            let tried = [0, 1, 2].map(|seat| seats.tries(seat, &words).unwrap());
            let behind = tried.iter().filter(|&own| *own != RunSlots::Over);
            assert_eq!(behind.count(), given, "call {call}");
            (0..3).for_each(|seat| seats.forget(seat).unwrap());
        }
        assert_eq!(seats.table().mapped(), before + 3 * words.len());
    }

    /// However many seats verify in a round without a slot to borrow, there is one at least for a run to go over, also beside a
    /// prompt call of as many seats as one takes.
    #[test]
    fn runs_without_slots_always_find_one_to_go_over() {
        for count in [1, 3, 16, 17, 32, 128] {
            let mut seats = seats(count, count + 2 * count.min(16));
            for seat in 0..count {
                seats.hold(seat).unwrap().unwrap();
            }
            for seat in 0..count {
                assert_eq!(seats.tries(seat, &[1, 2]).unwrap(), RunSlots::Over);
            }
            for _ in 0..count.min(16) {
                seats.beside().unwrap();
            }
            assert_eq!(seats.left_beside(), count.min(16));
            let own: Vec<_> = (0..count).map(|seat| seats.slot(seat).unwrap()).collect();
            let over = seats.beside().unwrap();
            assert!(!own.contains(&over), "a run goes over a seat's own state");
        }
    }

    /// A kept state stands until its seat has another prompt or starts again, or until somebody needs the slot: first those that
    /// were read, then the oldest.
    #[test]
    fn a_kept_state_gives_its_slot_to_a_seat() {
        // three seats with what they are promised, and three kept states
        let mut seats = seats(5, 12);
        for seat in 0..3 {
            seats.hold(seat).unwrap().unwrap();
            seats.keeps_at(seat, Some(32));
        }
        let own = [0, 1, 2].map(|seat| {
            let slot = seats.spare().unwrap().unwrap();
            seats.keeps(seat, 32, slot);
            slot
        });
        assert!(seats.spare().unwrap().is_none());
        assert_eq!([0, 1, 2].map(|seat| seats.kept(seat, 32).unwrap()), own);
        assert!(seats.kept(0, 64).is_none() && seats.kept(3, 32).is_none());
        // the read one goes first
        seats.read(1);
        assert_eq!(seats.trim().unwrap(), 1);
        assert!(seats.kept(0, 32).is_some() && seats.kept(1, 32).is_none());
        // a seat takes them all where it needs them
        seats.hold(3).unwrap().unwrap();
        assert!(seats.kept(0, 32).is_none() && seats.kept(2, 32).is_none());
        assert_eq!(seats.hold(4).unwrap(), None);
        assert!(!seats.holds(4));
        // the same place again leaves the state, and another one or a new start ends it
        seats.leave(3).unwrap();
        for seat in [0, 1] {
            let slot = seats.spare().unwrap().unwrap();
            seats.keeps(seat, 32, slot);
        }
        seats.keeps_at(0, Some(32));
        assert!(seats.kept(0, 32).is_some());
        seats.keeps_at(0, Some(64));
        seats.begin(1).unwrap();
        assert!(seats.kept(0, 32).is_none() && seats.kept(1, 32).is_none());
    }

    /// A state that nobody read goes when its seat is far behind it, or when nothing else is left to give.
    #[test]
    fn a_state_that_nobody_reads_goes_in_the_end() {
        let mut seats = seats(2, 100);
        for seat in 0..2 {
            let slot = seats.hold(seat).unwrap().unwrap();
            seats.stands(seat, 40, slot).unwrap();
            let kept = seats.spare().unwrap().unwrap();
            seats.keeps(seat, 32, kept);
        }
        let slot = seats.slot(0).unwrap();
        seats.stands(0, 32 + seats.late + 1, slot).unwrap();
        assert_eq!(seats.trim().unwrap(), 1);
        assert!(seats.kept(0, 32).is_none() && seats.kept(1, 32).is_some());
        assert!(seats.trims());
        assert_eq!(seats.trim().unwrap(), 1);
        assert!(seats.kept(1, 32).is_none() && !seats.trims());
    }

    /// A seat whose last row ended a prompt as a decode row has no state of a longer prompt, until it takes another row.
    #[test]
    fn a_decode_row_at_the_end_of_a_prompt_is_no_state_of_a_longer_one() {
        let mut seats = seats(1, 100);
        let slot = seats.hold(0).unwrap().unwrap();
        seats.stands(0, 32, slot).unwrap();
        assert!(seats.stands_in_a_prompt(0));
        seats.ends_decoded(0).unwrap();
        assert!(!seats.stands_in_a_prompt(0));
        seats.stands(0, 33, slot).unwrap();
        assert!(seats.stands_in_a_prompt(0));
        assert!(seats.starts_at(0, 65).is_err() && seats.position(0) == 33);
    }
}
