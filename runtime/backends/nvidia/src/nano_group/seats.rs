// =============================================================================
// File: seats.rs
// Description: Which slots of the records and which blocks of the cache the seats of a Nano tensor group have.
// Example: let slot = seats.free()?; seats.stands(seat, position, slot)?;
// =============================================================================

use super::places::KEPT_ROWS;
use crate::emitter::kernels::nano_chain::BLOCK_POSITIONS;
use crate::engine::EngineError;
use crate::nano_seats::NanoSeatPlaces;

/// Why a group does not name a seat.
const NO_SEAT: &str = "no such Nano seat";

#[derive(Clone, Default)]
struct Seat {
    position: usize,
    /// The slot of its state, while it holds a record.
    slot: Option<usize>,
    /// The blocks that it was told, in the order of its positions.
    blocks: Vec<u32>,
    /// The slots behind the rows of its last verify, until the seat keeps some.
    tried: Vec<usize>,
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
}

/// The seats of a group, which are the same on every card.
pub(super) struct Seats {
    seats: Vec<Seat>,
    /// The slots that nobody has, the next one last.
    free: Vec<usize>,
    /// The states that prompts kept, the oldest first. Whoever needs a slot takes the oldest one's.
    kept: Vec<Kept>,
    places: NanoSeatPlaces,
    /// The blocks that the cache has.
    pool: usize,
}

impl Seats {
    /// The slots of a card: one a seat, one a row that may be taken back and those of the prompts that may stop.
    pub fn slots(places: &NanoSeatPlaces) -> usize {
        places.seats + KEPT_ROWS + places.copies
    }

    pub fn new(places: NanoSeatPlaces, pool: usize) -> Self {
        Self {
            seats: vec![Seat::default(); places.seats],
            free: (0..Self::slots(&places)).rev().collect(),
            kept: Vec::new(),
            places,
            pool,
        }
    }

    /// The most blocks of a seat, which is what lies between two seats' blocks on a card.
    pub const fn window_blocks(&self) -> usize {
        self.places.window
    }

    pub const fn pool(&self) -> usize {
        self.pool
    }

    /// The positions that a seat may have.
    pub const fn window(&self) -> usize {
        self.places.window * BLOCK_POSITIONS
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
            own.slot.is_some() && end <= self.window() && end <= own.blocks.len() * BLOCK_POSITIONS
        })
    }

    /// A slot that nobody has, or that of the oldest kept state.
    pub fn free(&mut self) -> Result<usize, EngineError> {
        if self.free.is_empty() && !self.kept.is_empty() {
            return Ok(self.kept.remove(0).slot);
        }
        Ok(self.free.pop().ok_or("no slot for a Nano state")?)
    }

    /// A slot for a state that a prompt keeps on its way, where enough are left for `beside` chunks and for the rows that may
    /// be taken back.
    pub fn spare(&mut self, beside: usize) -> Option<usize> {
        let left = self.free.len() + self.kept.len();
        (left > KEPT_ROWS + beside).then(|| self.free().ok())?
    }

    /// Let the seat's next prompt keep the state behind its first `at` positions. Another place than before is another prompt's.
    pub fn keeps_at(&mut self, seat: usize, at: Option<usize>) {
        if let Some(own) = self.seats.get_mut(seat)
            && std::mem::replace(&mut own.asked, at) != at
        {
            self.drop_kept(seat);
        }
    }

    /// The positions of the seat before the state that its prompt keeps.
    pub fn asked(&self, seat: usize) -> Option<usize> {
        self.seats.get(seat).and_then(|seat| seat.asked)
    }

    /// The seat's prompt left the state behind its first `at` positions in `slot`.
    pub fn keeps(&mut self, seat: usize, at: usize, slot: usize) {
        self.drop_kept(seat);
        self.kept.push(Kept { seat, at, slot });
    }

    /// The slot of the state that the seat's prompt kept behind its first `at` positions.
    pub fn kept(&self, seat: usize, at: usize) -> Option<usize> {
        let own = self
            .kept
            .iter()
            .find(|kept| (kept.seat, kept.at) == (seat, at));
        own.map(|kept| kept.slot)
    }

    fn drop_kept(&mut self, seat: usize) {
        let left = self.kept.extract_if(.., |kept| kept.seat == seat);
        self.free.extend(left.map(|kept| kept.slot));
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

    pub fn give(&mut self, slot: usize) {
        debug_assert!(!self.free.contains(&slot));
        self.free.push(slot);
    }

    /// Give the seat a slot for its state.
    pub fn hold(&mut self, seat: usize) -> Result<usize, EngineError> {
        let slot = self.free()?;
        self.seat(seat)?.slot = Some(slot);
        Ok(slot)
    }

    /// The seat stands at `position` with the state of `slot`, and gives the one it had back.
    pub fn stands(&mut self, seat: usize, position: usize, slot: usize) -> Result<(), EngineError> {
        let own = self.seat(seat)?;
        own.position = position;
        own.decoded = false;
        let before = own.slot.replace(slot);
        if let Some(before) = before.filter(|&before| before != slot) {
            self.give(before);
        }
        Ok(())
    }

    /// The seat's next rows may be taken back: the slots behind them.
    pub fn tries(&mut self, seat: usize, slots: Vec<usize>) -> Result<(), EngineError> {
        self.forget(seat)?;
        self.seat(seat)?.tried = slots;
        Ok(())
    }

    /// Nobody asks for the rows of the seat's verify any more.
    pub fn forget(&mut self, seat: usize) -> Result<(), EngineError> {
        let tried = std::mem::take(&mut self.seat(seat)?.tried);
        tried.into_iter().for_each(|slot| self.give(slot));
        Ok(())
    }

    /// The seat keeps the first rows of its verify.
    pub fn keep(&mut self, seat: usize, rows: usize) -> Result<(), EngineError> {
        let own = self.seat(seat)?;
        let position = own.position + rows;
        if rows > own.tried.len() {
            return Err("a Nano seat keeps more rows than it tried".into());
        }
        if rows > 0 {
            let slot = own.tried.remove(rows - 1);
            self.stands(seat, position, slot)?;
        }
        self.forget(seat)
    }

    /// The seat starts again at position zero.
    pub fn begin(&mut self, seat: usize) -> Result<(), EngineError> {
        self.forget(seat)?;
        self.drop_kept(seat);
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
        if let Some(slot) = own.slot.take() {
            self.give(slot);
        }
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

    fn seats() -> Seats {
        let places = NanoSeatPlaces {
            copies: 2,
            ..NanoSeatPlaces::alone(64)
        };
        Seats::new(places, 4)
    }

    /// A seat that keeps some rows of a verify stands on the slot behind the last of them, and every other slot is free again.
    #[test]
    fn a_seat_takes_the_slot_behind_the_rows_it_keeps() {
        let mut seats = seats();
        let slots = seats.free.len();
        seats.hold(0).unwrap();
        seats.place(0, &[3, 1]).unwrap();
        for (kept, position) in [(2, 2), (3, 5), (0, 5), (1, 6)] {
            let tried: Vec<_> = (0..3).map(|_| seats.free().unwrap()).collect();
            seats.tries(0, tried.clone()).unwrap();
            assert_eq!(seats.free.len(), slots - 4);
            let before = seats.slot(0).unwrap();
            seats.keep(0, kept).unwrap();
            let slot = if kept == 0 { before } else { tried[kept - 1] };
            assert_eq!(seats.slot(0).unwrap(), slot);
            assert_eq!(seats.position(0), position);
            assert_eq!(seats.free.len(), slots - 1);
        }
        assert!(seats.takes(0, 26) && !seats.takes(0, 27));
        assert!(seats.keep(0, 1).is_err());
        seats.leave(0).unwrap();
        seats.free.sort_unstable();
        assert_eq!(seats.free, (0..slots).collect::<Vec<_>>());
        assert!(seats.place(0, &[4]).is_err() && seats.slot(0).is_err());
    }

    /// A kept state stands until its seat has another prompt or starts again, or until somebody needs the slot: the oldest goes
    /// first. No state is kept where the rows that may be taken back would lack a slot.
    #[test]
    fn the_oldest_kept_state_gives_its_slot() {
        let places = NanoSeatPlaces {
            seats: 4,
            copies: 3,
            ..NanoSeatPlaces::alone(64)
        };
        let mut seats = Seats::new(places, 16);
        let slots = Seats::slots(&places);
        for seat in 0..4 {
            seats.hold(seat).unwrap();
            seats.keeps_at(seat, Some(32));
        }
        let own: Vec<_> = (0..3)
            .map(|seat| {
                let slot = seats.spare(0).unwrap();
                seats.keeps(seat, 32, slot);
                slot
            })
            .collect();
        assert_eq!([0, 1, 2].map(|seat| seats.kept(seat, 32).unwrap()), *own);
        assert!(seats.kept(0, 64).is_none() && seats.kept(3, 32).is_none());
        assert!(seats.spare(3).is_none());
        // the reserve is left, so the next slots are those of nobody
        let taken: Vec<_> = (0..KEPT_ROWS).map(|_| seats.free().unwrap()).collect();
        assert!(taken.iter().all(|slot| !own.contains(slot)));
        assert_eq!(seats.free().unwrap(), own[0]);
        assert!(seats.kept(0, 32).is_none() && seats.kept(1, 32).is_some());
        // the same place again leaves the state, and another one or a new start ends it
        seats.keeps_at(1, Some(32));
        assert!(seats.kept(1, 32).is_some());
        seats.keeps_at(1, Some(64));
        seats.begin(2).unwrap();
        assert!(seats.kept(1, 32).is_none() && seats.kept(2, 32).is_none());
        assert_eq!(seats.free.len(), 2);
        assert_eq!(slots, 4 + KEPT_ROWS + 3);
    }

    /// A seat whose last row ended a prompt as a decode row has no state of a longer prompt, until it takes another row.
    #[test]
    fn a_decode_row_at_the_end_of_a_prompt_is_no_state_of_a_longer_one() {
        let mut seats = seats();
        let slot = seats.hold(0).unwrap();
        seats.stands(0, 32, slot).unwrap();
        assert!(seats.stands_in_a_prompt(0));
        seats.ends_decoded(0).unwrap();
        assert!(!seats.stands_in_a_prompt(0));
        seats.stands(0, 33, slot).unwrap();
        assert!(seats.stands_in_a_prompt(0));
        assert!(seats.starts_at(0, 65).is_err() && seats.position(0) == 33);
    }
}
