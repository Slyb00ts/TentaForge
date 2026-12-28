// =============================================================================
// File: nano/parked.rs
// Description: The seats of a Nano pair that wait in host memory while others need their blocks: a page a card with the seat's record and its blocks.
// Example: park_across(&mut [&mut pair as &mut dyn SeatCard], seat, positions, handle)
// =============================================================================

//! The pair is one [`SeatCard`]. A seat leaves from the position it stands at, wherever that is, and comes back to an empty
//! seat, in other blocks and under another number maybe, with the bits it had. The prediction head's rows of it lie in its
//! blocks and go with them, once the head has read all it owes of the seat.
//!
//! The pages of a seat that came back serve the next one that leaves, as far as they are long enough: the driver takes
//! longer to give and to map a page than the card takes to fill it.

use super::super::seat_cards::SeatCard;
use super::NanoResidentPair;
use crate::kernels::chunk::Seat;
use crate::kernels::nemochonk::Readout;
use crate::kernels::schedule::PoolRoomShort;
use crate::memory::{MemoryBuffer, MemoryKind};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::io;

/// A piece of host memory that a card reads and writes.
pub(super) trait Page {
    fn bytes(&self) -> usize;
}

impl Page for MemoryBuffer {
    fn bytes(&self) -> usize {
        self.size()
    }
}

/// A page a card, and where the seat in them stands.
struct ParkedSeat<P> {
    pages: Vec<P>,
    positions: usize,
    pictured: bool,
    /// The target's hidden row of its last position, which the prediction head reads beside the next one.
    readout: Option<Readout>,
}

/// The seats in host memory, and the bytes they may take.
pub(super) struct ParkedSeats<P = MemoryBuffer> {
    held: BTreeMap<u64, ParkedSeat<P>>,
    /// For the seat that leaves next.
    staged: Vec<P>,
    /// Of the seat that came back last.
    spare: Vec<P>,
    limit: u64,
    /// The log has the last refusal for want of room, and no seat has left since.
    told: Cell<bool>,
}

impl<P> Default for ParkedSeats<P> {
    fn default() -> Self {
        Self {
            held: BTreeMap::new(),
            staged: Vec::new(),
            spare: Vec::new(),
            limit: 0,
            told: Cell::new(false),
        }
    }
}

fn bytes<P: Page>(pages: &[P]) -> u64 {
    pages.iter().map(|page| page.bytes() as u64).sum()
}

impl<P: Page> ParkedSeats<P> {
    fn used(&self) -> u64 {
        self.held.values().map(|seat| bytes(&seat.pages)).sum()
    }

    /// Whether `wanted` more bytes are within the limit. The log names the store once for every time it runs full.
    fn has_room(&self, wanted: u64) -> bool {
        let used = self.used();
        let room = used + wanted <= self.limit;
        if !room && !self.told.replace(true) {
            eprintln!(
                "tenta-backend-amd NemoChonk Nano: a seat of {wanted} bytes stays on the cards: the {} seats that wait in host \
                 memory hold {used} of the {} bytes of the swap store (--swap-ram)",
                self.held.len(),
                self.limit
            );
        }
        room
    }

    /// The pages of the seat that came back last, if they are long enough for the next one. They go otherwise.
    fn take_spare(&mut self, wanted: &[usize]) -> Option<Vec<P>> {
        Some(std::mem::take(&mut self.spare)).filter(|spare| hold(spare, wanted))
    }

    fn keep(&mut self, handle: u64, seat: ParkedSeat<P>) {
        self.held.insert(handle, seat);
        self.told.set(false);
    }

    /// Forgets a seat. Its pages go back to the system, unless they are the longest there are to spare and have room under
    /// the limit.
    fn forget(&mut self, handle: u64) -> bool {
        let Some(seat) = self.held.remove(&handle) else {
            return false;
        };
        let own = bytes(&seat.pages);
        if own > bytes(&self.spare) && self.used() + own <= self.limit {
            self.spare = seat.pages;
        }
        true
    }
}

/// Whether each page has room for the seat's part of its card.
fn hold<P: Page>(pages: &[P], wanted: &[usize]) -> bool {
    let mut pages = pages.iter().zip(wanted);
    pages.len() == wanted.len() && pages.all(|(page, &wanted)| page.bytes() >= wanted)
}

/// A return the pool has no blocks or no record for now is the ordinary shortage, never a lost card. Nothing was copied and no
/// block taken. A record the seat has stays with it: the next try finds it, and `retire_seat` gives it back.
fn short_of_room(error: io::Error) -> io::Error {
    if error.kind() != io::ErrorKind::OutOfMemory || error.raw_os_error().is_some() {
        return error;
    }
    let detail = error.to_string();
    io::Error::new(io::ErrorKind::OutOfMemory, PoolRoomShort { detail })
}

fn places(pages: &[MemoryBuffer]) -> Vec<u64> {
    pages.iter().map(MemoryBuffer::va).collect()
}

impl NanoResidentPair {
    /// How many seats wait in host memory, and the bytes they take.
    pub(crate) fn parked_seats(&self) -> (usize, u64) {
        (self.parked.held.len(), self.parked.used())
    }

    /// Sets the bytes that waiting seats may take over both cards. None waits.
    pub(crate) fn set_parked_seat_budget(&mut self, bytes: u64) {
        self.parked.limit = bytes;
        self.parked.spare.clear();
    }
}

impl SeatCard for NanoResidentPair {
    fn admit_parked_seat(&self, seat: Seat, positions: usize, handle: u64) -> io::Result<bool> {
        let wanted = self.target.seat_bytes(positions);
        let wanted = wanted.into_iter().map(|bytes| bytes as u64).sum::<u64>();
        Ok(self.target.may_leave(seat.index(), positions)
            && !self.parked.held.contains_key(&handle)
            && self.parked.has_room(wanted))
    }

    fn stage_parked_seat(&mut self, positions: usize) -> io::Result<()> {
        let wanted = self.target.seat_bytes(positions);
        self.parked.staged = if let Some(spare) = self.parked.take_spare(&wanted) {
            spare
        } else {
            let pages = self.held.cards.iter().zip(wanted);
            let pages = pages.map(|(card, bytes)| {
                MemoryBuffer::allocate(card, bytes as u64, MemoryKind::HostData)
            });
            pages.collect::<io::Result<_>>()?
        };
        Ok(())
    }

    fn unstage_parked_seat(&mut self) {
        self.parked.staged.clear();
    }

    fn capture_seat(&mut self, seat: Seat, positions: usize, handle: u64) -> io::Result<()> {
        let pages = std::mem::take(&mut self.parked.staged);
        if !hold(&pages, &self.target.seat_bytes(positions)) {
            return Err(io::Error::other("a seat that leaves with no page staged"));
        }
        let readout = self.leaves(seat.index(), positions)?;
        let pictured = self.target.pictured(seat.index());
        self.target
            .save_seat(seat.index(), positions, &places(&pages))?;
        let parked = ParkedSeat {
            pages,
            positions,
            pictured,
            readout,
        };
        self.parked.keep(handle, parked);
        Ok(())
    }

    fn admit_restore_seat(&self, seat: Seat, handle: u64) -> io::Result<Option<usize>> {
        let Some(parked) = self.parked.held.get(&handle) else {
            return Ok(None);
        };
        if self.target.position(seat.index()) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a waiting seat for one that holds positions",
            ));
        }
        Ok(Some(parked.positions))
    }

    fn restore_seat(&mut self, seat: Seat, handle: u64) -> io::Result<(usize, Vec<u32>)> {
        let parked = self.parked.held.get(&handle);
        let parked = parked.ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "a waiting seat nobody holds")
        })?;
        let stood = (parked.positions, parked.pictured);
        let readout = parked.readout.clone();
        let blocks = self
            .target
            .load_seat(seat.index(), stood, &places(&parked.pages))
            .map_err(short_of_room)?;
        self.comes_back(seat.index(), stood.0, readout);
        Ok((stood.0, blocks))
    }

    /// Only a seat that a failed return left half begun is cut, and always whole.
    fn truncate_sequence(&mut self, seat: Seat, _: usize) -> io::Result<usize> {
        self.target.reset(seat.index())
    }

    fn drop_parked_seat(&mut self, handle: u64) -> bool {
        self.parked.forget(handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    /// **A pool without room for a seat that comes back answers the ordinary `BUSY`**, the engine's sentence kept; what the
    /// driver answers for want of memory, and every other refusal, is not one.
    #[test]
    fn a_return_without_room_is_no_lost_card() {
        use crate::plugin::error::{AmdPluginRefusal, prefix_bytes_refusal};
        let text = "NemoChonk: no room for 3 blocks of a seat, 1 are free";
        let short = io::Error::new(io::ErrorKind::OutOfMemory, text);
        let AmdPluginRefusal::PoolRoomShort(detail) = prefix_bytes_refusal(&short_of_room(short))
        else {
            panic!("a shortage");
        };
        assert_eq!(detail, text);
        let driver = short_of_room(io::Error::from_raw_os_error(12));
        assert!(matches!(
            prefix_bytes_refusal(&driver),
            AmdPluginRefusal::Device(_)
        ));
        let other = short_of_room(io::Error::other("a copy broke off"));
        assert!(matches!(
            prefix_bytes_refusal(&other),
            AmdPluginRefusal::Device(_)
        ));
    }

    /// A page that says when it is gone.
    struct Counted(usize, Rc<Cell<usize>>);

    impl Counted {
        fn pair(sizes: [usize; 2], live: &Rc<Cell<usize>>) -> Vec<Self> {
            live.set(live.get() + 2);
            sizes.map(|bytes| Self(bytes, Rc::clone(live))).into()
        }
    }

    impl Page for Counted {
        fn bytes(&self) -> usize {
            self.0
        }
    }

    impl Drop for Counted {
        fn drop(&mut self) {
            self.1.set(self.1.get() - 1);
        }
    }

    fn away(sizes: [usize; 2], live: &Rc<Cell<usize>>) -> ParkedSeat<Counted> {
        ParkedSeat {
            pages: Counted::pair(sizes, live),
            positions: 33,
            pictured: false,
            readout: None,
        }
    }

    #[test]
    fn a_seat_nobody_waits_for_gives_its_pages_back() {
        let live = Rc::new(Cell::new(0));
        let mut seats = ParkedSeats {
            limit: 100,
            ..ParkedSeats::default()
        };
        for (handle, sizes) in [(1, [20, 20]), (2, [10, 10]), (3, [15, 15])] {
            assert!(seats.has_room(sizes.iter().sum::<usize>() as u64));
            seats.keep(handle, away(sizes, &live));
        }
        assert_eq!((seats.used(), live.get()), (90, 6));
        // Full: the next seat stays on the cards, and has room once a client has gone.
        assert!(!seats.has_room(11));
        assert!(seats.forget(1) && !seats.forget(1));
        assert!(seats.has_room(11));
        // The longest pages wait for the next seat, the others are gone.
        assert_eq!((seats.used(), live.get()), (50, 6));
        assert!(seats.forget(2) && seats.forget(3));
        assert_eq!((seats.used(), live.get()), (0, 2));
        // Pages that are too short for a seat go before it takes its own.
        assert!(seats.take_spare(&[21, 1]).is_none());
        assert_eq!(live.get(), 0);
    }

    #[test]
    fn an_engine_that_ends_with_seats_away_leaves_no_page() {
        let live = Rc::new(Cell::new(0));
        let mut seats = ParkedSeats {
            limit: 100,
            ..ParkedSeats::default()
        };
        seats.keep(1, away([20, 20], &live));
        seats.keep(2, away([10, 10], &live));
        seats.staged = Counted::pair([5, 5], &live);
        assert!(seats.forget(2));
        assert_eq!(live.get(), 6);
        drop(seats);
        assert_eq!(live.get(), 0);
    }
}
