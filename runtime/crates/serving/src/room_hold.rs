//! **Drafts give way to a waiting request** (ADR-0013 amendment of 2026-12-26, ABI 92): the verify records of seats that
//! draft are room a request waits for. Eight drafting clients of Qwen4-35B-A3B on one RTX 3090 do not fit the pool their
//! records share with the blocks, eight that step plain do, and two of eight waited 2.2 and 4.4 s.
//!
//! **Held:** at a round boundary with nothing in flight, where a request of the model was refused for room that neither the
//! cache nor the idle seats close, the live seats whose drafts gain least give their records, only as many as it lacks;
//! none where all of them together would not close its gap. A held seat steps plain on the chain and copies its own text where
//! room is free; its drafter's context stays fed.
//!
//! **Released:** once nobody has asked for room for [`WAITS_FOR`], one seat a boundary, the one that gains most first, after
//! [`LEAST_ROUNDS`] held rounds, so no seat is held, released and held in rounds behind each other. The device answers whether
//! its budget holds the records again. A seat held for [`MOST_ROUNDS`] is let go for good: its fed context costs every step.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use tenta_executor::slot::RequestSlotId;

/// **How long a refused request counts as waiting**: a queue's head asks again at least once a second.
pub(crate) const WAITS_FOR: Duration = Duration::from_millis(2_500);

/// The rounds a seat is held at least.
pub(crate) const LEAST_ROUNDS: u32 = 32;

/// The rounds after which a held seat is let go for good.
pub(crate) const MOST_ROUNDS: u32 = 256;

/// The boundaries that pass before a held seat whose records found no room is asked for again.
pub(crate) const ASKED_AGAIN_AFTER: u32 = 8;

/// The seats held for a waiting request, and what is known of it.
#[derive(Debug, Default)]
pub(crate) struct RoomHold {
    /// The bytes the request last refused lacks, until a round answers it, and when it asked.
    short: Cell<Option<u64>>,
    asked: Cell<Option<Instant>>,
    /// What one seat's records gave, once a seat gave some.
    record_bytes: Cell<u64>,
    /// The held seats and the rounds each has been held.
    held: RefCell<BTreeMap<RequestSlotId, u32>>,
    /// The boundaries left before a release is asked again ([`ASKED_AGAIN_AFTER`]).
    pause: Cell<u32>,
    /// The holds so far: room came back that no request's end tells of.
    pub(crate) gives: Cell<u64>,
}

impl RoomHold {
    /// **A request was refused for `bytes` nobody could give.**
    pub(crate) fn note_short(&self, bytes: u64, now: Instant) {
        self.short.set(Some(bytes));
        self.asked.set(Some(now));
    }

    /// Nobody waits any more (a request found its room).
    pub(crate) fn note_seated(&self) {
        self.short.set(None);
        self.asked.set(None);
    }

    /// Whether a request waited for room within [`WAITS_FOR`].
    pub(crate) fn waits(&self, now: Instant) -> bool {
        self.asked
            .get()
            .is_some_and(|asked| now.saturating_duration_since(asked) < WAITS_FOR)
    }

    /// Whether `slot` is held.
    pub(crate) fn holds(&self, slot: RequestSlotId) -> bool {
        self.held
            .try_borrow()
            .is_ok_and(|held| held.contains_key(&slot))
    }

    /// `slot`'s request ended, was let go or came back from a swap. Answers whether it was held.
    pub(crate) fn forget(&self, slot: RequestSlotId) -> bool {
        self.held
            .try_borrow_mut()
            .is_ok_and(|mut held| held.remove(&slot).is_some())
    }

    /// **Holds the seats of `drafting` (each with what its drafts gain) whose records close the waiting request's gap**, `ask`
    /// the device's word (the seat, whether it is held; the bytes moved). Answers the seats held: none where all their records
    /// together do not close it, what was given meanwhile promised again.
    pub(crate) fn hold(
        &self,
        drafting: &[(RequestSlotId, f64)],
        mut ask: impl FnMut(RequestSlotId, bool) -> u64,
    ) -> Vec<RequestSlotId> {
        let Some(gap) = self.short.take().filter(|gap| *gap > 0) else {
            return Vec::new();
        };
        let mut seats = drafting.to_vec();
        seats.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (mut given, mut held) = (0_u64, Vec::new());
        for (at, (slot, _)) in seats.iter().enumerate() {
            // (what one seat gave says at once whether those left can close the gap)
            let most = self
                .record_bytes
                .get()
                .saturating_mul((seats.len() - at) as u64);
            if given >= gap || self.record_bytes.get() > 0 && given.saturating_add(most) < gap {
                break;
            }
            let bytes = ask(*slot, true);
            if bytes > 0 {
                self.record_bytes.set(bytes);
                given = given.saturating_add(bytes);
                held.push(*slot);
            }
        }
        if given < gap {
            for slot in held.drain(..) {
                let _ = ask(slot, false);
            }
        }
        if let Ok(mut seats) = self.held.try_borrow_mut() {
            seats.extend(held.iter().map(|slot| (*slot, 0)));
        }
        self.gives.set(self.gives.get() + held.len() as u64);
        held
    }

    /// **One round over `seats` passes**: the seats held for [`MOST_ROUNDS`], which are held no longer and let go for good.
    pub(crate) fn pass(&self, seats: &[RequestSlotId]) -> Vec<RequestSlotId> {
        let Ok(mut held) = self.held.try_borrow_mut() else {
            return Vec::new();
        };
        let mut over = Vec::new();
        for slot in seats {
            if let Some(rounds) = held.get_mut(slot) {
                *rounds += 1;
                if *rounds >= MOST_ROUNDS {
                    over.push(*slot);
                }
            }
        }
        for slot in &over {
            held.remove(slot);
        }
        over
    }

    /// **The seat that drafts again at this boundary**: the one held long enough that gains most, `gain` what a seat's drafts
    /// gain, where nobody waits and the device's word finds its records room.
    pub(crate) fn release(
        &self,
        seats: &[RequestSlotId],
        now: Instant,
        gain: impl Fn(RequestSlotId) -> f64,
        ask: impl FnOnce(RequestSlotId, bool) -> u64,
    ) -> Option<RequestSlotId> {
        if self.waits(now) {
            return None;
        }
        if self.pause.get() > 0 {
            self.pause.set(self.pause.get() - 1);
            return None;
        }
        let mut held = self.held.try_borrow_mut().ok()?;
        let slot = held
            .iter()
            .filter(|(slot, rounds)| **rounds >= LEAST_ROUNDS && seats.contains(slot))
            .map(|(slot, _)| *slot)
            .max_by(|a, b| gain(*a).total_cmp(&gain(*b)))?;
        if ask(slot, false) == 0 {
            self.pause.set(ASKED_AGAIN_AFTER);
            return None;
        }
        held.remove(&slot);
        Some(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seats(gains: &[f64]) -> Vec<(RequestSlotId, f64)> {
        (0..)
            .map(RequestSlotId::new)
            .zip(gains.iter().copied())
            .collect()
    }

    /// **Only as many seats give way as the waiting request lacks, those whose drafts gain least**, and none where all of them
    /// together do not close its gap; what one seat gave is remembered, so a gap past them all asks no device again.
    ///
    /// **Mutations caught:** every seat held; the best seat first; a hold that closes nothing kept; the gap answered twice.
    #[test]
    fn only_the_seats_whose_records_close_the_gap_give_way() {
        let drafting = seats(&[3.0, 1.0, 2.0, 4.0]);
        let hold = RoomHold::default();
        let asked = RefCell::new(Vec::new());
        let ask = |slot: RequestSlotId, held: bool| {
            asked.borrow_mut().push((slot.get(), held));
            100
        };
        let now = Instant::now();
        assert!(hold.hold(&drafting, ask).is_empty(), "nobody waits");
        hold.note_short(150, now);
        let slots =
            |held: Vec<RequestSlotId>| held.iter().map(|slot| slot.get()).collect::<Vec<_>>();
        assert_eq!(slots(hold.hold(&drafting, ask)), [1, 2]);
        assert!(hold.hold(&drafting, ask).is_empty(), "answered");
        assert_eq!(hold.gives.get(), 2);

        // more than all of them hold: the first refusal costs no word, one of an unknown device two for the seat it asked
        asked.borrow_mut().clear();
        hold.note_short(500, now);
        assert!(hold.hold(&drafting, ask).is_empty());
        assert!(asked.borrow().is_empty());
        let fresh = RoomHold::default();
        fresh.note_short(500, now);
        assert!(fresh.hold(&drafting, ask).is_empty());
        assert_eq!(*asked.borrow(), [(1, true), (1, false)]);
        assert!(!fresh.holds(RequestSlotId::new(1)));

        // a device that gives nothing is asked and nobody is held
        fresh.note_short(100, now);
        assert!(RoomHold::default().hold(&drafting, |_, _| 0).is_empty());
    }

    /// **A held seat drafts again only once nobody waits, it was held for a while and the device has the room**, the best one
    /// first and one a boundary; one held for too long is let go.
    ///
    /// **Mutations caught:** a release beside a waiting request, in the round behind the hold, or without room; two at once; a
    /// hold without an end; the device asked at every boundary while it has no room.
    #[test]
    fn a_held_seat_comes_back_when_nobody_waits() {
        let drafting = seats(&[1.0, 2.0, 3.0]);
        let live: Vec<_> = drafting.iter().map(|(slot, _)| *slot).collect();
        let gain = |slot: RequestSlotId| f64::from(slot.get());
        let hold = RoomHold::default();
        let start = Instant::now();
        hold.note_short(200, start);
        assert_eq!(hold.hold(&drafting, |_, _| 100).len(), 2);
        let late = start + WAITS_FOR;
        for _ in 1..LEAST_ROUNDS {
            assert!(hold.pass(&live).is_empty());
        }
        assert_eq!(
            hold.release(&live, late, gain, |_, _| 100),
            None,
            "too soon"
        );
        hold.pass(&live);
        assert_eq!(
            hold.release(&live, start, gain, |_, _| 100),
            None,
            "it waits"
        );
        assert_eq!(hold.release(&live, late, gain, |_, _| 0), None, "no room");
        for _ in 0..ASKED_AGAIN_AFTER {
            let asked = |_, _| panic!("asked again at once");
            assert_eq!(hold.release(&live, late, gain, asked), None);
        }
        assert_eq!(hold.release(&live, late, gain, |_, _| 100), Some(live[1]));
        assert!(hold.holds(live[0]) && !hold.holds(live[1]));
        // seated: nobody waits from then on
        hold.note_short(200, late);
        hold.note_seated();
        assert_eq!(hold.release(&live, late, gain, |_, _| 100), Some(live[0]));

        hold.note_short(100, late);
        assert_eq!(hold.hold(&drafting, |_, _| 100), [live[0]]);
        for _ in 1..MOST_ROUNDS {
            assert!(hold.pass(&live).is_empty());
        }
        assert_eq!(hold.pass(&live), [live[0]]);
        assert!(!hold.holds(live[0]));
    }
}
