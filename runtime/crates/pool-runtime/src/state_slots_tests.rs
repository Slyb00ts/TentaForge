// =============================================================================
// File: state_slots_tests.rs
// Description: Host tests of the slots of recurrent states over a scripted memory: what a seat is promised, a take that finds no room, what is lent and comes back, and a long run of both together.
// Example: cargo test -p tenta-pool-runtime state_slots
// =============================================================================

use super::*;
use std::collections::BTreeSet;

/// A memory of so many slots.
struct Scripted {
    most: usize,
    fail_at: Option<usize>,
    mapped: BTreeSet<usize>,
}

impl Scripted {
    fn of(most: usize) -> Self {
        Self {
            most,
            fail_at: None,
            mapped: BTreeSet::new(),
        }
    }
}

impl SlotMemory for Scripted {
    type Error = String;

    fn map_slot(&mut self, slot: usize) -> Result<bool, String> {
        if Some(slot) == self.fail_at {
            return Err("failed to map a state slot".into());
        }
        if self.mapped.len() == self.most {
            return Ok(false);
        }
        assert!(self.mapped.insert(slot), "slot {slot} is mapped twice");
        Ok(true)
    }

    fn unmap_slot(&mut self, slot: usize) -> Result<(), String> {
        assert!(self.mapped.remove(&slot), "slot {slot} has no memory");
        Ok(())
    }
}

/// A seat brings its own slot and the two that its work needs, for as many seats as work at once.
#[test]
fn a_seat_brings_what_its_work_needs() {
    let mut memory = Scripted::of(usize::MAX);
    let mut slots = StateSlots::new(128, 128);
    for (seats, mapped) in [(1, 3), (2, 6), (16, 48), (17, 49), (128, 160)] {
        let more = seats - slots.seats();
        assert_eq!(slots.missing(more), mapped - memory.mapped.len());
        while slots.seats() < seats {
            slots.take_own(&mut memory, false).unwrap().unwrap();
        }
        assert_eq!([memory.mapped.len(), slots.mapped()], [mapped; 2]);
        assert_eq!(slots.of_one_seat(), if seats > 16 { 1 } else { 3 });
        let beside: Vec<_> = std::iter::from_fn(|| slots.take_beside()).collect();
        assert_eq!(beside.len(), 2 * seats.min(16));
        beside.into_iter().for_each(|slot| slots.give(slot));
    }
    assert!(!slots.trims());
}

/// A seat that lacks the room of one slot takes none, and nothing of it stays mapped. What was lent does not count as room.
#[test]
fn a_seat_without_room_takes_nothing() {
    let mut memory = Scripted::of(5);
    let mut slots = StateSlots::new(4, 4);
    let own = slots.take_own(&mut memory, false).unwrap().unwrap();
    let before = memory.mapped.clone();
    assert_eq!(slots.take_own(&mut memory, false).unwrap(), None);
    assert_eq!((slots.seats(), &memory.mapped), (1, &before));
    let lent = slots.lend(2, &mut memory, &mut 2).unwrap().unwrap();
    assert_eq!(memory.mapped.len(), 5);
    memory.most = 6;
    assert_eq!(slots.take_own(&mut memory, false).unwrap(), None);
    // the slots that come back are the next seat's, whose room is then one more
    lent.into_iter().for_each(|slot| slots.give(slot));
    assert_eq!(slots.missing(1), 1);
    assert!(slots.take_own(&mut memory, false).unwrap().is_some());
    slots.give(own);
    assert_eq!((slots.seats(), slots.of_one_seat()), (1, 3));
    assert_eq!(slots.trim(&mut memory).unwrap(), 3);
    assert_eq!(memory.mapped.len(), 3);
}

/// Slots are lent from the room that is named, all of them or none, and the work that seats were promised always finds its own.
#[test]
fn what_is_lent_leaves_every_promise() {
    let mut memory = Scripted::of(usize::MAX);
    let mut slots = StateSlots::new(3, 8);
    for _ in 0..3 {
        slots.take_own(&mut memory, false).unwrap().unwrap();
    }
    let mut room = 5;
    assert_eq!(slots.lend(6, &mut memory, &mut room).unwrap(), None);
    assert_eq!((room, memory.mapped.len()), (5, 9));
    let lent = slots.lend(4, &mut memory, &mut room).unwrap().unwrap();
    assert_eq!((room, memory.mapped.len(), slots.trims()), (1, 13, false));
    assert_eq!(slots.left_beside(), 6);
    let beside: Vec<_> = std::iter::from_fn(|| slots.take_beside()).collect();
    assert_eq!((beside.len(), slots.left_beside()), (6, 0));
    let all: BTreeSet<_> = beside.iter().chain(&lent).collect();
    assert_eq!(all.len(), 10);
    // spare slots need no room, and go back only while nobody has them
    slots.give(lent[0]);
    slots.give(lent[1]);
    let again = slots.lend(2, &mut memory, &mut 0).unwrap().unwrap();
    assert_eq!(slots.trim(&mut memory).unwrap(), 0);
    again.into_iter().for_each(|slot| slots.give(slot));
    assert_eq!(slots.trim(&mut memory).unwrap(), 2);
    assert_eq!(memory.mapped.len(), 11);
}

/// An idle slot credited against an implicit reservation is unavailable to both verify and trim.
#[test]
fn an_unstarted_seat_keeps_its_idle_slots() {
    for active in [1, 15, 16, 17] {
        let mut memory = Scripted::of(promised(active + 1));
        let mut slots = StateSlots::new(active + 1, 4);
        for _ in 0..active {
            slots.take_own(&mut memory, false).unwrap().unwrap();
        }
        let next = slots.take_own(&mut memory, false).unwrap().unwrap();
        slots.give(next);
        slots.protect(1);
        assert_eq!(slots.missing(1), 0);
        assert_eq!(slots.lend(1, &mut memory, &mut 0).unwrap(), None);
        assert_eq!(slots.trim(&mut memory).unwrap(), 0);
        assert_eq!(
            slots.missing_for_acquire(),
            promised(active + 2) - promised(active + 1)
        );
        assert_eq!(slots.take_own(&mut memory, false).unwrap(), None);
        assert!(slots.take_own(&mut memory, true).unwrap().is_some());
        slots.protect(0);
        assert!(!slots.trims());
    }
}

/// A hard error after the first slot rolls back the partial take or loan, leaving live slots alone.
#[test]
fn a_failed_batch_releases_only_its_new_slots() {
    let mut memory = Scripted::of(9);
    let mut slots = StateSlots::new(2, 3);
    slots.take_own(&mut memory, false).unwrap().unwrap();
    let before = memory.mapped.clone();
    memory.fail_at = Some(5);
    assert!(slots.take_own(&mut memory, false).is_err());
    assert_eq!(memory.mapped, before);
    assert!(slots.lend(3, &mut memory, &mut 3).is_err());
    assert_eq!(memory.mapped, before);
    assert_eq!(slots.mapped(), before.len());
    memory.fail_at = None;
    assert!(slots.take_own(&mut memory, false).unwrap().is_some());
}

/// A shortage in the middle of a loan gives every new slot back and ends the room.
#[test]
fn a_loan_that_a_card_refuses_is_none() {
    let mut memory = Scripted::of(4);
    let mut slots = StateSlots::new(1, 8);
    slots.take_own(&mut memory, false).unwrap().unwrap();
    let mut room = 8;
    assert_eq!(slots.lend(3, &mut memory, &mut room).unwrap(), None);
    assert_eq!((room, memory.mapped.len(), slots.trims()), (0, 3, false));
    assert!(slots.lend(1, &mut memory, &mut room).unwrap().is_none());
    assert!(slots.lend(1, &mut memory, &mut 1).unwrap().is_some());
}

/// Whatever seats, prompts, checks and wants of room do one after another, the memory is that of the slots, a seat that has a
/// state finds what it was promised, and in the end everything goes back.
#[test]
fn a_long_run_keeps_every_promise() {
    let mut memory = Scripted::of(24);
    let mut slots = StateSlots::new(40, 60);
    let (mut own, mut beside, mut lent) = (Vec::new(), Vec::new(), Vec::new());
    let mut word = 7_u64;
    let mut refused = 0;
    for turn in 0..20_000 {
        word = word.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let draw = (word >> 33) as usize;
        match draw % 7 {
            0 if own.len() < 40 => match slots.take_own(&mut memory, false).unwrap() {
                Some(slot) => own.push(slot),
                None => refused += 1,
            },
            1 if own.len() > beside.len() => {
                slots.give(own.swap_remove(draw / 7 % own.len()));
            }
            2 => {
                let most = 2 * own.len().min(SEATS_AT_ONCE);
                let slot = slots.take_beside();
                assert_eq!(slot.is_some(), beside.len() < most, "turn {turn}");
                beside.extend(slot);
            }
            3 if !beside.is_empty() && !own.is_empty() => {
                // a prompt ends: its seat has the slot that it walked
                let slot = beside.swap_remove(draw / 7 % beside.len());
                let seat = draw / 7 % own.len();
                slots.adopt(std::mem::replace(&mut own[seat], slot), slot);
            }
            4 => {
                let mut room = draw / 7 % 9;
                let took = slots.lend(draw / 63 % 6, &mut memory, &mut room);
                lent.extend(took.unwrap().unwrap_or_default());
            }
            5 => lent.drain(..).for_each(|slot| slots.give(slot)),
            6 => {
                slots.trim(&mut memory).unwrap();
            }
            _ => {}
        }
        let held = own.len() + beside.len() + lent.len();
        assert_eq!(slots.mapped(), memory.mapped.len(), "turn {turn}");
        assert!(held <= slots.mapped() && slots.seats() == own.len());
        let named: BTreeSet<_> = own.iter().chain(&beside).chain(&lent).collect();
        assert_eq!(named.len(), held, "a slot has two owners at turn {turn}");
    }
    assert!(refused > 100, "the memory never ran short");
    let all = own.into_iter().chain(beside).chain(lent);
    all.for_each(|slot| slots.give(slot));
    slots.trim(&mut memory).unwrap();
    assert!(memory.mapped.is_empty());
}
