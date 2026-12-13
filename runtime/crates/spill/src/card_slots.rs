// =============================================================================
// File: card_slots.rs
// Description: The order of a pass's weights copied from host memory into two card slots while the
//              device computes (the double buffer of a layer kept past the card): which slot a staged
//              unit is read from, whether it is copied, and whose last reader its copy waits for.
//              Backend-neutral; a backend places the slots, runs the copies on a queue of its own and
//              orders the two queues by the turns this rule answers.
// Example: let turn = slots.take(span); if turn.copies { /* copy behind turn.behind's readers */ }
// =============================================================================

//! **Two slots, alternating, each copy behind the readers of the unit before it in its slot.** A
//! pass names its staged units in the order its readers run them (a layer's planes, read by that
//! layer's products). Unit `u` is read from slot `u % CARD_SLOTS`; its copy may start once the last
//! reader of unit `u - CARD_SLOTS` (the slot's unit before it in the pass) has retired, and its first
//! reader starts once the copy has landed. So unit `u + 1`'s copy runs while unit `u` is read, which
//! is the whole point: the bus and the compute units work at once.
//!
//! A backend keeps two signals a unit: **ready**, lowered by its copy queue after the unit's copy and
//! waited by the unit's first reader; **consumed**, lowered by its compute queue after the unit's last
//! reader and waited by the copy of `u + CARD_SLOTS` ([`SlotTurn::behind`]). Nothing waits on the host
//! in between. A slot that still holds a unit's bytes from an earlier copy nothing has overwritten
//! is read again without a copy ([`SlotTurn::copies`] false), so a model with one or two staged units
//! copies them once.
//!
//! **A pass that fails** answers by what its compute queue is known to have done ([`CardSlots::fail`]):
//! - where every reader it handed the compute queue is known retired (none was handed, or each
//!   submission's completion was confirmed), no slot is known to hold anything and the backend opens
//!   every gate it armed, so its copy queue drains ([`PassFailure::OpenGates`]);
//! - where a submission's completion is uncertain (a wait that timed out, a fault), a reader may still
//!   be reading a slot, and opening its consumed gate would let the next copy overwrite it under that
//!   reader: nothing is opened, the slots are quarantined for good, and the backend keeps both queues'
//!   resources as its retention owner keeps a queue it cannot prove quiescent
//!   ([`PassFailure::KeepClosed`]). A copy queue whose own drain is uncertain is quarantined the same way
//!   ([`CardSlots::quarantine`]).

/// The card slots a pass's staged units alternate through.
pub const CARD_SLOTS: usize = 2;

/// **One staged unit's turn in its pass.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotTurn {
    /// The unit's place in the pass: the order its readers run in.
    pub unit: usize,
    /// The slot it is read from, `unit % CARD_SLOTS`.
    pub slot: usize,
    /// Whether its bytes are copied in this pass; `false` where the slot already holds them.
    pub copies: bool,
    /// The unit whose last reader the copy waits for (the slot's unit before it in the pass); none
    /// for a unit that is not copied or whose slot nothing of the pass read before it.
    pub behind: Option<usize>,
}

/// **What a failed pass may do with the gates it armed** ([`CardSlots::fail`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassFailure {
    /// Every reader is known retired: open every gate the pass armed and drain the copy queue.
    OpenGates,
    /// A reader may still run: open nothing, keep both queues' resources, stage nothing again.
    KeepClosed,
}

/// **What each slot holds and how far the pass has gone**, with no device in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardSlots<S> {
    held: [Option<S>; CARD_SLOTS],
    units: usize,
    quarantined: bool,
}

impl<S> Default for CardSlots<S> {
    fn default() -> Self {
        Self {
            held: [None, None],
            units: 0,
            quarantined: false,
        }
    }
}

impl<S: Copy + Eq> CardSlots<S> {
    /// Two empty slots, no pass begun.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// **The next unit of the pass, `span`'s turn**: its slot, whether it is copied and whose readers
    /// its copy waits for. The slot holds `span` from here on.
    pub fn take(&mut self, span: S) -> SlotTurn {
        let unit = self.units;
        let slot = unit % CARD_SLOTS;
        let held = self.held.get_mut(slot);
        let copies = held.as_ref().is_none_or(|held| **held != Some(span));
        if let Some(held) = held {
            *held = Some(span);
        }
        self.units += 1;
        SlotTurn {
            unit,
            slot,
            copies,
            behind: if copies {
                unit.checked_sub(CARD_SLOTS)
            } else {
                None
            },
        }
    }

    /// The units the pass has taken so far.
    #[must_use]
    pub const fn units(&self) -> usize {
        self.units
    }

    /// **The pass ended with every copy and reader retired**: the next pass numbers its units from
    /// zero, and each slot keeps what it holds.
    pub fn end_pass(&mut self) {
        self.units = 0;
    }

    /// **The pass failed** with its readers `readers_retired` (no reader handed to the compute queue,
    /// or every one confirmed complete) or not: where they are, no slot is known to hold anything and
    /// the backend opens the pass's gates; where they are not, the slots are quarantined
    /// ([`Self::quarantine`]).
    pub fn fail(&mut self, readers_retired: bool) -> PassFailure {
        if readers_retired && !self.quarantined {
            *self = Self::default();
            PassFailure::OpenGates
        } else {
            self.quarantine();
            PassFailure::KeepClosed
        }
    }

    /// **No slot may be copied into or read again**: a reader or a copy may still be running on it.
    pub fn quarantine(&mut self) {
        self.held = [None, None];
        self.units = 0;
        self.quarantined = true;
    }

    /// Whether the slots are quarantined: the backend stages nothing more.
    #[must_use]
    pub const fn quarantined(&self) -> bool {
        self.quarantined
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_alternate_and_each_copy_waits_for_its_slots_unit_before() {
        let mut slots = CardSlots::new();
        let turns: Vec<SlotTurn> = (10..15).map(|span| slots.take(span)).collect();
        for (unit, turn) in turns.iter().enumerate() {
            assert_eq!(turn.unit, unit);
            assert_eq!(turn.slot, unit % 2);
            assert!(turn.copies);
            assert_eq!(turn.behind, unit.checked_sub(2));
        }
        assert_eq!(slots.units(), 5);
    }

    #[test]
    fn a_slot_that_holds_its_unit_from_the_pass_before_is_not_copied_again() {
        let mut slots = CardSlots::new();
        // one or two staged units: copied once, then read where they lie
        assert!(slots.take(7).copies);
        assert!(slots.take(8).copies);
        slots.end_pass();
        let (first, second) = (slots.take(7), slots.take(8));
        assert!(!first.copies && !second.copies);
        assert_eq!((first.behind, second.behind), (None, None));
        // three: slot 0's last unit is the third, so the next pass copies its first again
        slots.end_pass();
        for span in [7, 8, 9] {
            slots.take(span);
        }
        slots.end_pass();
        assert!(slots.take(7).copies);
        assert!(!slots.take(8).copies);
        // a failed pass whose readers retired: nothing is known held
        assert_eq!(slots.fail(true), PassFailure::OpenGates);
        assert!(slots.take(7).copies);
        assert!(slots.take(8).copies);
    }

    /// A small deterministic generator (no dependency for one test).
    struct Draw(u64);
    impl Draw {
        fn below(&mut self, bound: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) as usize) % bound
        }
    }

    /// **The order the turns give two queues holds every read**: a copy queue and a compute queue,
    /// each running its packets in order, are stepped in a drawn interleaving; a copy waits for its
    /// `behind`'s consumed signal, a unit's first reader for its ready signal (where it copies). Every
    /// read must find its own unit's span in its slot, no copy may overwrite a slot whose unit still
    /// has a reader to run, and both queues must drain (no gate waits forever), over passes of drawn
    /// spans, slots kept between them.
    #[test]
    fn two_queues_in_any_interleaving_read_every_unit_from_its_own_bytes() {
        #[derive(Clone, Copy, Debug)]
        enum Copy {
            Gate(usize),
            Write { unit: usize, slot: usize, span: u32 },
            Ready(usize),
        }
        #[derive(Clone, Copy, Debug)]
        enum Compute {
            Gate(usize),
            Read { unit: usize, slot: usize, span: u32 },
            Consumed(usize),
        }
        let mut draw = Draw(0x5eed);
        let mut slots = CardSlots::new();
        // the slots' bytes on the "card", kept across passes as the slots are
        let mut card: [Option<u32>; CARD_SLOTS] = [None, None];
        for pass in 0..400 {
            let units = draw.below(9);
            let spans: Vec<u32> = (0..units)
                .map(|_| u32::try_from(draw.below(6)).expect("small"))
                .collect();
            let (mut copies, mut compute) = (Vec::new(), Vec::new());
            for span in &spans {
                let turn = slots.take(*span);
                if turn.copies {
                    if let Some(behind) = turn.behind {
                        copies.push(Copy::Gate(behind));
                    }
                    copies.push(Copy::Write {
                        unit: turn.unit,
                        slot: turn.slot,
                        span: *span,
                    });
                    copies.push(Copy::Ready(turn.unit));
                    compute.push(Compute::Gate(turn.unit));
                }
                for _ in 0..=draw.below(3) {
                    compute.push(Compute::Read {
                        unit: turn.unit,
                        slot: turn.slot,
                        span: *span,
                    });
                }
                compute.push(Compute::Consumed(turn.unit));
            }
            let (mut ready, mut consumed) = (vec![false; units], vec![false; units]);
            let (mut at_copy, mut at_compute) = (0, 0);
            while at_copy < copies.len() || at_compute < compute.len() {
                let copy_runs = match copies.get(at_copy) {
                    Some(Copy::Gate(unit)) => consumed[*unit],
                    Some(_) => true,
                    None => false,
                };
                let compute_runs = match compute.get(at_compute) {
                    Some(Compute::Gate(unit)) => ready[*unit],
                    Some(_) => true,
                    None => false,
                };
                assert!(
                    copy_runs || compute_runs,
                    "pass {pass}: both queues wait ({spans:?})"
                );
                if copy_runs && (!compute_runs || draw.below(2) == 0) {
                    match copies[at_copy] {
                        Copy::Gate(_) => {}
                        Copy::Write { unit, slot, span } => {
                            // the slot's unit before it in the pass has no reader left
                            if let Some(before) = unit.checked_sub(CARD_SLOTS) {
                                assert!(
                                    consumed[before],
                                    "pass {pass}: unit {unit} overwrote slot {slot} under a reader"
                                );
                            }
                            card[slot] = Some(span);
                        }
                        Copy::Ready(unit) => ready[unit] = true,
                    }
                    at_copy += 1;
                } else {
                    match compute[at_compute] {
                        Compute::Gate(_) => {}
                        Compute::Read { unit, slot, span } => assert_eq!(
                            card[slot],
                            Some(span),
                            "pass {pass}: unit {unit} read another unit's bytes ({spans:?})"
                        ),
                        Compute::Consumed(unit) => consumed[unit] = true,
                    }
                    at_compute += 1;
                }
            }
            // a pass now and then fails before its end: nothing is known held, the card's bytes are left as they
            // lie (a later pass must copy rather than trust them)
            if draw.below(10) == 0 {
                assert_eq!(slots.fail(true), PassFailure::OpenGates);
                card = [Some(u32::MAX), Some(u32::MAX)];
            } else {
                slots.end_pass();
            }
        }
    }

    #[test]
    fn a_pass_whose_readers_may_still_run_is_quarantined_for_good() {
        let mut slots = CardSlots::new();
        slots.take(1);
        assert_eq!(slots.fail(false), PassFailure::KeepClosed);
        assert!(slots.quarantined());
        // nothing gives the quarantine back, not even a later failure whose readers retired
        assert_eq!(slots.fail(true), PassFailure::KeepClosed);
        assert!(slots.quarantined());
    }

    /// **One pass cancelled while its copies and reads are in flight**, `open_always` the old answer
    /// (every gate opened whatever the compute queue did). The copy queue is handed its packets at once;
    /// the compute queue gets its packets at a drawn step (before it, none of them runs). The pass is
    /// cancelled at a drawn step: where the compute queue had its packets and has not finished them, its
    /// completion is uncertain, and it may go on running them, so the simulation goes on stepping both
    /// queues in a drawn order after the host's answer. Answers the first read of another unit's bytes or
    /// overwrite of a slot under a reader still to run.
    fn cancelled_pass(draw: &mut Draw, open_always: bool) -> Result<(), String> {
        #[derive(Clone, Copy)]
        enum Copy {
            Gate(usize),
            Write { unit: usize, slot: usize, span: u32 },
            Ready(usize),
        }
        #[derive(Clone, Copy)]
        enum Compute {
            Gate(usize),
            Read { unit: usize, slot: usize, span: u32 },
            Consumed(usize),
        }
        let mut slots = CardSlots::new();
        let units = 2 + draw.below(7);
        let (mut copies, mut compute) = (Vec::new(), Vec::new());
        let mut reads_left = vec![0usize; units];
        for (unit, left) in reads_left.iter_mut().enumerate() {
            let span = u32::try_from(unit).map_err(|error| error.to_string())?;
            let turn = slots.take(span);
            if turn.copies {
                if let Some(behind) = turn.behind {
                    copies.push(Copy::Gate(behind));
                }
                copies.push(Copy::Write {
                    unit,
                    slot: turn.slot,
                    span,
                });
                copies.push(Copy::Ready(unit));
                compute.push(Compute::Gate(unit));
            }
            let reads = 1 + draw.below(3);
            *left = reads;
            for _ in 0..reads {
                compute.push(Compute::Read {
                    unit,
                    slot: turn.slot,
                    span,
                });
            }
            compute.push(Compute::Consumed(unit));
        }
        let (mut ready, mut consumed) = (vec![false; units], vec![false; units]);
        let mut card: [Option<u32>; CARD_SLOTS] = [None, None];
        let (mut at_copy, mut at_compute) = (0, 0);
        let handed_at = draw.below(copies.len() + compute.len());
        let cancel_at = draw.below(copies.len() + compute.len() + 1);
        let mut handed = false;
        for step in 0.. {
            // (a pass cancelled before its compute packets were handed on never hands them on)
            if step == handed_at && step <= cancel_at {
                handed = true;
            }
            if step == cancel_at {
                let retired = !handed || at_compute == compute.len();
                let answer = slots.fail(retired);
                if open_always || answer == PassFailure::OpenGates {
                    ready.iter_mut().for_each(|gate| *gate = true);
                    consumed.iter_mut().for_each(|gate| *gate = true);
                }
                // a quarantined pass is never handed on: a compute queue that had no packets gets none
            }
            let cancelled = step >= cancel_at;
            let copy_runs = match copies.get(at_copy) {
                Some(Copy::Gate(unit)) => consumed[*unit],
                Some(_) => true,
                None => false,
            };
            let compute_runs = handed
                && match compute.get(at_compute) {
                    Some(Compute::Gate(unit)) => ready[*unit],
                    Some(_) => true,
                    None => false,
                };
            if !copy_runs && !compute_runs {
                if !cancelled && step < handed_at {
                    continue;
                }
                return Ok(());
            }
            if copy_runs && (!compute_runs || draw.below(2) == 0) {
                match copies[at_copy] {
                    Copy::Gate(_) => {}
                    Copy::Write { unit, slot, span } => {
                        if let Some(before) = unit.checked_sub(CARD_SLOTS)
                            && handed
                            && reads_left[before] > 0
                        {
                            return Err(format!(
                                "unit {unit} overwrote slot {slot} under unit {before}'s reader"
                            ));
                        }
                        card[slot] = Some(span);
                    }
                    Copy::Ready(unit) => ready[unit] = true,
                }
                at_copy += 1;
            } else {
                match compute[at_compute] {
                    Compute::Gate(_) => {}
                    Compute::Read { unit, slot, span } => {
                        if card[slot] != Some(span) {
                            return Err(format!(
                                "unit {unit} read another unit's bytes in slot {slot}"
                            ));
                        }
                        reads_left[unit] -= 1;
                    }
                    Compute::Consumed(unit) => consumed[unit] = true,
                }
                at_compute += 1;
            }
        }
        Ok(())
    }

    /// **A pass cancelled during its reads and copies** (the review of `38d95c853`, High): the rule's answer
    /// holds every read whatever step the cancellation lands on, and opening every gate whatever the compute
    /// queue did (the first form's abandon) lets a copy overwrite a slot under a reader that still runs.
    #[test]
    fn a_pass_cancelled_mid_flight_never_frees_a_slot_under_a_reader() {
        let mut draw = Draw(0xca9ce1);
        for trial in 0..3000 {
            if let Err(broken) = cancelled_pass(&mut draw, false) {
                panic!("trial {trial}: {broken}");
            }
        }
        let mut draw = Draw(0xca9ce1);
        let broken = (0..3000)
            .filter(|_| cancelled_pass(&mut draw, true).is_err())
            .count();
        assert!(
            broken > 0,
            "opening every gate on an uncertain completion broke no read"
        );
    }
}
