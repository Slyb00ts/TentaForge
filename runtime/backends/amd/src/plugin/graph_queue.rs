// =============================================================================
// File: graph_queue.rs
// Description: One graph executor a card and security context (TF-P02-082, ADR-0039 amendment of
//              2026-11-02): the card-free ledger of the shared queue and code buffer every graph
//              load of one (card, security context, tenant, incarnation) runs on — the charge taken
//              once, the holder count, the one run that has it out, the waiters in ticket order,
//              the fence that a run whose completion was not proven leaves, and the charges a
//              fenced executor withholds until its queue is destroyed.
// Example: let (id, paid) = queues.join(key, charge); ...; let left = queues.leave(id, fenced, 0);
// =============================================================================

//! **What the ledger decides, and what it does not.** A slot is one executor of one
//! [`QueueKey`] — a card, a security context, a tenant and a device incarnation: its graph-class
//! charge (taken by the load that created the slot), its holders (every begun load of the key, from
//! `begin_graph_load` to its abort or the release of its workspace), whether a run has the executor
//! out, the runs waiting for it (one ticket each, served first come first served), and whether a run
//! fenced it. The executor value itself is opaque here (`E`): the AMD queue, its signal and the code
//! buffer in production, a number in the controls below. Creating it is the caller's, lazily, at the
//! first seal.
//!
//! **Keyed by the security context, not by the card alone** (review finding A): a run of one context
//! that does not prove its completion fences that context's executor and nobody else's; another
//! tenant's loads on the same card keep running on their own executor.
//!
//! **A fenced slot is no longer its key's**: a new load of the key starts a fresh slot (a new
//! queue), while the fenced one keeps its executor with the loads that held it, every one of whose
//! runs is refused as a lost device, until the last of them goes. Its charge, and the run-state
//! charges of the fenced loads that left it, are then answered as **withheld** ([`Left::withheld`]):
//! the caller refunds them only once dropping the executor recorded its queue's destroy without a
//! freeze (review finding C), and keeps them otherwise.

use std::collections::{BTreeMap, VecDeque};

/// **Whose executor a load runs on** (review finding A): one executor serves the graph loads of one
/// card, one security envelope (context and tenant) and one device incarnation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct QueueKey {
    pub(crate) card: u32,
    pub(crate) security_context: u64,
    pub(crate) tenant: u64,
    pub(crate) incarnation: u64,
}

/// One executor of one key.
#[derive(Debug)]
struct Slot<E> {
    key: QueueKey,
    /// `None` before the first seal created it, and while a run has it out.
    executor: Option<E>,
    holders: u32,
    /// The graph-class bytes charged for it; refunded with its last holder unless fenced.
    charge: u64,
    /// Run-state charges of fenced loads that left the slot, withheld with it (finding C).
    withheld: u64,
    /// A run has the executor out.
    out: bool,
    /// A run did not prove its completion: every later take is refused.
    fenced: bool,
    /// The waiting runs' tickets, oldest first: the executor goes to the front one.
    tickets: VecDeque<u64>,
}

/// What a take answers.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Take<E> {
    /// The executor, now out with the caller until [`CardQueues::give_back`].
    Ready(E),
    /// Another run has it out, or an older ticket is ahead: wait and ask again with the ticket.
    Wait,
    /// A run of this slot did not complete: the key's graph queue is lost to its loads.
    Fenced,
    /// No executor: the slot is gone or was never created (no seal yet).
    Absent,
}

/// What a holder's departure (or a run's return) gave back, all only with the last holder: the
/// bytes to refund now, the executor to drop, and — for a fenced slot — the bytes to refund only
/// once that drop proved its queue destroyed.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Left<E> {
    /// The `gpu_id` of the card the slot served, whose graph class the bytes are refunded to;
    /// `None` where no slot went (nothing is refunded).
    pub(crate) card: Option<u32>,
    pub(crate) refund: u64,
    pub(crate) dropped: Option<E>,
    pub(crate) withheld: u64,
}

impl<E> Left<E> {
    const fn nothing(dropped: Option<E>) -> Self {
        Self {
            card: None,
            refund: 0,
            dropped,
            withheld: 0,
        }
    }
}

/// Every graph executor of the backend, by a number of their own.
#[derive(Debug)]
pub(crate) struct CardQueues<E> {
    slots: BTreeMap<u64, Slot<E>>,
    /// The key's live (unfenced) slot, the one a new load joins.
    current: BTreeMap<QueueKey, u64>,
    next: u64,
    next_ticket: u64,
    /// Every `Wait` a take answered (the controls read it).
    waits: u64,
}

impl<E> Default for CardQueues<E> {
    fn default() -> Self {
        Self {
            slots: BTreeMap::new(),
            current: BTreeMap::new(),
            next: 0,
            next_ticket: 0,
            waits: 0,
        }
    }
}

impl<E> CardQueues<E> {
    /// The charge a load of `key` that joins now pays: `charge` when the key has no live slot,
    /// zero when it joins one. Read before the class check; [`Self::join`] takes it.
    #[must_use]
    pub(crate) fn join_cost(&self, key: QueueKey, charge: u64) -> u64 {
        if self.current.contains_key(&key) {
            0
        } else {
            charge
        }
    }

    /// A begun load of `key` holds the key's live slot, created with `charge` when there is none.
    /// Answers the slot and what this load paid (`charge` or zero).
    pub(crate) fn join(&mut self, key: QueueKey, charge: u64) -> (u64, u64) {
        if let Some(id) = self.current.get(&key).copied()
            && let Some(slot) = self.slots.get_mut(&id)
        {
            slot.holders = slot.holders.saturating_add(1);
            return (id, 0);
        }
        self.next += 1;
        let id = self.next;
        self.slots.insert(
            id,
            Slot {
                key,
                executor: None,
                holders: 1,
                charge,
                withheld: 0,
                out: false,
                fenced: false,
                tickets: VecDeque::new(),
            },
        );
        self.current.insert(key, id);
        (id, charge)
    }

    /// Whether slot `id` needs its executor made (no executor, none out, not fenced).
    #[must_use]
    pub(crate) fn needs_executor(&self, id: u64) -> bool {
        self.slots
            .get(&id)
            .is_some_and(|slot| slot.executor.is_none() && !slot.out && !slot.fenced)
    }

    /// Whether slot `id` is fenced.
    #[must_use]
    pub(crate) fn is_fenced(&self, id: u64) -> bool {
        self.slots.get(&id).is_some_and(|slot| slot.fenced)
    }

    /// Installs the executor a seal made for slot `id`. Answers it back when the slot cannot take
    /// it (gone, fenced, or one already there): the caller drops it.
    pub(crate) fn install(&mut self, id: u64, executor: E) -> Result<(), E> {
        match self.slots.get_mut(&id) {
            Some(slot) if slot.executor.is_none() && !slot.out && !slot.fenced => {
                slot.executor = Some(executor);
                Ok(())
            }
            _ => Err(executor),
        }
    }

    /// **Takes slot `id`'s executor out for one run, in ticket order.** `ticket` is the caller's
    /// place in the slot's line: `None` on a first attempt; a `Wait` gives it one (at the back), and
    /// a later attempt passes it again. The executor goes only to a caller whose ticket is the front
    /// one, or to a caller without one when nobody waits — so a run arriving while others wait never
    /// overtakes them (no starvation under a steady stream). Every answer but `Wait` clears the
    /// ticket from the line.
    pub(crate) fn take(&mut self, id: u64, ticket: &mut Option<u64>) -> Take<E> {
        let Some(slot) = self.slots.get_mut(&id) else {
            *ticket = None;
            return Take::Absent;
        };
        if slot.fenced {
            if let Some(mine) = ticket.take() {
                slot.tickets.retain(|each| *each != mine);
            }
            return Take::Fenced;
        }
        let turn = !slot.out
            && slot
                .tickets
                .front()
                .is_none_or(|front| Some(*front) == *ticket);
        if turn {
            if let Some(mine) = ticket.take() {
                slot.tickets.retain(|each| *each != mine);
            }
            return match slot.executor.take() {
                Some(executor) => {
                    slot.out = true;
                    Take::Ready(executor)
                }
                None => Take::Absent,
            };
        }
        if ticket.is_none() {
            self.next_ticket += 1;
            slot.tickets.push_back(self.next_ticket);
            *ticket = Some(self.next_ticket);
        }
        self.waits += 1;
        Take::Wait
    }

    /// A waiting run gives its ticket up (its load went, its deadline passed, or its attempt ended
    /// before its take): the next ticket may be served. Answers whether the line changed.
    pub(crate) fn cancel(&mut self, id: u64, ticket: u64) -> bool {
        self.slots.get_mut(&id).is_some_and(|slot| {
            let before = slot.tickets.len();
            slot.tickets.retain(|each| *each != ticket);
            slot.tickets.len() != before
        })
    }

    /// **Whether a waiter holding `ticket` should try again now**: its slot is gone or fenced (the
    /// attempt answers at once), or the executor is home and the ticket is the front one.
    #[must_use]
    pub(crate) fn may_take(&self, id: u64, ticket: Option<u64>) -> bool {
        self.slots.get(&id).is_none_or(|slot| {
            slot.fenced
                || (!slot.out
                    && slot
                        .tickets
                        .front()
                        .is_none_or(|front| Some(*front) == ticket))
        })
    }

    /// A run gives slot `id`'s executor back. `faulted` (the run did not prove its completion, or
    /// it lost the executor) fences the slot: it stops being its key's live slot, and keeps its
    /// executor and its charge. A slot every holder already left goes now ([`Self::leave`]).
    pub(crate) fn give_back(&mut self, id: u64, executor: Option<E>, faulted: bool) -> Left<E> {
        let Some(slot) = self.slots.get_mut(&id) else {
            return Left::nothing(executor);
        };
        slot.out = false;
        if faulted || executor.is_none() {
            slot.fenced = true;
            if self.current.get(&slot.key) == Some(&id) {
                self.current.remove(&slot.key);
            }
        }
        if slot.executor.is_none() {
            slot.executor = executor;
        }
        self.settle(id)
    }

    /// A holder of slot `id` goes (an abort, or the release of a sealed load's workspace); a
    /// `fenced` holder fences the slot and leaves `kept` — its own run-state charge, which it does
    /// not refund — with the slot, refunded with the slot's own once its queue is proven destroyed.
    /// With the last holder, and no run out, the slot goes ([`Left`]).
    pub(crate) fn leave(&mut self, id: u64, fenced: bool, kept: u64) -> Left<E> {
        if let Some(slot) = self.slots.get_mut(&id) {
            slot.holders = slot.holders.saturating_sub(1);
            slot.withheld = slot.withheld.saturating_add(kept);
            if fenced {
                slot.fenced = true;
                if self.current.get(&slot.key) == Some(&id) {
                    self.current.remove(&slot.key);
                }
            }
        }
        self.settle(id)
    }

    fn settle(&mut self, id: u64) -> Left<E> {
        let gone = self
            .slots
            .get(&id)
            .is_some_and(|slot| slot.holders == 0 && !slot.out);
        if !gone {
            return Left::nothing(None);
        }
        let Some(slot) = self.slots.remove(&id) else {
            return Left::nothing(None);
        };
        if self.current.get(&slot.key) == Some(&id) {
            self.current.remove(&slot.key);
        }
        if slot.fenced {
            Left {
                card: Some(slot.key.card),
                refund: 0,
                dropped: slot.executor,
                withheld: slot.charge.saturating_add(slot.withheld),
            }
        } else {
            Left {
                card: Some(slot.key.card),
                refund: slot.charge.saturating_add(slot.withheld),
                dropped: slot.executor,
                withheld: 0,
            }
        }
    }

    /// Slot `id`'s executor while it is home, to change (the controls' fault hook).
    #[cfg(test)]
    pub(crate) fn executor_mut(&mut self, id: u64) -> Option<&mut E> {
        self.slots
            .get_mut(&id)
            .and_then(|slot| slot.executor.as_mut())
    }

    /// Whether slot `id`'s executor is out with a run now.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_out(&self, id: u64) -> bool {
        self.slots.get(&id).is_some_and(|slot| slot.out)
    }

    /// The runs waiting for slot `id` now (tickets in its line).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn waiters(&self, id: u64) -> usize {
        self.slots.get(&id).map_or(0, |slot| slot.tickets.len())
    }

    /// Every `Wait` a take answered.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn waits(&self) -> u64 {
        self.waits
    }

    /// Executors made and still held (one code buffer each): control C10.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn executors(&self) -> usize {
        self.slots
            .values()
            .filter(|slot| slot.executor.is_some() || slot.out)
            .count()
    }

    /// Slots, live or fenced.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn slots(&self) -> usize {
        self.slots.len()
    }
}

/// What one attempt of a waiting take answered: done (with whatever the attempt produced), or
/// wait for slot `id`'s executor to come back and try again.
pub(crate) enum Attempt<T> {
    Done(T),
    Wait(u64),
}

/// **A take that waits instead of refusing, up to its own deadline**: `attempt` runs under the
/// lock `guard`; while it answers [`Attempt::Wait`], `wait` gives the lock up until the waiter may
/// try again and answers it held again, with `false` when its deadline passed first — then
/// `expired` answers (a clear refusal, never a hang). A run that finds another run with the queue
/// waits instead of being refused at once (it is refused `BUSY` only past its own deadline), a
/// waiter never outlives a fence (the fenced slot's take answers at once), and no waiter waits past
/// its deadline however long the line ahead of it is (review: no `N × RUN_DEADLINE` wait).
pub(crate) fn until_done<G, T>(
    mut guard: G,
    mut attempt: impl FnMut(&mut G) -> Attempt<T>,
    mut wait: impl FnMut(G, u64) -> (G, bool),
    expired: impl FnOnce(&mut G) -> T,
) -> (G, T) {
    loop {
        match attempt(&mut guard) {
            Attempt::Done(value) => return (guard, value),
            Attempt::Wait(id) => {
                let (next, in_time) = wait(guard, id);
                guard = next;
                if !in_time {
                    let value = expired(&mut guard);
                    return (guard, value);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::mpsc;
    use std::sync::{Arc, Condvar, Mutex, PoisonError};
    use std::thread;
    use std::time::{Duration, Instant};

    const CHARGE: u64 = 34 * 1024 * 1024;

    const fn key(card: u32) -> QueueKey {
        QueueKey {
            card,
            security_context: 1,
            tenant: 1,
            incarnation: 1,
        }
    }

    /// A take without a line: what a first attempt passes.
    fn take<E>(queues: &mut CardQueues<E>, id: u64) -> Take<E> {
        queues.take(id, &mut None)
    }

    /// **The charge is taken once a key**: the first load pays it, every later one joins for
    /// nothing; another card pays its own.
    #[test]
    fn the_first_load_of_a_card_pays_and_the_rest_join() {
        let mut queues = CardQueues::<u32>::default();
        assert_eq!(queues.join_cost(key(7), CHARGE), CHARGE);
        let (a, paid_a) = queues.join(key(7), CHARGE);
        assert_eq!(paid_a, CHARGE);
        assert_eq!(queues.join_cost(key(7), CHARGE), 0);
        let (b, paid_b) = queues.join(key(7), CHARGE);
        assert_eq!((b, paid_b), (a, 0));
        let (c, paid_c) = queues.join(key(9), CHARGE);
        assert_ne!(c, a);
        assert_eq!(paid_c, CHARGE);
        assert_eq!(queues.slots(), 2);
    }

    /// **Keyed by card, security context, tenant and incarnation** (review finding A, and the card-
    /// free half of the two-card control): each differing part makes its own slot and pays its own
    /// charge, and a fault of one key's run fences that key's slot alone — the other keys' runs on
    /// the same card take their executors as before, and their charges come back in full.
    #[test]
    fn a_fault_of_one_security_context_leaves_the_others_running() {
        let mut queues = CardQueues::<u32>::default();
        let base = key(1);
        let keys = [
            base,
            QueueKey { card: 2, ..base },
            QueueKey {
                security_context: 2,
                ..base
            },
            QueueKey { tenant: 2, ..base },
            QueueKey {
                incarnation: 2,
                ..base
            },
        ];
        let ids: Vec<u64> = keys
            .iter()
            .map(|each| {
                let (id, paid) = queues.join(*each, CHARGE);
                assert_eq!(paid, CHARGE, "{each:?} pays its own executor");
                assert_eq!(queues.install(id, id as u32), Ok(()));
                id
            })
            .collect();
        assert_eq!(queues.slots(), keys.len());
        // Tenant A (the first key) faults.
        let Take::Ready(executor) = take(&mut queues, ids[0]) else {
            panic!("ready");
        };
        let _ = queues.give_back(ids[0], Some(executor), true);
        assert_eq!(take(&mut queues, ids[0]), Take::Fenced);
        // Every other key — another card, another context, another tenant, another incarnation —
        // still runs on its own executor.
        for (each, id) in keys.iter().zip(&ids).skip(1) {
            assert!(!queues.is_fenced(*id), "{each:?} is not fenced");
            let Take::Ready(executor) = take(&mut queues, *id) else {
                panic!("{each:?} takes its executor");
            };
            assert_eq!(
                queues.give_back(*id, Some(executor), false),
                Left::nothing(None)
            );
            assert_eq!(
                queues.leave(*id, false, 0),
                Left {
                    card: Some(each.card),
                    refund: CHARGE,
                    dropped: Some(*id as u32),
                    withheld: 0,
                },
                "{each:?} is refunded in full"
            );
        }
        // A new load of tenant A's key starts a fresh slot; of another key, its own.
        assert_eq!(queues.join_cost(base, CHARGE), CHARGE);
    }

    /// **Created lazily, released with the last holder**: the executor is made at the first seal
    /// only, a second seal finds it made, and it is answered for dropping (with the charge
    /// refunded) only when the last holder leaves — holders are counted, so whichever leaves last.
    #[test]
    fn the_executor_goes_with_its_last_holder() {
        let mut queues = CardQueues::<u32>::default();
        let (id, _) = queues.join(key(1), CHARGE);
        let (same, _) = queues.join(key(1), CHARGE);
        assert_eq!(id, same);
        assert!(queues.needs_executor(id));
        assert_eq!(queues.install(id, 41), Ok(()));
        assert!(!queues.needs_executor(id), "the second seal finds it made");
        assert_eq!(queues.install(id, 42), Err(42), "never two executors");
        assert_eq!(queues.executors(), 1);
        assert_eq!(
            queues.leave(id, false, 0),
            Left::nothing(None),
            "a holder remains"
        );
        assert_eq!(
            queues.leave(id, false, 0),
            Left {
                card: Some(1),
                refund: CHARGE,
                dropped: Some(41),
                withheld: 0,
            }
        );
        assert_eq!((queues.slots(), queues.executors()), (0, 0));
        // The next load of the key pays again and makes a fresh executor.
        assert_eq!(queues.join_cost(key(1), CHARGE), CHARGE);
    }

    /// **An abort before any seal** gives the charge back with no executor to drop.
    #[test]
    fn an_abort_before_any_seal_refunds_the_charge() {
        let mut queues = CardQueues::<u32>::default();
        let (id, paid) = queues.join(key(3), CHARGE);
        assert_eq!(
            queues.leave(id, false, 0),
            Left {
                card: Some(3),
                refund: paid,
                dropped: None,
                withheld: 0,
            }
        );
    }

    /// **One run at a time**: a take while another run has the executor out answers `Wait`, never
    /// a refusal; the return makes it `Ready` again.
    #[test]
    fn a_second_take_waits_for_the_return() {
        let mut queues = CardQueues::<u32>::default();
        let (id, _) = queues.join(key(1), CHARGE);
        assert_eq!(take(&mut queues, id), Take::Absent, "no seal yet");
        assert_eq!(queues.install(id, 5), Ok(()));
        assert_eq!(take(&mut queues, id), Take::Ready(5));
        assert!(queues.is_out(id));
        let mut ticket = None;
        assert_eq!(queues.take(id, &mut ticket), Take::Wait);
        assert!(ticket.is_some(), "a waiter holds a ticket");
        assert!(!queues.may_take(id, ticket));
        assert_eq!(queues.give_back(id, Some(5), false), Left::nothing(None));
        assert!(!queues.is_out(id));
        assert!(queues.may_take(id, ticket));
        assert_eq!(queues.take(id, &mut ticket), Take::Ready(5));
        assert_eq!(
            (ticket, queues.waiters(id)),
            (None, 0),
            "served and out of the line"
        );
    }

    /// **First come, first served** (review minor: no starvation): three runs wait in order; a run
    /// arriving with no ticket while they wait is put at the back, never served before them, even
    /// when it asks at the moment the executor is home; a waiter that gives its ticket up lets the
    /// next one in.
    #[test]
    fn waiters_are_served_in_ticket_order() {
        let mut queues = CardQueues::<u32>::default();
        let (id, _) = queues.join(key(1), CHARGE);
        assert_eq!(queues.install(id, 5), Ok(()));
        let Take::Ready(executor) = take(&mut queues, id) else {
            panic!("ready");
        };
        let mut lines = [None, None, None];
        for line in &mut lines {
            assert_eq!(queues.take(id, line), Take::Wait);
        }
        assert_eq!(queues.waiters(id), 3);
        let _ = queues.give_back(id, Some(executor), false);
        // The executor is home, and a newcomer asks first: it waits behind the three.
        let mut newcomer = None;
        assert_eq!(queues.take(id, &mut newcomer), Take::Wait);
        assert_eq!(queues.waiters(id), 4);
        // Only the front ticket may take; the second and the third are told to keep waiting.
        assert!(!queues.may_take(id, lines[1]));
        assert_eq!(queues.take(id, &mut lines[1]), Take::Wait);
        assert_eq!(queues.waiters(id), 4, "a second ask keeps its place");
        // The first waiter gives up (its load went): the second is served next.
        let first = lines[0].take().expect("a ticket");
        assert!(queues.cancel(id, first));
        assert!(!queues.cancel(id, first), "a ticket is cancelled once");
        assert!(queues.may_take(id, lines[1]));
        assert_eq!(queues.take(id, &mut lines[1]), Take::Ready(5));
        let _ = queues.give_back(id, Some(5), false);
        assert_eq!(
            queues.take(id, &mut newcomer),
            Take::Wait,
            "the third is ahead"
        );
        assert_eq!(queues.take(id, &mut lines[2]), Take::Ready(5));
        let _ = queues.give_back(id, Some(5), false);
        assert_eq!(queues.take(id, &mut newcomer), Take::Ready(5));
        assert_eq!(queues.waiters(id), 0);
    }

    /// **A fault fences the slot, withholds its charge, and frees the key for a fresh one**: later
    /// takes answer `Fenced` and drop the taker's ticket; a new load starts a new slot and pays
    /// again; the fenced slot's executor is dropped with its last holder and its charge — with the
    /// run-state charges the fenced holders left it — answered as withheld, never as a refund.
    #[test]
    fn a_fault_fences_the_slot_and_withholds_its_charge() {
        const RUN_STATE: u64 = 26 * 1024 * 1024;
        let mut queues = CardQueues::<u32>::default();
        let (id, _) = queues.join(key(1), CHARGE);
        for _ in 0..2 {
            let _ = queues.join(key(1), CHARGE);
        }
        assert_eq!(queues.install(id, 5), Ok(()));
        let Take::Ready(executor) = take(&mut queues, id) else {
            panic!("ready");
        };
        let mut waiting = None;
        assert_eq!(queues.take(id, &mut waiting), Take::Wait);
        let _ = queues.give_back(id, Some(executor), true);
        assert!(queues.is_fenced(id));
        assert!(queues.may_take(id, waiting), "a fence wakes the waiter");
        assert_eq!(queues.take(id, &mut waiting), Take::Fenced);
        assert_eq!((waiting, queues.waiters(id)), (None, 0));
        assert!(!queues.needs_executor(id));
        assert_eq!(queues.install(id, 6), Err(6));
        let (fresh, paid) = queues.join(key(1), CHARGE);
        assert_ne!(fresh, id);
        assert_eq!(paid, CHARGE, "the fresh slot is charged");
        // Three fenced holders leave, two with their run state kept.
        assert_eq!(queues.leave(id, true, RUN_STATE), Left::nothing(None));
        assert_eq!(queues.leave(id, true, RUN_STATE), Left::nothing(None));
        assert_eq!(
            queues.leave(id, false, 0),
            Left {
                card: Some(1),
                refund: 0,
                dropped: Some(5),
                withheld: CHARGE + 2 * RUN_STATE,
            },
            "the fenced executor goes with its last holder, its charges withheld"
        );
        // A run that lost its executor (a panic took it) fences as well.
        assert_eq!(queues.install(fresh, 8), Ok(()));
        assert_eq!(take(&mut queues, fresh), Take::Ready(8));
        let _ = queues.give_back(fresh, None, false);
        assert_eq!(take(&mut queues, fresh), Take::Fenced);
        assert_eq!(
            queues.leave(fresh, true, 0),
            Left {
                card: Some(1),
                refund: 0,
                dropped: None,
                withheld: CHARGE,
            },
            "no executor to drop: nothing proves its queue destroyed, the caller keeps it"
        );
    }

    /// **A slot whose holders left while a run had it out** goes at the return.
    #[test]
    fn a_slot_left_during_a_run_goes_at_the_return() {
        let mut queues = CardQueues::<u32>::default();
        let (id, _) = queues.join(key(1), CHARGE);
        assert_eq!(queues.install(id, 5), Ok(()));
        let Take::Ready(executor) = take(&mut queues, id) else {
            panic!("ready");
        };
        assert_eq!(queues.leave(id, false, 0).dropped, None, "out: kept");
        assert_eq!(
            queues.give_back(id, Some(executor), false),
            Left {
                card: Some(1),
                refund: CHARGE,
                dropped: Some(5),
                withheld: 0,
            }
        );
    }

    /// The production shape of a waiting take, over a plain mutex and condition: a run out, a
    /// waiter in [`until_done`] with its own deadline and ticket, the run's return wakes it.
    fn take_waiting(
        shared: &(Mutex<CardQueues<u32>>, Condvar),
        id: u64,
        patience: Duration,
    ) -> Result<u32, &'static str> {
        let deadline = Instant::now() + patience;
        let ticket = Cell::new(None);
        let guard = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
        let (mut guard, taken) = until_done(
            guard,
            |queues| {
                let mut mine = ticket.get();
                let answer = match queues.take(id, &mut mine) {
                    Take::Ready(executor) => Attempt::Done(Ok(executor)),
                    Take::Wait => Attempt::Wait(id),
                    Take::Fenced => Attempt::Done(Err("device lost")),
                    Take::Absent => Attempt::Done(Err("absent")),
                };
                ticket.set(mine);
                answer
            },
            |guard, id| {
                let mut guard = guard;
                loop {
                    if guard.may_take(id, ticket.get()) {
                        return (guard, true);
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        return (guard, false);
                    }
                    guard = shared
                        .1
                        .wait_timeout(guard, deadline - now)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
            },
            |_| Err("waited past its deadline"),
        );
        if let Some(mine) = ticket.get()
            && guard.cancel(id, mine)
        {
            shared.1.notify_all();
        }
        drop(guard);
        taken
    }

    /// One run holds the executor while a waiter waits; `end` then returns it (`Some(fault)`) or
    /// never does (`None`). Answers the waiter's outcome and how many tickets are left in the line.
    /// No sleep decides anything: the waiter's presence is read from the line itself.
    fn waiter_outcome(end: Option<bool>, patience: Duration) -> (Result<u32, &'static str>, usize) {
        let shared = Arc::new((Mutex::new(CardQueues::<u32>::default()), Condvar::new()));
        let id = {
            let mut queues = shared.0.lock().expect("lock");
            let (id, _) = queues.join(key(1), CHARGE);
            let _ = queues.join(key(1), CHARGE);
            queues.install(id, 77).expect("installed");
            id
        };
        let executor = take_waiting(&shared, id, patience).expect("the first run takes it");
        let (sender, receiver) = mpsc::channel();
        let waiter = {
            let shared = Arc::clone(&shared);
            thread::spawn(move || {
                let taken = take_waiting(&shared, id, patience);
                if let Ok(executor) = taken {
                    let mut queues = shared.0.lock().expect("lock");
                    let _ = queues.give_back(id, Some(executor), false);
                    shared.1.notify_all();
                }
                sender.send(taken).expect("sent");
            })
        };
        if let Some(fault) = end {
            // The waiter is in the line (its ticket taken) while the run holds the executor.
            let until = Instant::now() + Duration::from_secs(10);
            loop {
                let waiting = shared.0.lock().expect("lock").waiters(id);
                if waiting == 1 {
                    break;
                }
                assert!(Instant::now() < until, "the waiter never queued");
                thread::yield_now();
            }
            let mut queues = shared.0.lock().expect("lock");
            let _ = queues.give_back(id, Some(executor), fault);
            shared.1.notify_all();
        }
        let outcome = receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("the waiter is woken, never hung");
        waiter.join().expect("joined");
        let left = shared.0.lock().expect("lock").waiters(id);
        (outcome, left)
    }

    /// **The waiter wakes with the executor** after an ordinary return.
    #[test]
    fn a_waiter_wakes_with_the_executor() {
        assert_eq!(
            waiter_outcome(Some(false), Duration::from_secs(10)),
            (Ok(77), 0)
        );
    }

    /// **The waiter wakes refused as a lost device** after a faulted return: it never hangs.
    #[test]
    fn a_waiter_wakes_refused_after_a_fault() {
        assert_eq!(
            waiter_outcome(Some(true), Duration::from_secs(10)),
            (Err("device lost"), 0)
        );
    }

    /// **A waiter has its own deadline** (review minor): a run that never returns the executor
    /// leaves the waiter refused by name at its deadline, its ticket given back — not held for as
    /// long as the runs ahead of it might take.
    #[test]
    fn a_waiter_is_refused_at_its_own_deadline() {
        let started = Instant::now();
        assert_eq!(
            waiter_outcome(None, Duration::from_millis(50)),
            (Err("waited past its deadline"), 0)
        );
        assert!(started.elapsed() < Duration::from_secs(10));
    }
}
