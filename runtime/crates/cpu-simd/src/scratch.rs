// =============================================================================
// File: scratch.rs
// Description: One exclusive scratch value a participant of a parallel step, handed out at most once each from a borrowed slice with no allocation and no lock.
// Example: let slots = ScratchSlots::new(&mut scratch); lease.run(n, &|task| { let mine = slots.claim(participant); })
// =============================================================================

//! **Why this exists.** `Lease::run_with_scratch` gives each participant of a step its own
//! `&mut S`. Safe Rust can hand `&mut` elements of one slice to several threads only through
//! shared storage, and the safe storage is a lock per element: on macOS the first `lock` of a `std`
//! mutex allocates its pthread mutex, so every step allocated once a participant. [`ScratchSlots`]
//! is that storage as atomics: it holds the slice's exclusive borrow and gives each element out at
//! most once.
//!
//! **The `unsafe`.** Two lines: the `Sync` impl and the dereference of a claimed pointer. Sound
//! because (1) the slots hold the slice's `&'a mut` borrow for their whole life, so nothing else
//! reaches the elements meanwhile; (2) each slot points at a distinct element; (3) a slot is
//! emptied by an atomic swap, so a pointer is returned from `claim` once; and (4) the returned
//! borrow is tied to the `&self` of the claim, which a step keeps until its participants return.
//! So at any moment each element is reachable through at most one live `&mut`.

use crate::pool::MAX_SPANNING_PARTICIPANTS;
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};

/// The elements of one scratch slice, claimable once each.
pub(crate) struct ScratchSlots<'a, S> {
    slots: [AtomicPtr<S>; MAX_SPANNING_PARTICIPANTS],
    _borrow: PhantomData<&'a mut [S]>,
}

// SAFETY: a `ScratchSlots` shared between threads only hands each element to one of them, through
// an atomic swap, so an `S` is used by one thread at a time; that is `Send`, which is all it asks.
unsafe impl<S: Send> Sync for ScratchSlots<'_, S> {}

impl<'a, S> ScratchSlots<'a, S> {
    /// Slots for the first [`MAX_SPANNING_PARTICIPANTS`] elements of `scratch` (slot `i` is element `i`).
    pub(crate) fn new(scratch: &'a mut [S]) -> Self {
        let slots = std::array::from_fn(|_| AtomicPtr::new(ptr::null_mut()));
        for (slot, element) in slots.iter().zip(scratch.iter_mut()) {
            slot.store(ptr::from_mut(element), Ordering::Relaxed);
        }
        Self {
            slots,
            _borrow: PhantomData,
        }
    }

    /// Element `index`, or `None` where it is past the slots or was claimed already.
    // The element is reached through the slot's atomic, not through `&self` itself: the claim is
    // the exclusivity the lint asks for, taken once by the swap.
    #[allow(clippy::mut_from_ref)]
    #[must_use]
    pub(crate) fn claim(&self, index: usize) -> Option<&mut S> {
        let pointer = self
            .slots
            .get(index)?
            .swap(ptr::null_mut(), Ordering::AcqRel);
        // SAFETY: a non-null pointer was made from a distinct element of the slice this value
        // borrows exclusively for `'a`, and the swap above took it out, so no other `&mut` to the
        // element exists or can be made; the result borrows `self`, which outlives its use.
        unsafe { pointer.as_mut() }
    }
}

#[cfg(test)]
mod tests {
    use super::ScratchSlots;

    #[test]
    fn each_element_is_claimed_once() {
        let mut values = [1_u32, 2, 3];
        {
            let slots = ScratchSlots::new(&mut values);
            assert_eq!(slots.claim(1).map(|value| *value), Some(2));
            assert!(slots.claim(1).is_none());
            assert!(slots.claim(3).is_none());
            assert!(slots.claim(99).is_none());
            if let Some(value) = slots.claim(0) {
                *value = 10;
            }
        }
        assert_eq!(values, [10, 2, 3]);
    }

    #[test]
    fn participants_on_threads_each_get_their_own() {
        let mut values = [0_usize; 8];
        {
            let slots = ScratchSlots::new(&mut values);
            std::thread::scope(|scope| {
                for index in 0..8 {
                    let slots = &slots;
                    scope.spawn(move || {
                        if let Some(value) = slots.claim(index) {
                            *value += index + 1;
                        }
                        assert!(slots.claim(index).is_none());
                    });
                }
            });
        }
        assert_eq!(values, [1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
