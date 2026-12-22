// =============================================================================
// File: crew.rs
// Description: The host threads of a Nano block as the backend supplies them, and disjoint parts handed out to them.
// Example: hand_out(&Alone, rows.chunks_mut(width), |part, rows| fill(part, rows))?;
// =============================================================================

//! This crate starts no thread. A backend passes a [`Crew`] over the pool it already holds, and [`Alone`] is the
//! caller's own thread. A task owns its part of every output, so which thread runs it, and when, changes no bits.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The threads a block's host work is shared over.
pub trait Crew {
    /// Runs `work(0)` to `work(tasks - 1)`, each exactly once, on any threads and in any order. Returns when all of
    /// them are done.
    fn each(&self, tasks: usize, work: &(dyn Fn(usize) + Sync));
}

/// The caller's thread, in order.
#[derive(Clone, Copy, Debug)]
pub struct Alone;

impl Crew for Alone {
    fn each(&self, tasks: usize, work: &(dyn Fn(usize) + Sync)) {
        (0..tasks).for_each(work);
    }
}

/// Gives every part to one task, with its place in `parts`. `None` when a task refuses its part. The other parts
/// are worked all the same. A part the crew never took is refused too.
pub fn hand_out<T: Send>(
    crew: &impl Crew,
    parts: impl Iterator<Item = T>,
    work: impl Fn(usize, T) -> Option<()> + Sync,
) -> Option<()> {
    // No lock is ever waited for: each is taken once, by the task of its part.
    let parts = parts.map(|part| Mutex::new(Some(part))).collect::<Vec<_>>();
    let done = AtomicUsize::new(0);
    crew.each(parts.len(), &|task| {
        let part = parts.get(task).and_then(|part| part.lock().ok()?.take());
        if part.and_then(|part| work(task, part)).is_some() {
            done.fetch_add(1, Ordering::Relaxed);
        }
    });
    (done.into_inner() == parts.len()).then_some(())
}
