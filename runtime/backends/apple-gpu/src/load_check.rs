// =============================================================================
// File: load_check.rs
// Description: The check of a load's weights behind the writes that placed them: threads that hash every leaf where it lies in the
//              arena, at most four writes behind, and the word the seal waits for.
// Example: let crew = LeafCrew::over(memory)?; crew.check(leaf); crew.room(FOUR_WRITES); let whole = crew.finish()?;
// =============================================================================

//! **A write places its bytes and answers; its leaves are checked behind it** (ADR-0035 amendment of 2026-12-26). Every byte is
//! hashed once by the device, and it is the byte the GPU will read, not the host's copy of it. A leaf of a bank that lies in an order of
//! its own (`crate::nano_order`) is turned back into the bytes the manifest names, so its check covers the turning too.
//!
//! **Nothing reads the arena before the seal**, and [`LeafCrew::finish`] answers how many leaves were checked only once all of them were and
//! none was wrong. A wrong leaf is told by the next write or the seal, the first one in the file's order where there are several.
//! Dropping the crew joins its threads, so the arena is freed behind them.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use tenta_execution_artifact::{ChunkDigest, chunk_leaves};

use crate::nano_order::Bands;

/// The most bytes that lie unchecked in the arena: four writes.
pub(crate) const MOST_BEHIND: usize = 4 * 16 * 1024 * 1024;
/// The most threads a crew has.
const THREADS: usize = 16;

/// The arena as a crew's threads and the write that places reach it.
///
/// Whoever writes a range writes it once and hands it to the crew behind the write, so no range is read while it is written.
pub(crate) trait ArenaBytes: Send + Sync {
    /// Lends `length` bytes from `at` to `read`; `false` for a range past the end.
    fn lend(&self, at: usize, length: usize, read: &mut dyn FnMut(&[u8])) -> bool;
    /// Lends them to be written.
    fn fill(&self, at: usize, length: usize, write: &mut dyn FnMut(&mut [u8])) -> bool;
}

/// One leaf that lies in the arena.
pub(crate) struct Leaf {
    /// Its first byte in the order of the file: the first wrong one names the refusal.
    pub(crate) place: u64,
    /// The manifest's tensor, and the leaf of it.
    pub(crate) tensor: usize,
    pub(crate) leaf: usize,
    pub(crate) digest: ChunkDigest,
    /// Where it lies, whole bands where the tensor has an order of its own.
    pub(crate) at: usize,
    pub(crate) length: usize,
    /// The bands it lies in, and its first byte and its length in their rows.
    pub(crate) bands: Option<(Bands, usize, usize)>,
}

impl Leaf {
    /// Whether the bytes that lie there are the manifest's, none where they are past the arena.
    fn holds(&self, memory: &dyn ArenaBytes, rows: &mut Vec<u8>) -> Option<bool> {
        let mut right = false;
        let lent = memory.lend(self.at, self.length, &mut |own| {
            let own = match &self.bands {
                None => Some(own),
                Some((bands, first, length)) => {
                    rows.resize(own.len(), 0);
                    bands.rows(own, rows);
                    rows.get(*first..).and_then(|own| own.get(..*length))
                }
            };
            right = own.is_some_and(|own| chunk_leaves(own) == [self.digest]);
        });
        lent.then_some(right)
    }
}

/// Why a crew refuses: a leaf that is not the manifest's, or a check that broke off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wrong {
    Leaf { tensor: usize, leaf: usize },
    Broken,
}

#[derive(Default)]
struct State {
    waiting: VecDeque<Leaf>,
    /// The bytes handed over and not checked yet.
    behind: usize,
    checked: usize,
    /// The first wrong leaf in the file's order: its place, its tensor, its number there.
    wrong: Option<(u64, usize, usize)>,
    broken: bool,
    closing: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    work: Condvar,
    done: Condvar,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Checks leaves until the crew closes.
    fn work(&self, memory: &dyn ArenaBytes) {
        let mut rows = Vec::new();
        let mut state = self.state();
        loop {
            let Some(leaf) = state.waiting.pop_front() else {
                if state.closing {
                    return;
                }
                state = self
                    .work
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
                continue;
            };
            drop(state);
            let held = catch_unwind(AssertUnwindSafe(|| leaf.holds(memory, &mut rows)));
            state = self.state();
            match held {
                Ok(Some(true)) => state.checked += 1,
                Ok(Some(false)) => {
                    let own = (leaf.place, leaf.tensor, leaf.leaf);
                    state.wrong = Some(state.wrong.map_or(own, |first| first.min(own)));
                }
                Ok(None) | Err(_) => state.broken = true,
            }
            state.behind -= leaf.length;
            self.done.notify_all();
        }
    }
}

/// The threads that check one load's leaves.
pub(crate) struct LeafCrew {
    shared: Arc<Shared>,
    pub(crate) memory: Arc<dyn ArenaBytes>,
    threads: Vec<JoinHandle<()>>,
}

impl LeafCrew {
    /// A crew over the arena `memory`; none where the system starts no thread, and the writes check their leaves themselves.
    pub(crate) fn over(memory: Arc<dyn ArenaBytes>) -> Option<Self> {
        let count = std::thread::available_parallelism().map_or(1, usize::from);
        let shared = Arc::new(Shared::default());
        let threads = (0..count.min(THREADS)).filter_map(|_| {
            let (shared, memory) = (shared.clone(), memory.clone());
            std::thread::Builder::new()
                .name("tenta-apple-load-check".to_owned())
                .spawn(move || shared.work(&*memory))
                .ok()
        });
        let threads = threads.collect::<Vec<_>>();
        (!threads.is_empty()).then_some(Self {
            shared,
            memory,
            threads,
        })
    }

    /// The crew with one more thread, which does `job` beside the writes and is joined as the others are; without that thread the job is
    /// not done.
    pub(crate) fn beside(mut self, job: impl FnOnce() + Send + 'static) -> Self {
        let thread = std::thread::Builder::new().name("tenta-apple-load-beside".to_owned());
        self.threads.extend(thread.spawn(job).ok());
        self
    }

    /// Hands over leaves that lie in the arena and that nobody writes again.
    pub(crate) fn check(&self, leaves: impl IntoIterator<Item = Leaf>) {
        let mut state = self.shared.state();
        for leaf in leaves {
            state.behind += leaf.length;
            state.waiting.push_back(leaf);
        }
        drop(state);
        self.shared.work.notify_all();
    }

    /// **Waits until no more than `most` bytes are unchecked.**
    ///
    /// # Errors
    ///
    /// A leaf that is not the manifest's, the first in the file's order of all that were handed over, or a check that broke off.
    pub(crate) fn room(&self, most: usize) -> Result<(), Wrong> {
        let mut state = self.shared.state();
        loop {
            let refuses = state.broken || state.wrong.is_some();
            if state.behind <= if refuses { 0 } else { most } {
                return match state.wrong {
                    Some((_, tensor, leaf)) => Err(Wrong::Leaf { tensor, leaf }),
                    None if state.broken => Err(Wrong::Broken),
                    None => Ok(()),
                };
            }
            state = self
                .shared
                .done
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// **Waits for every leaf** and answers how many were checked.
    ///
    /// # Errors
    ///
    /// As [`Self::room`].
    pub(crate) fn finish(&self) -> Result<usize, Wrong> {
        self.room(0)?;
        Ok(self.shared.state().checked)
    }
}

impl Drop for LeafCrew {
    /// What nobody has begun is let go, and the threads are joined: the arena may be freed behind this.
    fn drop(&mut self) {
        let mut state = self.shared.state();
        state.closing = true;
        let left = state
            .waiting
            .drain(..)
            .map(|leaf| leaf.length)
            .sum::<usize>();
        state.behind -= left;
        drop(state);
        self.shared.work.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
