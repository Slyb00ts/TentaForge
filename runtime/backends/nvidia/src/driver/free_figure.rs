// =============================================================================
// File: free_figure.rs
// Description: A card's free memory as the serving threads read it: the last reading, moved by what this process took and
//              gave back since, and read anew by a thread of its own, so no serving thread asks the driver for it.
// Example: let free = card.figure.answer(open_reader, || ask_the_driver())?;
// =============================================================================

//! **Why no serving thread asks.** The driver answers the question under a lock that another process, or another thread,
//! may hold for seconds: one such question held the serving thread for 3.7 s in a burst of eight clients (Qwen4-35B-A3B on
//! one RTX 3090).
//!
//! **What an old figure can do wrong.** The byte budget of the card is the ledger's and reads no figure of this file, so the
//! ceiling holds whatever the figure says. This process's own allocations and mapped pieces move the figure at once; what
//! only a reading sees is another process, and what the driver takes for itself. Too high a figure lets a map be tried
//! that the driver then refuses as out of memory, which is undone and answered as a full card, as a race with another
//! process always was. Too low a figure refuses a map the card could hold until the next reading: at most
//! [`FRESH`] and the reading's own time under load, and behind a rest longer than [`OLD`] the reader is waited for.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// A figure this young is answered as it is.
const FRESH: Duration = Duration::from_secs(1);
/// **A figure past this age is waited for** ([`MOST_WAIT`]): the server rested, and another process may have come or gone.
const OLD: Duration = Duration::from_secs(5);
/// The most an asker waits for the reader's thread.
const MOST_WAIT: Duration = Duration::from_millis(20);

/// The last reading, moved by what this process did since.
#[derive(Clone, Copy, Debug)]
struct Reading {
    /// Below zero where this process took more than the reading had free (the driver takes from pieces it already holds).
    free: i128,
    at: Instant,
}

/// The reader's thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Reader {
    #[default]
    NotStarted,
    Reads,
    /// No reader opens on this machine: an old figure is the asker's own question.
    None,
}

#[derive(Debug, Default)]
struct State {
    reading: Option<Reading>,
    /// Every byte this process ever took on the card: what a reading may or may not have seen.
    taken: u128,
    reader: Reader,
    wanted: bool,
    over: bool,
}

#[derive(Debug, Default)]
struct Shared {
    state: Mutex<State>,
    /// A reading is wanted, or the card goes.
    wake: Condvar,
    /// A reading came.
    came: Condvar,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// **One reading**: what this process took while it was made is held against it, since the reading may not have seen it;
    /// what it gave back meanwhile the next reading sees.
    fn read<E>(&self, read: impl FnOnce() -> Result<u64, E>) -> Result<u64, E> {
        let before = self.state().taken;
        let free = read()?;
        let mut state = self.state();
        let grown = i128::try_from(state.taken - before).unwrap_or(i128::MAX);
        let free = i128::from(free).saturating_sub(grown);
        state.reading = Some(Reading {
            free,
            at: Instant::now(),
        });
        Ok(stated(free))
    }

    /// The reader's thread: a reading each time one is wanted, until the card goes.
    fn keep(&self, read: impl Fn() -> Option<u64>) {
        loop {
            let mut state = self.state();
            while !state.wanted && !state.over {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            if state.over {
                return;
            }
            drop(state);
            let answered = self.read(|| read().ok_or(()));
            let mut state = self.state();
            state.wanted = false;
            if answered.is_err() {
                state.reader = Reader::None;
            }
            drop(state);
            self.came.notify_all();
            if answered.is_err() {
                return;
            }
        }
    }
}

fn stated(free: i128) -> u64 {
    u64::try_from(free.max(0)).unwrap_or(u64::MAX)
}

/// **A card's free memory as the serving threads read it** (this file's head).
#[derive(Debug, Default)]
pub(super) struct FreeFigure(Arc<Shared>);

impl FreeFigure {
    /// This process took `bytes` of the card.
    pub(super) fn took(&self, bytes: usize) {
        let mut state = self.0.state();
        state.taken += bytes as u128;
        if let Some(reading) = &mut state.reading {
            reading.free -= bytes as i128;
        }
    }

    /// This process gave `bytes` back to the card.
    pub(super) fn gave(&self, bytes: usize) {
        if let Some(reading) = &mut self.0.state().reading {
            reading.free += bytes as i128;
        }
    }

    /// **The driver asked now**, for a road that must know (a load, a measurement, a map the driver refused): the answer is
    /// the figure from here on.
    ///
    /// # Errors
    /// The driver's refusal.
    pub(super) fn measured<E>(&self, ask: impl FnOnce() -> Result<u64, E>) -> Result<u64, E> {
        self.0.read(ask)
    }

    /// **The figure**, with no question to the driver once there is one: an older one than [`FRESH`] wants a reading of the
    /// thread `open` makes a reader for, and one older than [`OLD`] waits for it, at most [`MOST_WAIT`]. `ask` is the
    /// driver's own answer, for the first figure and where no reader opens.
    ///
    /// # Errors
    /// The refusal of `ask`.
    pub(super) fn answer<E, Read>(
        &self,
        open: impl FnOnce() -> Option<Read> + Send + 'static,
        ask: impl FnOnce() -> Result<u64, E>,
    ) -> Result<u64, E>
    where
        Read: Fn() -> Option<u64>,
    {
        let mut state = self.0.state();
        let Some(reading) = state.reading else {
            drop(state);
            return self.0.read(ask);
        };
        let age = reading.at.elapsed();
        if age < FRESH {
            return Ok(stated(reading.free));
        }
        if state.reader == Reader::NotStarted {
            state.reader = self.start(open);
        }
        if state.reader == Reader::Reads {
            state.wanted = true;
            self.0.wake.notify_one();
            if age >= OLD {
                (state, _) = self
                    .0
                    .came
                    .wait_timeout_while(state, MOST_WAIT, |state| {
                        state.wanted && state.reader == Reader::Reads
                    })
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }
        if state.reader == Reader::None && age >= OLD {
            drop(state);
            return self.0.read(ask);
        }
        Ok(state.reading.map_or(0, |reading| stated(reading.free)))
    }

    /// Starts the reader's thread; it opens its reader itself, since opening one asks the driver too.
    fn start<Read>(&self, open: impl FnOnce() -> Option<Read> + Send + 'static) -> Reader
    where
        Read: Fn() -> Option<u64>,
    {
        let shared = Arc::clone(&self.0);
        let started = std::thread::Builder::new()
            .name("card-free-memory".to_owned())
            .spawn(move || {
                let reader = open();
                shared.keep(|| reader.as_ref().and_then(|read| read()));
            });
        if started.is_ok() {
            Reader::Reads
        } else {
            Reader::None
        }
    }
}

impl Drop for FreeFigure {
    /// The thread ends by itself behind the question it may be asking: nobody waits for the driver here.
    fn drop(&mut self) {
        self.0.state().over = true;
        self.0.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc;

    type Answer = Result<u64, &'static str>;

    fn older(figure: &FreeFigure, by: Duration) {
        let mut state = figure.0.state();
        let reading = state.reading.as_mut().expect("a reading");
        reading.at = reading.at.checked_sub(by).expect("an earlier time");
    }

    fn never() -> Answer {
        panic!("a serving thread asked the driver")
    }

    /// **The first figure is the driver's, and the next ones are the books'**: what this process takes and gives moves them.
    #[test]
    fn the_figure_moves_with_this_process_and_asks_once() {
        let figure = FreeFigure::default();
        let no_reader = || None::<fn() -> Option<u64>>;
        assert_eq!(figure.answer(no_reader, || Answer::Ok(1_000)), Ok(1_000));
        figure.took(300);
        assert_eq!(figure.answer(no_reader, never), Ok(700));
        figure.gave(100);
        assert_eq!(figure.answer(no_reader, never), Ok(800));
        figure.took(5_000);
        assert_eq!(figure.answer(no_reader, never), Ok(0));
        figure.gave(5_000);
        assert_eq!(figure.answer(no_reader, never), Ok(800));
    }

    /// **A driver that answers for seconds holds no asker**: a figure of a second's age is answered at once, one behind a
    /// rest after [`MOST_WAIT`], and the reading counts once it comes.
    #[test]
    fn a_driver_that_stands_holds_no_asker() {
        let figure = FreeFigure::default();
        figure.measured(|| Answer::Ok(1_000)).expect("a figure");
        let (let_go, held) = mpsc::channel::<u64>();
        let held = Mutex::new(held);
        let (asks, asked) = mpsc::channel::<()>();
        older(&figure, FRESH);
        let began = Instant::now();
        let reader = move || {
            Some(move || {
                asks.send(()).ok()?;
                held.lock().ok()?.recv().ok()
            })
        };
        assert_eq!(figure.answer(reader, never), Ok(1_000));
        assert!(began.elapsed() < Duration::from_millis(500));
        asked.recv().expect("the thread asks");
        // the reading stands in the driver; the server rested meanwhile
        older(&figure, OLD);
        let began = Instant::now();
        assert_eq!(
            figure.answer(|| None::<fn() -> Option<u64>>, never),
            Ok(1_000)
        );
        assert!(began.elapsed() >= MOST_WAIT);
        assert!(began.elapsed() < Duration::from_secs(1));
        // another process took memory, and this one took 100 while the driver was asked
        figure.took(100);
        let_go.send(600).expect("the reader waits");
        let mut state = figure.0.state();
        while state.wanted {
            state = figure.0.came.wait(state).expect("a reading");
        }
        drop(state);
        assert_eq!(
            figure.answer(|| None::<fn() -> Option<u64>>, never),
            Ok(500)
        );
    }

    /// **Behind a rest the first asker sees what another process gave back**, with no question of its own.
    #[test]
    fn a_rested_server_waits_for_the_reading() {
        let figure = FreeFigure::default();
        figure.measured(|| Answer::Ok(10)).expect("a figure");
        older(&figure, OLD);
        let free = Arc::new(AtomicU64::new(9_000));
        let read = Arc::clone(&free);
        // a machine too busy to answer within the wait answers the old figure; the reading is there at a later one
        let open = move || Some(move || Some(read.load(Ordering::Relaxed)));
        let mut answer = figure.answer(open, never);
        for _ in 0..500 {
            if answer == Ok(9_000) {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
            answer = figure.answer(|| None::<fn() -> Option<u64>>, never);
        }
        assert_eq!(answer, Ok(9_000));
    }

    /// **Where no reader opens an old figure is the asker's question**, and a young one is not.
    #[test]
    fn without_a_reader_an_old_figure_is_asked_for() {
        let figure = FreeFigure::default();
        figure.measured(|| Answer::Ok(10)).expect("a figure");
        let no_reader = || None::<fn() -> Option<u64>>;
        older(&figure, OLD);
        // the thread that finds no reader is waited for, or is found gone at a later question
        let mut answer = figure.answer(no_reader, || Answer::Ok(77));
        for _ in 0..500 {
            if answer == Ok(77) {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
            answer = figure.answer(no_reader, || Answer::Ok(77));
        }
        assert_eq!(answer, Ok(77));
        assert_eq!(figure.answer(no_reader, never), Ok(77));
        assert_eq!(
            figure.measured(|| Answer::Err("the driver refuses")),
            Err("the driver refuses")
        );
    }
}
