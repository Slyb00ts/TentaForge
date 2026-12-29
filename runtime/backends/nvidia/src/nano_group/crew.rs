// =============================================================================
// File: crew.rs
// Description: A thread for every card of a Nano tensor group, and the steps by which they wait for each other's queues.
// Example: let (ranks, ran) = crew.run(ranks, move |rank, own, steps| own.walk(rank, &pass, steps));
// =============================================================================

//! The driver takes some microseconds for whatever is queued, and a wide pass queues thousands of launches, copies, marks and
//! waits. So every card has a thread of its own that queues for it. The threads live as long as the group.
//!
//! **A wait names the last record of an event at the time of the call.** So a thread queues a wait for another card's event only
//! once that card's thread says that it has recorded it ([`Steps`]).
//!
//! **A thread that fails stops the others.** Whoever waits for its steps returns, and nobody waits on a card for an event that has
//! no record, so the cards come to rest.

use crate::engine::EngineError;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long a thread asks again and again for another one's step before it rests between two looks.
const ASKING: Duration = Duration::from_micros(200);
const RESTING: Duration = Duration::from_micros(20);

/// A thread's number of steps, on a cache line of its own.
#[repr(align(128))]
struct Step(AtomicUsize);

/// How far every thread has come in a piece of work, in steps that only grow.
pub(super) struct Steps {
    done: Vec<Step>,
    stopped: AtomicBool,
    /// Why the first thread stopped.
    cause: Mutex<Option<EngineError>>,
}

impl Steps {
    fn new(threads: usize) -> Self {
        Self {
            done: (0..threads).map(|_| Step(AtomicUsize::new(0))).collect(),
            stopped: AtomicBool::new(false),
            cause: Mutex::new(None),
        }
    }

    /// Say that a thread is done with everything up to `step`, which is not zero.
    pub fn end(&self, thread: usize, step: usize) {
        self.done[thread].0.store(step, Ordering::Release);
    }

    /// Wait until a thread is done with everything up to `step`.
    ///
    /// # Errors
    /// A thread that stopped.
    pub fn wait(&self, thread: usize, step: usize) -> Result<(), EngineError> {
        let done = &self.done[thread].0;
        let mut began = None;
        while done.load(Ordering::Acquire) < step {
            if self.stopped.load(Ordering::Acquire) {
                return Err("another card of a Nano group stopped".into());
            }
            if began.get_or_insert_with(Instant::now).elapsed() < ASKING {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(RESTING);
            }
        }
        Ok(())
    }

    /// Wait until every thread is done with everything up to `step`.
    ///
    /// # Errors
    /// A thread that stopped.
    pub fn all(&self, step: usize) -> Result<(), EngineError> {
        (0..self.done.len()).try_for_each(|thread| self.wait(thread, step))
    }

    fn stop(&self, cause: EngineError) {
        let mut first = self.cause.lock().unwrap_or_else(PoisonError::into_inner);
        first.get_or_insert(cause);
        self.stopped.store(true, Ordering::Release);
    }
}

type Work<T, O> = Arc<dyn Fn(usize, &mut T, &Steps) -> Result<O, EngineError> + Send + Sync>;

/// A piece of work for a thread: what it works with, the work and everybody's steps.
type Asked<T, O> = (T, Work<T, O>, Arc<Steps>);

struct Hand<T, O> {
    asked: Option<Sender<Asked<T, O>>>,
    done: Receiver<(T, Option<O>)>,
    thread: Option<JoinHandle<()>>,
}

/// Threads that each work with a `T` of their own and leave an `O`.
pub(super) struct QueueCrew<T, O>(Vec<Hand<T, O>>);

impl<T: Send + 'static, O: Send + 'static> QueueCrew<T, O> {
    /// # Errors
    /// A system without another thread.
    pub(super) fn new(threads: usize) -> Result<Self, EngineError> {
        let hand = |index: usize| {
            let (asked, work) = channel::<Asked<T, O>>();
            let (answer, done) = channel();
            let run = move || {
                while let Ok((mut own, work, steps)) = work.recv() {
                    let ran = catch_unwind(AssertUnwindSafe(|| work(index, &mut own, &steps)));
                    let ran = match ran {
                        Ok(Ok(ran)) => Some(ran),
                        Ok(Err(cause)) => {
                            steps.stop(cause);
                            None
                        }
                        Err(_) => {
                            steps.stop("a lost thread of a Nano group".into());
                            None
                        }
                    };
                    // whoever asked has everything back before it goes on
                    drop((work, steps));
                    if answer.send((own, ran)).is_err() {
                        break;
                    }
                }
            };
            let thread = std::thread::Builder::new().name(format!("nano-card-{index}"));
            let thread = thread.spawn(run).map_err(|e| EngineError(e.to_string()))?;
            Ok(Hand {
                asked: Some(asked),
                done,
                thread: Some(thread),
            })
        };
        (0..threads).map(hand).collect::<Result<_, _>>().map(Self)
    }

    /// Let every thread do `work` with its own of `all`, and give those back behind the last one. The answer is what each left, or
    /// why the first one stopped.
    pub(super) fn run(
        &self,
        all: Vec<T>,
        work: impl Fn(usize, &mut T, &Steps) -> Result<O, EngineError> + Send + Sync + 'static,
    ) -> (Vec<T>, Result<Vec<O>, EngineError>) {
        let steps = Arc::new(Steps::new(self.0.len()));
        let work: Work<T, O> = Arc::new(work);
        let lost = || EngineError::from("a lost thread of a Nano group");
        if all.len() != self.0.len() {
            return (all, Err(lost()));
        }
        for (hand, own) in self.0.iter().zip(all) {
            let asked = (own, Arc::clone(&work), Arc::clone(&steps));
            let sent = hand.asked.as_ref().map(|to| to.send(asked));
            if !matches!(sent, Some(Ok(()))) {
                steps.stop(lost());
            }
        }
        drop(work);
        let (mut back, mut left) = (Vec::with_capacity(self.0.len()), Vec::new());
        for hand in &self.0 {
            match hand.done.recv() {
                Ok((own, ran)) => {
                    back.push(own);
                    left.extend(ran);
                }
                Err(_) => steps.stop(lost()),
            }
        }
        let mut cause = steps.cause.lock().unwrap_or_else(PoisonError::into_inner);
        let ran = cause.take().map_or(Ok(left), Err);
        drop(cause);
        (back, ran)
    }
}

impl<T, O> Drop for QueueCrew<T, O> {
    fn drop(&mut self) {
        for hand in &mut self.0 {
            hand.asked = None;
        }
        for hand in &mut self.0 {
            // a thread catches whatever its work throws
            let _ = hand.thread.take().map(JoinHandle::join);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The threads keep in step, whatever their number, and everybody's own comes back in order.
    #[test]
    fn threads_keep_in_step() {
        for threads in 1..=4 {
            let crew = QueueCrew::<Vec<usize>, usize>::new(threads).unwrap();
            let mut all = vec![Vec::new(); threads];
            for turn in 0..3 {
                let at = Arc::new(AtomicUsize::new(0));
                let seen = Arc::clone(&at);
                let (back, ran) = crew.run(all, move |thread, own, steps| {
                    for step in 1..=100 {
                        // nobody begins a step before all have ended the one ahead
                        let begun = seen.fetch_add(1, Ordering::AcqRel);
                        assert_eq!(begun / threads + 1, step);
                        steps.end(thread, step);
                        steps.all(step)?;
                    }
                    own.push(turn);
                    Ok(thread)
                });
                assert_eq!(ran.unwrap(), (0..threads).collect::<Vec<_>>());
                assert_eq!(at.load(Ordering::Acquire), 100 * threads);
                all = back;
            }
            assert_eq!(all, vec![vec![0, 1, 2]; threads]);
        }
    }

    /// A thread that fails or is lost in the middle stops everybody who waits for it, the answer is its own reason, everybody's own
    /// comes back, and the next piece of work runs.
    #[test]
    fn a_thread_that_fails_leaves_nobody_waiting() {
        const THREADS: usize = 4;
        let crew = QueueCrew::<usize, ()>::new(THREADS).unwrap();
        let mut all: Vec<_> = (0..THREADS).collect();
        for (bad, panics) in (0..THREADS).flat_map(|bad| [(bad, false), (bad, true)]) {
            let (back, ran) = crew.run(all, move |thread, _, steps| {
                for step in 1..=50 {
                    if thread == bad && step == 20 {
                        assert!(!panics, "a panic that the test asks for");
                        return Err("a card that refused".into());
                    }
                    steps.end(thread, step);
                    steps.all(step)?;
                }
                Ok(())
            });
            let cause = ran.unwrap_err().to_string();
            assert_eq!(cause.contains("a card that refused"), !panics, "{cause}");
            assert_eq!(cause.contains("a lost thread"), panics, "{cause}");
            assert_eq!(back, (0..THREADS).collect::<Vec<_>>());
            let (back, ran) = crew.run(back, |thread, _, steps| {
                steps.end(thread, 1);
                steps.all(1)
            });
            assert_eq!(ran.unwrap().len(), THREADS);
            all = back;
        }
    }
}
