// =============================================================================
// File: pool.rs
// Description: The threads of a tensor group's calls: one long-lived worker a rank that is handed its engine for one
//              call (a step, a prompt pass, its picks) and hands it back, so a call starts every rank without spawning
//              a thread, each worker keeps its card's context current, and the group takes the ranks' answers without
//              joining one.
// Example: let (engines, answers) = pool.run(engines, Arc::new(move |rank| rank.step(&rows, per_seat)));
// =============================================================================

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SendError, Sender, channel};
use std::thread::JoinHandle;

use crate::engine::{Engine, EngineError};

type R<T> = Result<T, EngineError>;

/// What a worker runs on its rank's engine: the call, which keeps its own answer.
type Call<E> = Box<dyn FnOnce(&mut E) + Send>;

/// The call every rank of one [`RankPool::run`] makes.
pub(super) type RankCall<T, E = Engine> = Arc<dyn Fn(&mut E) -> R<T> + Send + Sync>;

struct Job<E> {
    engine: E,
    call: Call<E>,
}

struct Worker<E> {
    jobs: Option<Sender<Box<Job<E>>>>,
    done: Receiver<E>,
    thread: Option<JoinHandle<()>>,
}

/// What one [`RankPool::run`] gives back: the engines in rank order, each rank's answer, and whether a worker was found
/// stopped (gone before the call, refusing its job, or lost with its engine), which the caller fences on.
pub(super) struct Ran<E, T> {
    pub(super) engines: Vec<E>,
    pub(super) answers: Vec<R<T>>,
    pub(super) stopped: bool,
}

/// One worker thread a rank of a group (of `E` engines: a rank's [`Engine`], a host test's own).
pub(super) struct RankPool<E = Engine> {
    workers: Vec<Worker<E>>,
}

fn work<E>(jobs: &Receiver<Box<Job<E>>>, done: &Sender<E>) {
    while let Ok(job) = jobs.recv() {
        let Job { mut engine, call } = *job;
        // a call that panicked answers nothing, which its caller reads as the panic
        let _ = catch_unwind(AssertUnwindSafe(|| call(&mut engine)));
        if done.send(engine).is_err() {
            break;
        }
    }
}

impl<E: Send + 'static> RankPool<E> {
    /// Starts `ranks` workers.
    ///
    /// # Errors
    /// The operating system refused a thread.
    pub(super) fn new(ranks: usize) -> R<Self> {
        let workers = (0..ranks)
            .map(|rank| {
                let (jobs, job_rx) = channel();
                let (done_tx, done) = channel();
                let thread = std::thread::Builder::new()
                    .name(format!("tenta-rank-{rank}"))
                    .spawn(move || work(&job_rx, &done_tx))
                    .map_err(|error| {
                        EngineError(format!("a rank worker did not start: {error}"))
                    })?;
                Ok(Worker {
                    jobs: Some(jobs),
                    done,
                    thread: Some(thread),
                })
            })
            .collect::<R<Vec<_>>>()?;
        Ok(Self { workers })
    }

    /// **`call` on every rank at once**, each engine on its own worker: the engines come back in rank order whatever
    /// the answers, a call that panicked answering that it did; a worker that is gone loses its engine and answers
    /// [`Ran::stopped`].
    pub(super) fn run<T: Send + 'static>(
        &self,
        engines: Vec<E>,
        call: &RankCall<T, E>,
    ) -> Ran<E, T> {
        if self
            .workers
            .iter()
            .any(|worker| worker.thread.as_ref().is_none_or(JoinHandle::is_finished))
        {
            let stopped = engines
                .iter()
                .map(|_| Err(EngineError("a rank worker stopped".into())))
                .collect();
            return Ran {
                engines,
                answers: stopped,
                stopped: true,
            };
        }
        let mut waiting = Vec::with_capacity(engines.len());
        for (worker, engine) in self.workers.iter().zip(engines) {
            let (answer_tx, answer) = channel();
            let call = Arc::clone(call);
            let job = Box::new(Job {
                engine,
                call: Box::new(move |engine: &mut E| {
                    let _ = answer_tx.send(call(engine));
                }),
            });
            waiting.push(match worker.jobs.as_ref().map(|jobs| jobs.send(job)) {
                Some(Ok(())) => (None, answer),
                Some(Err(SendError(job))) => (Some(job.engine), answer),
                None => (None, answer),
            });
        }
        let mut back = Vec::with_capacity(waiting.len());
        let mut answers = Vec::with_capacity(waiting.len());
        let mut stopped = false;
        for (worker, (unsent, answer)) in self.workers.iter().zip(waiting) {
            if let Some(engine) = unsent {
                back.push(engine);
                answers.push(Err(EngineError("a rank worker stopped".into())));
                stopped = true;
            } else if let Ok(engine) = worker.done.recv() {
                back.push(engine);
                answers.push(
                    answer
                        .try_recv()
                        .unwrap_or_else(|_| Err(EngineError("a rank's call panicked".into()))),
                );
            } else {
                answers.push(Err(EngineError("a rank worker stopped".into())));
                stopped = true;
            }
        }
        Ran {
            engines: back,
            answers,
            stopped,
        }
    }
}

impl<E> Drop for RankPool<E> {
    fn drop(&mut self) {
        for worker in &mut self.workers {
            worker.jobs = None;
        }
        for worker in &mut self.workers {
            if let Some(thread) = worker.thread.take() {
                let _ = thread.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every call of a rank runs on that rank's one worker, the answers come back in rank order, and a call that
    /// panics is answered as one while its worker goes on**: four ranks of host "engines" (a rank number and a count of
    /// the calls it took) take three calls; each rank answers from one thread at every call, four threads in all, none
    /// of them the caller's; the second call panics on rank 2, which answers that it panicked while the other ranks
    /// answer, and every engine comes back, rank 2's included, and takes the third call. **Mutation.** Let a panic end
    /// its worker (no `catch_unwind`), or collect the answers in another order than the workers': this fails.
    #[test]
    fn a_ranks_calls_run_on_its_one_worker_and_a_panic_is_answered() {
        let pool: RankPool<(usize, usize)> = RankPool::new(4).expect("workers");
        let mut engines: Vec<(usize, usize)> = (0..4).map(|rank| (rank, 0)).collect();
        let mut threads = vec![Vec::new(); 4];
        for call in 0..3 {
            let answer: RankCall<(usize, std::thread::ThreadId), (usize, usize)> =
                Arc::new(move |engine: &mut (usize, usize)| {
                    engine.1 += 1;
                    if call == 1 && engine.0 == 2 {
                        panic!("rank 2 panics");
                    }
                    Ok((engine.0, std::thread::current().id()))
                });
            let ran = pool.run(std::mem::take(&mut engines), &answer);
            assert_eq!(
                ran.engines.len(),
                4,
                "every engine comes back at call {call}"
            );
            assert!(!ran.stopped, "no worker stopped at call {call}");
            engines = ran.engines;
            for (rank, answer) in ran.answers.into_iter().enumerate() {
                if call == 1 && rank == 2 {
                    assert_eq!(
                        answer.map(drop).map_err(|error| error.0),
                        Err("a rank's call panicked".to_string())
                    );
                    continue;
                }
                let (answered, thread) = answer.expect("an answer");
                assert_eq!(answered, rank, "the answers in rank order");
                threads[rank].push(thread);
            }
        }
        let caller = std::thread::current().id();
        for (rank, seen) in threads.iter().enumerate() {
            assert!(
                seen.windows(2).all(|pair| pair[0] == pair[1]),
                "rank {rank} on one worker: {seen:?}"
            );
            assert_ne!(seen[0], caller, "rank {rank} on a worker");
        }
        let distinct: std::collections::BTreeSet<String> = threads
            .iter()
            .map(|seen| format!("{:?}", seen[0]))
            .collect();
        assert_eq!(distinct.len(), 4, "one worker a rank");
        assert_eq!(
            engines,
            [(0, 3), (1, 3), (2, 3), (3, 3)],
            "every rank took every call, the one that panicked included"
        );
    }

    /// A payload whose drop panics: a call that panics with it ends its worker past `catch_unwind`.
    struct Bomb;

    impl Drop for Bomb {
        fn drop(&mut self) {
            panic!("the payload's drop panics");
        }
    }

    /// **A worker that dies with its engine is answered as stopped**: of two ranks, rank 1's call panics with a payload
    /// whose drop panics, so its worker ends and its engine is lost; the call gives back rank 0's engine and answer and
    /// says a worker stopped, and rank 1 answers that its worker stopped. **Mutation.** Leave [`Ran::stopped`] unset where
    /// a worker's engine never comes back: this fails.
    #[test]
    fn a_worker_that_dies_with_its_engine_is_answered_as_stopped() {
        let pool: RankPool<usize> = RankPool::new(2).expect("workers");
        let call: RankCall<usize, usize> = Arc::new(|engine: &mut usize| {
            if *engine == 1 {
                std::panic::panic_any(Bomb);
            }
            Ok(*engine)
        });
        let ran = pool.run(vec![0, 1], &call);
        assert!(ran.stopped, "a worker stopped");
        assert_eq!(ran.engines, [0], "rank 1's engine is lost with its worker");
        let answers: Vec<Result<usize, String>> = ran
            .answers
            .into_iter()
            .map(|answer| answer.map_err(|error| error.0))
            .collect();
        assert_eq!(answers, [Ok(0), Err("a rank worker stopped".to_string())]);
    }
}
