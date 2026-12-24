// =============================================================================
// File: span_wave.rs
// Description: The hand-offs between the stages of a span by layers (group 23) and the wave that a prompt's passes run
//              over them in: a thread a stage, two hand-off slots between two stages, and the events that order them.
// Example: links.wave(&mut stages, &bytes, |stage, seam| stage.pass(seam), |stage| stage.wait())?;
// =============================================================================

//! The order is [`tenta_schedule::pipeline::wavefront`]'s: stage `s` runs pass `p` while stage `s + 1` runs pass `p - 1`,
//! each stage its passes in prompt order on its own queue, so every row has the bits of the stages run one after another.
//! An engine gives its stages, the stream that their hand-offs run on and what one pass does; this module knows no engine.

use crate::driver::{Card, DeviceBuffer, Event, Stream};
use crate::engine::{EngineError, fail};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use tenta_schedule::pipeline::{WaveCell, wavefront};

/// **The hand-off slots between two stages**: a stage writes pass `p`'s rows into the next stage's slot `p % 2` while
/// the next stage still reads pass `p - 1`'s from the other.
pub(crate) const SPAN_HANDOFF_SLOTS: usize = 2;

/// **What the host knows of a wavefront's hand-offs**: per stage, the passes whose `handed` (its stream written into the
/// next stage's inbox) and `taken` (its inbox copied out) events it has recorded, so a stage enqueues a wait on another
/// card's event only once that event stands for the pass it waits for; `failed` ends every wait.
struct Handoffs {
    state: Mutex<HandoffState>,
    moved: Condvar,
}

struct HandoffState {
    handed: Vec<usize>,
    taken: Vec<usize>,
    failed: bool,
}

impl Handoffs {
    fn new(stages: usize) -> Self {
        Self {
            state: Mutex::new(HandoffState {
                handed: vec![0; stages],
                taken: vec![0; stages],
                failed: false,
            }),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, HandoffState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits until `ready` holds; refused once another stage failed.
    fn wait(&self, ready: impl Fn(&HandoffState) -> bool) -> Result<(), EngineError> {
        self.wait_until(ready, None).map(|_| ())
    }

    /// [`Self::wait`], and `false` where `until` passed before.
    fn wait_until(
        &self,
        ready: impl Fn(&HandoffState) -> bool,
        until: Option<Instant>,
    ) -> Result<bool, EngineError> {
        let mut state = self.lock();
        loop {
            if state.failed {
                return Err(EngineError(
                    "another stage of the span refused its pass".into(),
                ));
            }
            if ready(&state) {
                return Ok(true);
            }
            state = match until.map(|until| until.checked_duration_since(Instant::now())) {
                None => self
                    .moved
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner),
                Some(None) => return Ok(false),
                Some(Some(left)) => {
                    let waited = self.moved.wait_timeout(state, left);
                    waited.unwrap_or_else(PoisonError::into_inner).0
                }
            };
        }
    }

    /// Records what `change` says and wakes every waiting stage.
    fn mark(&self, change: impl FnOnce(&mut HandoffState)) {
        change(&mut self.lock());
        self.moved.notify_all();
    }
}

/// **A wavefront stage's thread, failed unless it finished** (the review of 7ff69473f, its H1): dropped on any way out of
/// the thread that is not its stage's success (a refusal or a panic's unwinding), it marks the hand-offs failed and wakes
/// every stage waiting on them, so no stage waits for a hand-off its neighbour will never make.
struct FailsUnlessDone<'a> {
    handoffs: &'a Handoffs,
    done: bool,
}

impl Drop for FailsUnlessDone<'_> {
    fn drop(&mut self) {
        if !self.done {
            self.handoffs.mark(|state| state.failed = true);
        }
    }
}

/// **The links of a span's stages**: each stage's inbox of hand-off slots (empty on the first) and its two events a slot,
/// `handed` recorded once its rows for the next stage left it and `taken` once it copied the stage before's rows out of
/// its inbox.
pub(crate) struct SpanLinks {
    slots: usize,
    inbox: Vec<Vec<DeviceBuffer>>,
    handed: Vec<Vec<Event>>,
    taken: Vec<Vec<Event>>,
}

impl SpanLinks {
    /// **The links of `stages`**, each its card and the bytes of the widest pass it takes from the stage before, with
    /// `depth` hand-off slots between two stages.
    ///
    /// Each hand-off is one card's copy into its neighbour's memory: peer access both ways between neighbouring stages,
    /// where the cards reach each other. Elsewhere the driver stages the copy through host memory, and a stage's copy
    /// waits for the host's.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn new(stages: &[(&Arc<Card>, usize)], depth: usize) -> Result<Self, EngineError> {
        for pair in stages.windows(2) {
            let &[(a, _), (b, _)] = pair else { continue };
            if a.info().ordinal == b.info().ordinal {
                continue;
            }
            for (from, to) in [(a, b), (b, a)] {
                if let Err(error) = from.enable_peer_access(to) {
                    eprintln!(
                        "tenta-backend-nvidia span peer_access=off cause=\"{error}\" (the hand-off is staged through host memory)"
                    );
                }
            }
        }
        let (mut inbox, mut handed, mut taken) = (Vec::new(), Vec::new(), Vec::new());
        for (index, &(card, bytes)) in stages.iter().enumerate() {
            let slots = if index == 0 { 0 } else { depth };
            inbox.push(
                (0..slots)
                    .map(|_| crate::engine::zeros(card, bytes))
                    .collect::<Result<Vec<_>, _>>()?,
            );
            let events = || {
                (0..depth)
                    .map(|_| card.create_event().map_err(fail))
                    .collect::<Result<Vec<_>, _>>()
            };
            handed.push(events()?);
            taken.push(events()?);
        }
        Ok(Self {
            slots: depth,
            inbox,
            handed,
            taken,
        })
    }

    /// The bytes of a stage's inbox.
    pub(crate) fn inbox_bytes(&self, stage: usize) -> u64 {
        let slots = self.inbox.get(stage).into_iter().flatten();
        slots.map(|slot| slot.len() as u64).sum()
    }

    /// **Consecutive passes overlapped across the stages**, each stage enqueued by a thread of its own: a pass is thousands
    /// of launches, and the driver's queue holds fewer, so one host thread enqueueing every stage would wait at each
    /// stage's launches for that stage's card and run the stages one after the other. `bytes` holds what each pass hands
    /// from a stage to the next. `run` runs one pass of one stage: it writes the pass's own inputs (a host write waits for
    /// its own card, so for its pass before), takes the stage before's rows ([`WaveSeam::take`]), queues its layers and hands
    /// its rows on ([`WaveSeam::hand`]). `finish` waits for a stage's card after its last pass.
    ///
    /// # Errors
    /// The first refusal of a stage, or a thread that did not start.
    pub(crate) fn wave<S: Send>(
        &self,
        stages: &mut [S],
        bytes: &[usize],
        run: impl Fn(&mut S, &WaveSeam<'_>) -> Result<(), EngineError> + Sync,
        finish: impl Fn(&mut S) -> Result<(), EngineError> + Sync,
    ) -> Result<(), EngineError> {
        let count = stages.len();
        // the shared order: each thread below walks its own stage's cells, in the order's pass order
        let cells = wavefront(bytes.len(), count, self.slots)
            .map_err(|error| EngineError(error.to_string()))?;
        let handoffs = Handoffs::new(count);
        let (handoffs, cells, run, finish) = (&handoffs, &cells, &run, &finish);
        let answers: Vec<Result<(), EngineError>> = std::thread::scope(|scope| {
            // a thread the system refuses to start fails the hand-offs before any other stage waits on it for good
            let threads: Vec<_> = stages
                .iter_mut()
                .enumerate()
                .map(|(index, stage)| {
                    let spawned = std::thread::Builder::new()
                        .name(format!("span-stage-{index}"))
                        .spawn_scoped(scope, move || {
                            let mut guard = FailsUnlessDone {
                                handoffs,
                                done: false,
                            };
                            let mut own = cells.iter().filter(|cell| cell.stage == index);
                            let answer = own
                                .try_for_each(|&cell| {
                                    let seam = WaveSeam {
                                        links: self,
                                        handoffs,
                                        cell,
                                        last: index + 1 == count,
                                        bytes: bytes[cell.pass],
                                    };
                                    run(stage, &seam)
                                })
                                .and_then(|()| finish(stage));
                            guard.done = answer.is_ok();
                            answer
                        });
                    spawned.map_err(|error| {
                        handoffs.mark(|state| state.failed = true);
                        EngineError(format!("a span stage's thread did not start: {error}"))
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| {
                    thread?.join().unwrap_or_else(|_| {
                        Err(EngineError("a span stage's thread panicked".into()))
                    })
                })
                .collect()
        });
        // every stage waited for its card (or failed); the first refusal answers, a stage that only saw another fail
        // answers that one's
        answers.into_iter().collect()
    }
}

/// **The links of stages that take their passes from queues** ([`crate::span_queue`]): the passes are numbered over the life
/// of the span, so the hand-offs of one call go on in the next.
pub(crate) struct SpanLane {
    links: SpanLinks,
    handoffs: Handoffs,
}

impl SpanLane {
    /// [`SpanLinks::new`].
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn new(stages: &[(&Arc<Card>, usize)], depth: usize) -> Result<Self, EngineError> {
        Ok(Self {
            links: SpanLinks::new(stages, depth)?,
            handoffs: Handoffs::new(stages.len()),
        })
    }

    /// Pass `pass` of a stage, which hands `bytes` on.
    pub(crate) fn seam(&self, stage: usize, pass: usize, bytes: usize) -> WaveSeam<'_> {
        let stages = self.links.inbox.len();
        WaveSeam {
            links: &self.links,
            handoffs: &self.handoffs,
            cell: WaveCell::of(stage, pass, stages, self.links.slots),
            last: stage + 1 == stages,
            bytes,
        }
    }

    /// The passes that a stage has queued to their end, the last one among them ([`WaveSeam::leave`]).
    pub(crate) fn ended(&self, stage: usize) -> usize {
        self.handoffs.lock().handed[stage]
    }

    /// Wait until the last stage has queued the end of pass `pass`.
    ///
    /// # Errors
    /// Another stage's failure.
    pub(crate) fn left(&self, pass: usize) -> Result<(), EngineError> {
        let last = self.links.inbox.len() - 1;
        self.handoffs.wait(|state| state.handed[last] > pass)
    }

    /// Whether the rows that the stage before hands on for pass `pass` lie on the stage's card. The first stage waits for none.
    ///
    /// # Errors
    /// Another stage's failure or a driver refusal.
    pub(crate) fn arrived(&self, stage: usize, pass: usize) -> Result<bool, EngineError> {
        let cell = WaveCell::of(stage, pass, self.links.inbox.len(), self.links.slots);
        let Some((before, _)) = cell.after else {
            return Ok(true);
        };
        let handed = |state: &HandoffState| state.handed[before] > pass;
        if !self.handoffs.wait_until(handed, Some(Instant::now()))? {
            return Ok(false);
        }
        let handed = &self.links.handed[before][cell.slot];
        handed.wait_within(Duration::ZERO).map_err(fail)
    }

    /// Whether a stage may run pass `pass` without a wait for another stage's thread: the stage before has handed it on, and
    /// the next stage has taken what lies in its slot. It waits for both, until `until` at the longest.
    ///
    /// # Errors
    /// Another stage's failure.
    pub(crate) fn ready(
        &self,
        stage: usize,
        pass: usize,
        until: Option<Instant>,
    ) -> Result<bool, EngineError> {
        let cell = WaveCell::of(stage, pass, self.links.inbox.len(), self.links.slots);
        let ready = |state: &HandoffState| {
            let handed = cell
                .after
                .is_none_or(|(before, pass)| state.handed[before] > pass);
            let free = cell
                .slot_free
                .is_none_or(|(next, pass)| state.taken[next] > pass);
            handed && free
        };
        self.handoffs.wait_until(ready, until)
    }

    /// A stage leaves pass `pass` out. What lies in a slot for it is never read.
    pub(crate) fn skip(&self, stage: usize, pass: usize) {
        self.handoffs.mark(|state| {
            state.taken[stage] = pass + 1;
            state.handed[stage] = pass + 1;
        });
    }

    /// End every wait on this lane for good.
    pub(crate) fn fail(&self) {
        self.handoffs.mark(|state| state.failed = true);
    }
}

/// **One stage's pass of a wave**: which it is, and its two hand-offs. A wait on another card's event is enqueued only once
/// the host knows that event recorded for this pass ([`Handoffs`]).
pub(crate) struct WaveSeam<'a> {
    links: &'a SpanLinks,
    handoffs: &'a Handoffs,
    cell: WaveCell,
    last: bool,
    bytes: usize,
}

impl WaveSeam<'_> {
    pub(crate) fn pass(&self) -> usize {
        self.cell.pass
    }

    /// Whether the stage is the span's last.
    pub(crate) fn last(&self) -> bool {
        self.last
    }

    /// Say that the last stage has queued everything of its pass, for [`SpanLane::ended`].
    pub(crate) fn leave(&self) {
        let WaveCell { stage, pass, .. } = self.cell;
        self.handoffs.mark(|state| state.handed[stage] = pass + 1);
    }

    /// Queue the copy of the stage before's rows out of the inbox. The first stage has none.
    ///
    /// # Errors
    /// Another stage's failure or a driver refusal.
    pub(crate) fn take(&self, into: &DeviceBuffer, stream: &Stream) -> Result<(), EngineError> {
        let WaveCell {
            stage, pass, slot, ..
        } = self.cell;
        let Some((before, _)) = self.cell.after else {
            return Ok(());
        };
        self.handoffs.wait(|state| state.handed[before] > pass)?;
        stream
            .wait_peer_event(&self.links.handed[before][slot])
            .map_err(fail)?;
        into.copy_from_async(&self.links.inbox[stage][slot], self.bytes, stream)
            .map_err(fail)?;
        self.links.taken[stage][slot]
            .record(Some(stream))
            .map_err(fail)?;
        self.handoffs.mark(|state| state.taken[stage] = pass + 1);
        Ok(())
    }

    /// Wait until the next stage took the slot that this pass writes, and queue the copy into it. The last stage hands
    /// nothing on.
    ///
    /// # Errors
    /// Another stage's failure or a driver refusal.
    pub(crate) fn hand(&self, from: &DeviceBuffer, stream: &Stream) -> Result<(), EngineError> {
        let WaveCell {
            stage, pass, slot, ..
        } = self.cell;
        if self.last {
            return Ok(());
        }
        if let Some((next, freed)) = self.cell.slot_free {
            self.handoffs.wait(|state| state.taken[next] > freed)?;
            stream
                .wait_peer_event(&self.links.taken[next][slot])
                .map_err(fail)?;
        }
        self.links.inbox[stage + 1][slot]
            .copy_from_async(from, self.bytes, stream)
            .map_err(fail)?;
        self.links.handed[stage][slot]
            .record(Some(stream))
            .map_err(fail)?;
        self.handoffs.mark(|state| state.handed[stage] = pass + 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{FailsUnlessDone, Handoffs, Instant};

    /// **A stage's thread that panics ends every wait on its hand-offs** (the review of 7ff69473f, its H1): stage 0 waits for
    /// stage 1 to take a slot; stage 1 panics before it takes it. The wait answers a refusal instead of blocking for good,
    /// and so does a wait begun after the panic.
    ///
    /// **Mutation caught:** the guard not marking the hand-offs failed on its drop (this test then hangs).
    #[test]
    fn a_panicking_stage_ends_its_neighbours_wait() {
        let handoffs = Handoffs::new(2);
        let waited = std::thread::scope(|scope| {
            let waiter = scope.spawn(|| handoffs.wait(|state| state.taken[1] > 0));
            let panicking = scope.spawn(|| {
                let _guard = FailsUnlessDone {
                    handoffs: &handoffs,
                    done: false,
                };
                std::thread::sleep(std::time::Duration::from_millis(20));
                panic!("a stage's launch panicked");
            });
            assert!(panicking.join().is_err(), "the stage panicked");
            waiter.join().expect("the waiter returns")
        });
        assert!(waited.is_err(), "the wait is refused");
        assert!(handoffs.wait(|_| false).is_err(), "a later wait too");
    }

    /// **A stage that finished fails nothing**: its guard, marked done, leaves its neighbours' waits standing.
    #[test]
    fn a_finished_stage_fails_nothing() {
        let handoffs = Handoffs::new(2);
        {
            let mut guard = FailsUnlessDone {
                handoffs: &handoffs,
                done: false,
            };
            guard.done = true;
        }
        handoffs.mark(|state| state.taken[1] = 1);
        assert!(handoffs.wait(|state| state.taken[1] > 0).is_ok());
        let soon = Some(Instant::now() + std::time::Duration::from_millis(5));
        assert_eq!(
            handoffs.wait_until(|state| state.taken[1] > 0, soon),
            Ok(true)
        );
        assert_eq!(
            handoffs.wait_until(|state| state.taken[1] > 1, soon),
            Ok(false)
        );
    }
}
