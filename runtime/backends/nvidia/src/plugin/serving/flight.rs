// =============================================================================
// File: flight.rs
// Description: ABI 36 group 35 `AsyncStep` on a served NVIDIA model (ADR-0064): the one decode step a model's engine
//              leaves on the card between `enqueue_step_rows` and `collect_step`, the rules around it (admission and
//              pool blocks at enqueue, seat effects at collect, any other word on the model completes it first) and its
//              rows, bit for bit what `decode_rows` answers. The step's book is the shared runtime's `FlightSlot`
//              (ADR-0069 step 5); what the card holds of the pass is NVIDIA's.
// Example: served.enqueue_rows((executable, 7), &steps)?; served.collect_flight((executable, 7), &mut rows, &mut marks)?;
// =============================================================================

//! **What is in flight, and what owns what.**
//!
//! - **The engine** owns the pass on the card: the launches and the copy of the rows' logits into its page-locked
//!   buffer are queued on its stream behind an event ([`crate::engine::CardStepFlight`]). Nothing else is queued on that
//!   engine before the pass is completed: every word that reaches the model first calls
//!   [`ServedModel::settle_flight`] (the model's cell does it before it hands the model to a word,
//!   `models::ServedCell::with`), except the observation words, `poll_step` and `collect_step`.
//! - **The model** owns the ticket's step in the shared [`FlightSlot`]: the steps and seats of the ticket, and the pass
//!   while it is NVIDIA's ([`NvidiaPass`]: on the card, or the rows of a step an engine that cannot defer ran at
//!   enqueue), then its staged rows, or the refusal of a pass that failed. A seat's held positions and occupancy move
//!   only at collect (an engine that cannot defer runs the step at enqueue and moves them there); the pool's blocks were
//!   mapped at enqueue, so two seats enqueued together never count the same free block.
//! - **No lock is held across the device work**: the enqueue returns with the model's lock released; `poll_step` asks
//!   the event without waiting; `collect_step` waits as a step word does.

use super::{ServedModel, StepEngine, engine_failed};
use crate::engine::{CardStepFlight, EngineError};
use crate::plugin::async_step::NvidiaTickets;
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use std::io;
use std::time::{Duration, Instant};
use tenta_device::plugin::repr::BatchedStepRepr;
use tenta_pool_runtime::tickets::{FlightSlot, StepPoll, TicketKey};

/// **What a model holds of its live step until the step is collected or completed into staging.**
pub(crate) enum NvidiaPass {
    /// On the card, and when the enqueue began (the occupancy where the card answers no device time).
    Card {
        flight: CardStepFlight,
        started: Instant,
    },
    /// Run at enqueue by an engine that cannot defer a step, the seats already moved: its rows, flat.
    Applied(Vec<f32>),
}

/// **A model's one step in flight** (the shared slot over NVIDIA's pass and refusals).
pub(crate) type NvidiaFlightSlot = FlightSlot<NvidiaPass, NvidiaTickets>;

/// An engine's error as the shared slot carries it (its words kept, so [`engine_failed`] reads the same prefixes).
pub(super) fn into_io(error: EngineError) -> io::Error {
    io::Error::other(error.0)
}

/// The engine's error back from the shared slot.
pub(super) fn from_io(error: &io::Error) -> EngineError {
    EngineError(error.to_string())
}

/// The card's device time, in the shared slot's unit.
pub(super) fn device_time(nanos: u128) -> Duration {
    Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
}

/// **A poll the card could not answer**: the ticket's status is a lost device, as NVIDIA's poll always answered it (the
/// refusal itself never crosses: a poll answers a status).
pub(super) const fn poll_fault(_error: &io::Error) -> NvidiaRefusal {
    NvidiaRefusal::Driver {
        call: "engine-poll",
        code: -1,
    }
}

#[cfg(test)]
thread_local! {
    /// Each spill-job settle on this thread, `true` where it spilled and filled ahead of need (the host tests read it,
    /// a retired model's too).
    pub(crate) static SETTLED_AHEAD: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl<E: StepEngine> ServedModel<E> {
    /// Whether this model's own live ticket is `key`.
    pub(crate) fn is_flight(&self, key: TicketKey) -> bool {
        self.flight.seats_of(key).is_some()
    }

    /// **Whether this model's plain step is still on the card** (not completed into its staging, nor run at enqueue):
    /// what a held-back compaction waits for.
    pub(super) fn plain_step_on_card(&self) -> bool {
        matches!(self.flight.device_pass(), Some(NvidiaPass::Card { .. }))
    }

    /// **`enqueue_step_rows`**: the admission `step_rows` makes, the pool's blocks mapped, and the pass left on the card
    /// where the engine can leave it; an engine that cannot (a tensor group, a drafter, a model with a tower) runs the
    /// word here and keeps its rows for the collect. Every refusal has no effect; a pass that fails after it was
    /// accepted is the ticket's failure.
    ///
    /// # Errors
    /// `BUSY` while this model holds a ticket (one set of scratch), what `step_rows` refuses, or, on an engine that
    /// runs the step here, what the step itself refuses.
    pub(crate) fn enqueue_rows(
        &mut self,
        key: TicketKey,
        steps: &[BatchedStepRepr],
    ) -> NvidiaResult<()> {
        if self.flight.is_live() || self.chained.is_live() {
            return Err(NvidiaRefusal::StepInFlight(
                tenta_pool_runtime::tickets::STEP_IN_FLIGHT,
            ));
        }
        self.admit_batch_count(steps, steps.len())?;
        self.settle_before_enqueue();
        let started = Instant::now();
        let vocabulary = self.vocabulary;
        if !self.can_defer() || steps.len() > self.pass_rows {
            let mut flat = vec![0.0_f32; steps.len().saturating_mul(vocabulary)];
            let mut marks = vec![0_u8; steps.len()];
            {
                let mut rows: Vec<&mut [f32]> = flat.chunks_exact_mut(vocabulary).collect();
                self.decode_rows(steps, &mut marks, &mut rows)?;
            }
            let ran = steps
                .iter()
                .map(|step| (step.slot, step.token, step.position))
                .collect();
            let seats = steps.iter().map(|step| step.slot as usize).collect();
            self.flight
                .start(key, ran, seats, vocabulary, Ok(NvidiaPass::Applied(flat)));
            return Ok(());
        }
        let (rows, reaches) = self.admit_decode(steps)?;
        let seats: Vec<usize> = reaches.iter().map(|&(seat, _)| seat).collect();
        let submitted = self.run(&seats, |served| {
            for &(seat, reach) in &reaches {
                served.prepare(seat, reach, reach == 1)?;
            }
            let marks = served
                .seats
                .take_marks(reaches.iter().map(|&(seat, reach)| {
                    (
                        seat,
                        tenta_pool_runtime::next_pass_first(reach - 1, 1, false),
                    )
                }));
            served
                .engine
                .step_submit(&rows)
                .map(|flight| (flight, marks))
                .map_err(engine_failed("engine-step"))
        });
        // the pass's marks wait for its collect (none for a refused pass, which commits nothing)
        let submitted = submitted.map(|(flight, marks)| {
            self.flight_marks = marks;
            flight
        });
        // each step's position is the one it writes (its seat reaches one past it); a refused pass leaves the seats
        // recorded as holding nothing (`run`) and the ticket answers the refusal
        let written = rows
            .iter()
            .map(|row| (row.slot, row.token, u64::from(row.position)))
            .collect();
        self.flight.start(
            key,
            written,
            seats,
            vocabulary,
            submitted.map(|flight| NvidiaPass::Card { flight, started }),
        );
        Ok(())
    }

    /// **Completes a step left on the card** into the model's staging, so the engine is free for the word that needs it.
    /// The seats do not move (that is the collect's); a pass that fails is the ticket's failure. A step run at enqueue
    /// stays as it is. **The settle of every word that reaches the engine** (AMD's `settle_in_flight`): its spill jobs
    /// settle ahead of need where [`Self::settles_ahead`]; a word that only reads, a model being retired and an
    /// abandoned ticket settle by [`Self::settle_flight_for_a_read`].
    pub(crate) fn settle_flight(&mut self) {
        self.settle_flight_with(self.settles_ahead());
    }

    /// [`Self::settle_flight`] **without spilling or filling ahead of need** (`SeatPool::settle`'s rule for a word that
    /// only reads): the pure reads of `models::word_settle`, the retire (no job enqueued before an engine is dropped) and
    /// an abandoned ticket.
    pub(crate) fn settle_flight_for_a_read(&mut self) {
        self.settle_flight_with(false);
    }

    fn settle_flight_with(&mut self, ahead: bool) {
        self.settle_chained();
        if self.plain_step_on_card() {
            let engine = &mut self.engine;
            self.flight.settle(
                |pass, rows| settle_pass(engine, pass, rows),
                |error| engine_failed("engine-logits")(from_io(error)),
            );
        }
        // the windows of prompts written go back first, so the fill-back takes their room in this settle
        if ahead
            && !self.flight.is_live()
            && !self.chained.is_live()
            && let Err(error) = self.settle_staging_windows()
        {
            eprintln!("tenta-backend-nvidia staging_windows_kept cause=\"{error}\"");
        }
        self.settle_spill_jobs(ahead);
        if ahead {
            self.start_write_throughs_due();
        }
    }

    /// **The spill jobs that landed committed** (`SeatPool::settle`: a landed job waits for rest, so one beside a chained
    /// round is left for a later word), with the spill and the fill ahead of need where `ahead`, and the prefix handles
    /// renamed after the commits' moves. A refusal is named and the job asked again by the next word; a card whose copy
    /// queue was lost uncertainly under a job fences the model by name.
    fn settle_spill_jobs(&mut self, ahead: bool) {
        #[cfg(test)]
        SETTLED_AHEAD.with(|settled| settled.borrow_mut().push(ahead));
        if let Err(error) = tenta_pool_runtime::SeatPool::settle(self, ahead) {
            eprintln!("tenta-backend-nvidia spill_job_commit_refused cause=\"{error}\"");
            if self
                .engine
                .card_transfer()
                .is_some_and(|lender| lender.transfer.uncertain())
            {
                let _ = tenta_pool_runtime::transfer::TransferModel::fence(
                    self,
                    format!("a copy queue lost under a spill job: {error}"),
                );
            }
        }
        self.rename_spilled_blocks();
    }

    /// **The settle an enqueue word runs before it enqueues** (groups 35 and 41, as AMD's `settle_in_flight` at every
    /// word that reaches the engine): [`Self::settle_flight`] where no plain step, chained round or verify
    /// waiting for its commit is live on the model; with one live it settles nothing (that ticket's collect settles), and
    /// it never waits for or completes a step to make it so. On the served road the host collects a plain step before
    /// the next word, so a plain enqueue always settles; a chained round enqueued behind a live one does not.
    pub(crate) fn settle_before_enqueue(&mut self) {
        if self.flight.is_live() || self.chained.is_live() || !self.pending.is_empty() {
            return;
        }
        self.settle_flight();
    }

    /// **Whether a word's settle spills and fills ahead of need** (`SeatPool::settle`'s `ahead`: the
    /// watermark's spill ahead, the fill-back, the sink ahead): on every pool with a store, a host store or the disk tier
    /// itself (one depth, the GB10), where a promised seat's stored blocks come back to the card only by the fill-back (a
    /// decode over a host store otherwise reads them over the link at every step). A word that only reads never settles
    /// ahead.
    pub(crate) fn settles_ahead(&self) -> bool {
        self.seats.store_slots() > 0
    }

    /// **What `poll_step` answers** of `key`'s ticket, without waiting; `None` when it is not this model's.
    pub(crate) fn poll_flight(&self, key: TicketKey) -> Option<StepPoll> {
        if let Some(polled) = self.poll_chained(key) {
            return Some(polled);
        }
        let engine = &self.engine;
        self.flight.poll(
            key,
            |pass| match pass {
                NvidiaPass::Card { flight, .. } => engine.step_done(flight).map_err(into_io),
                NvidiaPass::Applied(_) => Ok(true),
            },
            poll_fault,
        )
    }

    /// **`collect_step`**: waits for the pass, writes its rows and presence bytes as `step_rows` does, moves the seats and
    /// retires the ticket. Destinations of the wrong shape are refused and leave the ticket live.
    ///
    /// # Errors
    /// An unknown ticket or destinations that are not the step's (`INVALID`, the ticket live), or the refusal the
    /// synchronous word would have answered, with the seats recorded as holding nothing.
    pub(crate) fn collect_flight(
        &mut self,
        key: TicketKey,
        destinations: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> NvidiaResult<u64> {
        let seats = self.flight.seats_of(key);
        // a step run at enqueue moved its seats there
        let applied =
            seats.is_some() && matches!(self.flight.device_pass(), Some(NvidiaPass::Applied(_)));
        let engine = &mut self.engine;
        let collected = self.flight.collect(
            key,
            destinations,
            presence,
            |pass, rows| match pass {
                NvidiaPass::Card { flight, started } => {
                    engine.step_collect(&flight, rows).map_err(into_io)?;
                    Ok(flight
                        .device_nanos()
                        .map_or_else(|| started.elapsed(), device_time))
                }
                NvidiaPass::Applied(flat) => {
                    copy_rows(&flat, rows);
                    Ok(Duration::ZERO)
                }
            },
            |error| engine_failed("engine-logits")(from_io(error)),
        );
        match collected {
            Ok(collected) => {
                let steps = collected.steps.len();
                if !applied {
                    let share = collected.elapsed.as_nanos() / steps as u128;
                    for (&(_, _, position), &seat) in collected.steps.iter().zip(&collected.seats) {
                        self.seats.set_held(seat, reach_of(position));
                        self.seats.set_occupancy(seat, share);
                    }
                    let marks = std::mem::take(&mut self.flight_marks);
                    self.commit_ring_marks(marks);
                }
                Ok(steps as u64)
            }
            Err(refusal) => {
                // a refusal that retired the ticket is the pass's: its seats are left holding nothing, and its marks go
                if !self.flight.is_live() {
                    self.flight_marks.clear();
                    if let Some(seats) = seats {
                        self.forget_seats(&seats);
                    }
                }
                Err(refusal)
            }
        }
    }

    /// Records the named seats as holding nothing, as a failed step leaves them (their next step starts at zero).
    fn forget_seats(&mut self, seats: &[usize]) {
        for &seat in seats {
            self.seats.set_held(seat, 0);
            self.reset_images(seat);
        }
    }

    /// **Drops `key`'s ticket** (its executable was unloaded): the pass is waited for and its answer forgotten. A pass
    /// that was never collected leaves its seats unknown, so their next step starts at zero.
    pub(crate) fn abandon_flight(&mut self, key: TicketKey) {
        self.abandon_chained(key);
        let Some(seats) = self.flight.seats_of(key) else {
            return;
        };
        // a step that was never collected leaves its seats unknown (one that ran at enqueue moved them there)
        let applied = matches!(self.flight.device_pass(), Some(NvidiaPass::Applied(_)));
        self.settle_flight_for_a_read();
        let engine = &mut self.engine;
        self.flight
            .abandon(key, |pass, rows| settle_pass(engine, pass, rows));
        // a pass never collected commits nothing: its seats start again at zero
        self.flight_marks.clear();
        if !applied {
            self.forget_seats(&seats);
        }
    }

    /// Whether a step could be left on the card now: an engine of one card with no drafter, and no tower attached whose
    /// rows turn the positions of the steps behind them.
    pub(crate) fn can_defer(&self) -> bool {
        self.engine.defers_steps() && self.images_run_as_text()
    }
}

/// **Completes `pass` into the model's staging**, the card's device time with it (zero where the card answers none, as
/// NVIDIA's staging always kept it); a step run at enqueue answers its rows.
fn settle_pass<E: StepEngine>(
    engine: &mut E,
    pass: NvidiaPass,
    rows: &mut [&mut [f32]],
) -> io::Result<Duration> {
    match pass {
        NvidiaPass::Card { flight, .. } => {
            engine.step_collect(&flight, rows).map_err(into_io)?;
            Ok(device_time(flight.device_nanos().unwrap_or(0)))
        }
        NvidiaPass::Applied(flat) => {
            copy_rows(&flat, rows);
            Ok(Duration::ZERO)
        }
    }
}

/// The positions a seat holds once the step that writes `position` has run.
fn reach_of(position: u64) -> usize {
    usize::try_from(position).map_or(usize::MAX, |at| at.saturating_add(1))
}

/// `flat`, one destination's width a row, into the destinations.
fn copy_rows(flat: &[f32], destinations: &mut [&mut [f32]]) {
    let width = destinations.first().map_or(1, |row| row.len().max(1));
    for (row, source) in destinations.iter_mut().zip(flat.chunks(width)) {
        row.copy_from_slice(source);
    }
}
