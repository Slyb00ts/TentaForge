// =============================================================================
// File: chained_words.rs
// Description: ABI 44 group 41 `ChainedGreedy` on Metal (ADR-0013 amendments of 2026-11-06): `enqueue_step_greedy`
//              leaves a greedy decode round on the device behind the one before it, whose picks it may read there
//              (`PREVIOUS_PICK`), and `collect_step_greedy` waits for the oldest round and writes one pick a step. The
//              rounds live on the model, in the shared runtime's `ChainedRounds`; the tickets in the shared book.
// Example: backend.enqueue_step_greedy(executable, &seat, &steps, 7)?; let n = backend.collect_step_greedy(executable, 7, &mut picks)?;
// =============================================================================

//! **What a round holds.** A round is the dense engine's chained pass (`engine::chained`): its command buffers on the
//! device, its lane, its seats' positions moved at the enqueue (the one exception to "a seat moves at its completion"),
//! and its seats held against every other word ([`super::async_words::SeatsInFlight`], and `admit_unmoved`'s check of
//! [`ModelChains::holds_seat`]) until its collect. A model holds two rounds at most, the shared book's
//! [`super::async_words::APPLE_TICKET_LIMITS`].
//!
//! **What every other word does first.** A round's command buffers name the engine's buffers without holding them,
//! and the host writes nothing they read only while no other word runs: [`super::backend`] completes every round on the
//! device into its model's staging before any word but this group's and `poll_step` touches the plugin
//! ([`AppleBackend::settle_chained`]). A round behind a completed one still reads its picks on the device: the lane
//! keeps them until a later round takes it, which the book admits only once their ticket was collected.
//!
//! **The `BUSY` fallbacks** (the host runs the round unchained, and chains again later): a model other than Gemma 4's,
//! a pool with a store below the device or that would have to back more blocks, a step past the window, and the book's
//! own (two rounds live, a given token on a seat a round holds, a ticket of another word live).

use super::async_words::{
    AppleTickets, CarriedStatus, SeatsInFlight, answered, book, step_in_flight,
};
use super::seat_words::slot;
use super::{AppleBackend, AppleHandleKind, AppleRefusal};
use crate::platform::ChainPass;
use crate::reason::Refused as _;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    CHAINED_TOKEN_PREVIOUS_PICK, ChainedStepRepr, ExecutableHandle, GreedyPickRepr,
    RefusalReasonRepr, SeatContextRepr,
};
use tenta_device::plugin::status::Status;
use tenta_pool_runtime::tickets::{
    CHAINED_ROUND_IN_FLIGHT, ChainedAsk, ChainedPick, ChainedRounds, ChainedWord, STEP_IN_FLIGHT,
    StepPoll, TicketAnswer, TicketKey,
};

/// **A model's chained rounds**: the shared book of its live rounds, and the lane and the seats each live round holds,
/// in enqueue order.
pub(super) struct ModelChains {
    rounds: ChainedRounds<ChainPass, AppleTickets>,
    holds: Vec<(TicketKey, usize, SeatsInFlight)>,
}

impl Default for ModelChains {
    fn default() -> Self {
        Self {
            rounds: ChainedRounds::new(super::APPLE_TICKET_LIMITS.chained),
            holds: Vec::new(),
        }
    }
}

impl ModelChains {
    /// Whether a live chained round holds a step of `seat`.
    pub(super) fn holds_seat(&self, seat: usize) -> bool {
        self.rounds.holds_seat(seat)
    }

    /// Gives back the seats of every ticket the book no longer holds.
    fn release_holds(&mut self) {
        let rounds = &self.rounds;
        self.holds.retain(|(key, _, _)| rounds.holds(*key));
    }

    /// **Whether a live round waits on the device for side rows not yet staged behind it** (ABI 79): until they are,
    /// the queue holds every command buffer committed after it.
    pub(super) fn waits_behind(&self) -> bool {
        self.holds.iter().any(|(key, _, _)| {
            self.rounds
                .device_pass(*key)
                .is_some_and(ChainPass::waits_behind)
        })
    }

    /// **Lets every round waiting for side rows go with none staged, then completes every round on the device** (a
    /// teardown: an unload, a release, the record dropped): nothing is left on the queue, so a synchronous submit runs
    /// and a buffer is freed under no pass. A cancelled round fails at its collect; the tickets stay in the book.
    pub(super) fn cancel_and_drain(&mut self, engine: &mut crate::platform::PlatformEngine) {
        let tickets: Vec<TicketKey> = self.holds.iter().map(|(key, _, _)| *key).collect();
        for key in tickets {
            if let Some(pass) = self.rounds.device_pass(key)
                && pass.waits_behind()
            {
                pass.cancel_behind();
                self.rounds.mark_staged_behind(key.1);
            }
        }
        self.rounds.settle(
            |pass| {
                engine
                    .complete_chained(pass)
                    .map(|(records, elapsed)| (picks(records), elapsed))
                    .map_err(|refusal| carried(&refusal))
            },
            answered,
        );
        if self.rounds.on_device() == 0 {
            engine.chains_completed();
        }
    }

    /// **The lane a new round takes**: the one the newest live round does not hold (a model holds two rounds at most,
    /// and a third is refused before this), so a `PREVIOUS_PICK` row reads the newest round's records from the other
    /// lane whatever rounds an unload abandoned.
    fn free_lane(&self) -> usize {
        self.holds.last().map_or(0, |(_, lane, _)| {
            (lane + 1) % super::APPLE_TICKET_LIMITS.chained
        })
    }
}

/// **Whether this word must wait behind a chained round** (ABI 79): a round of any model waits on the device for side
/// rows not yet staged behind it, so every word but the chained group's, `poll_step` and a teardown is the ordinary
/// `BUSY` before any effect, its record the contract's whole sentence (a wait on a step). The staging word needs the
/// plugin's lock, a synchronous submit would wait on the queue behind the round, and a reservation could free or grow
/// what the round still reads.
pub(crate) fn waits_behind_a_round() -> bool {
    if !super::chain_backend().chained_waits_behind() {
        return false;
    }
    crate::reason::note(
        RefusalReasonRepr::OTHER,
        &step_in_flight(CHAINED_ROUND_IN_FLIGHT),
    );
    true
}

/// A round's records as the shared book reads them.
fn picks(records: Vec<[u32; 4]>) -> Vec<ChainedPick> {
    records
        .into_iter()
        .map(|[token, candidates, value, reserved]| {
            ChainedPick::Greedy(GreedyPickRepr {
                token,
                candidates,
                value,
                reserved,
            })
        })
        .collect()
}

/// A refusal of the engine, recorded, as the shared book carries it.
fn carried(refusal: &AppleRefusal) -> std::io::Error {
    std::io::Error::other(CarriedStatus(refusal.refused()))
}

/// **What `poll_step` answers of a chained ticket on `model`**, without waiting: the model's book, or the ticket of a
/// model no longer resident failed as `CANCELLED`; pending while a word holds the plugin (a collect waiting for a
/// round, a step), since a poll waits for nothing.
pub(super) fn poll_chained(key: TicketKey, model: u64) -> StepPoll {
    let Some(held) = super::try_chain_backend() else {
        return StepPoll::Pending;
    };
    let Some(record) = held.engines.get(&model) else {
        return StepPoll::Failed(tenta_pool_runtime::tickets::RELEASED_MODEL);
    };
    let rounds = &record.chained.rounds;
    rounds
        .poll(
            key,
            |_| {
                rounds
                    .device_pass(key)
                    .map_or(Ok(true), |pass| match pass.state() {
                        None => Ok(false),
                        Some(true) => Ok(true),
                        Some(false) => {
                            Err(std::io::Error::other(CarriedStatus(Status::DEVICE_LOST)))
                        }
                    })
            },
            answered,
        )
        .unwrap_or(StepPoll::Failed(
            tenta_pool_runtime::tickets::RELEASED_MODEL,
        ))
}

impl AppleBackend {
    /// **`enqueue_step_greedy`**: the steps admitted as a decode batch is (a `PREVIOUS_PICK` step against the position
    /// the round before it leaves its seat at), the pool's blocks mapped, and the round left on the device behind the
    /// one before it. Every refusal has no effect.
    ///
    /// # Errors
    /// `BUSY` for a model that cannot chain now, a ticket of another word or two rounds live, a given token on a seat a
    /// round holds, a step past the window; `INVALID` for a live ticket number, a seat named twice, a `PREVIOUS_PICK`
    /// step behind no step of its seat in the newest round or not where that step leaves it, a token outside the
    /// vocabulary; what a decode step refuses.
    pub fn enqueue_step_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[ChainedStepRepr],
        ticket: u64,
    ) -> Result<(), Status> {
        let function = GroupFunction::EnqueueStepGreedy;
        let refused = |refusal: AppleRefusal| refusal.refused();
        let model = self.admit_seat(seat, function).map_err(refused)?;
        if steps.is_empty() {
            return Err(Status::INVALID);
        }
        for step in steps {
            step.admit(function)
                .map_err(|_| refused(AppleRefusal::MalformedStruct("ChainedStepRepr")))?;
        }
        let raw = self.executable_raw(executable).map_err(refused)?;
        let device = self
            .executables
            .get(&raw)
            .filter(|record| !record.invalidated)
            .map(|record| record.device)
            .ok_or_else(|| refused(AppleRefusal::UnknownHandle(AppleHandleKind::Executable)))?;
        if self.model_bindings.get(&raw) != Some(&(model, seat.workspace.0.raw)) {
            return Err(refused(AppleRefusal::NoEngine(
                "this executable is not bound to the model the seat names",
            )));
        }
        self.admit_binding(model, seat.workspace.0.raw, device)
            .map_err(refused)?;
        let key = (raw, ticket);
        if let Err(status) = book().book.admit_chained(key) {
            if status == Status::BUSY {
                // a ticket of another word, or the two rounds a model holds: a wait on a live step, by the contract's
                // whole sentence
                let live_chained = self
                    .engines
                    .get(&model)
                    .is_some_and(|record| record.chained.rounds.is_live());
                crate::reason::note(
                    RefusalReasonRepr::OTHER,
                    &step_in_flight(if live_chained {
                        CHAINED_ROUND_IN_FLIGHT
                    } else {
                        STEP_IN_FLIGHT
                    }),
                );
            }
            return Err(status);
        }
        let record = self.engines.get(&model).ok_or_else(|| {
            refused(AppleRefusal::NoEngine(
                "the model resident on this device has no Metal engine",
            ))
        })?;
        record.engine.admit_generation().map_err(refused)?;
        let (window, vocabulary) = (record.window, record.engine.vocabulary());
        // the book's rules first (by seat against the live rounds), then each seat's and the window's own
        let asks: Vec<ChainedAsk> = steps
            .iter()
            .map(|step| ChainedAsk {
                slot: step.slot,
                token: step.token,
                position: step.position,
                previous: step.token_source == CHAINED_TOKEN_PREVIOUS_PICK,
                // the device answers no chained sampled pick (`chained-sampled` undeclared)
                sampled: false,
            })
            .collect();
        let planned = record
            .chained
            .rounds
            .plan(&asks, |slot_id| slot(slot_id).map_err(refused))?;
        let mut engine_steps = Vec::with_capacity(planned.len());
        let mut reaches = Vec::with_capacity(planned.len());
        for (step, ask) in planned.iter().zip(&asks) {
            let position = usize::try_from(step.position).map_err(|_| Status::INVALID)?;
            if step.source.is_none() {
                let figures = record.engine.seat_figures(step.seat).map_err(refused)?;
                if step.position > figures.held_positions {
                    return Err(refused(AppleRefusal::MalformedStepPayload(
                        "a step past the positions its seat holds",
                    )));
                }
                if u64::from(ask.token) >= vocabulary as u64 {
                    return Err(refused(AppleRefusal::MalformedStepPayload(
                        "a token outside the vocabulary",
                    )));
                }
                if record.engine.verify_pending(step.seat) {
                    return Err(refused(AppleRefusal::StillHeld(AppleHandleKind::Model)));
                }
            }
            // the window boundary: the host runs the step unchained and ends the request by its own rule
            if step.reach > window {
                return Err(refused(AppleRefusal::ChainWaits(
                    "a chained step past the workspace's selected context",
                )));
            }
            self.admit_image_step(model, step.seat).map_err(refused)?;
            record.moves.admit_not_moving(step.seat).map_err(refused)?;
            engine_steps.push((step.seat, position, ask.token, step.source));
            reaches.push((step.seat, position + 1));
        }
        if let Some(why) = record.engine.chain_refusal(&reaches) {
            return Err(refused(AppleRefusal::ChainWaits(why)));
        }
        let device_record = self
            .devices
            .get(&device)
            .ok_or_else(|| refused(AppleRefusal::UnknownHandle(AppleHandleKind::Device)))?;
        let arena = &self
            .models
            .get(&model)
            .ok_or_else(|| refused(AppleRefusal::UnknownHandle(AppleHandleKind::Model)))?
            .arena;
        let record = self.engines.get_mut(&model).ok_or_else(|| {
            refused(AppleRefusal::NoEngine(
                "the engine was released inside this call",
            ))
        })?;
        let lane = record.chained.free_lane();
        let pass =
            match record
                .engine
                .enqueue_chained(&device_record.device, arena, &engine_steps, lane)
            {
                Ok(pass) => pass,
                Err(refusal) => {
                    // a refused round left nothing on the device: what the scratch held for it goes where no round is there
                    if record.chained.rounds.on_device() == 0 {
                        record.engine.chains_completed();
                    }
                    return Err(refused(refusal));
                }
            };
        let seats: Vec<(u64, usize)> = planned.iter().map(|step| (model, step.seat)).collect();
        let behind = pass.waits_behind();
        record
            .chained
            .rounds
            .start(key, ChainedWord::Greedy, planned, Ok(pass));
        if behind {
            // (ABI 79) a settle leaves it on the device until its side rows are staged behind it
            record.chained.rounds.await_side_rows(key);
        }
        record
            .chained
            .holds
            .push((key, lane, SeatsInFlight::hold(seats)));
        book().book.insert(key, TicketAnswer::Chained(model));
        self.chains_live = true;
        Ok(())
    }

    /// **`collect_step_greedy`**: waits for the oldest round of the model, writes one pick a step and retires the
    /// ticket. A row that read a pick that was no token answers the no-token record and every other row its own pick.
    ///
    /// # Errors
    /// `INVALID` for a ticket that is not a live chained one of this executable or not the model's oldest, and a
    /// destination that is not one record a step (the ticket stays live); `CANCELLED` for a ticket whose model was
    /// released; the refusal of a round that failed, its seats left holding nothing.
    pub fn collect_step_greedy(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
        answers: &mut [GreedyPickRepr],
    ) -> Result<u64, Status> {
        let key = (executable.0.raw, ticket);
        let model = match book().book.get(key) {
            Some(TicketAnswer::Chained(model)) => *model,
            _ => return Err(Status::INVALID),
        };
        let device = self.models.get(&model).map(|held| held.device);
        let Some(record) = self
            .engines
            .get_mut(&model)
            .filter(|record| record.chained.rounds.holds(key))
        else {
            // its model was released while it was live
            book().book.remove(key);
            return Err(tenta_pool_runtime::tickets::RELEASED_MODEL);
        };
        let seats = record.chained.rounds.seats_of(key);
        let super::EngineRecord {
            engine, chained, ..
        } = record;
        let collected = chained.rounds.collect(
            key,
            ChainedWord::Greedy,
            answers,
            &mut [],
            |pass| {
                engine
                    .complete_chained(pass)
                    .map(|(records, elapsed)| (picks(records), elapsed))
                    .map_err(|refusal| carried(&refusal))
            },
            answered,
        );
        let still_live = chained.rounds.holds(key);
        chained.release_holds();
        if chained.rounds.on_device() == 0 {
            engine.chains_completed();
        }
        if !still_live {
            book().book.remove(key);
        }
        match collected {
            Ok(done) => Ok(done.steps.len() as u64),
            Err(status) => {
                // a round that failed: its seats hold nothing, so their next step starts at zero
                if !still_live
                    && let (Some(seats), Some(device)) = (seats, device)
                    && let Some(device) = self.devices.get(&device)
                    && let Some(record) = self.engines.get_mut(&model)
                {
                    for seat in seats {
                        if let Err(refusal) = record.engine.truncate_seat(&device.device, seat, 0) {
                            // a device that cannot clear the seat answers its own refusal, so the host fences
                            return Err(refusal.refused());
                        }
                    }
                }
                Err(status)
            }
        }
    }

    /// **Completes every chained round on the device** into its model's staging, oldest first, so a word may touch the
    /// engines; the seats stay where the enqueues moved them (their collects retire the tickets). A round that fails
    /// fails every round behind it.
    ///
    /// A round that waits on the device for side rows staged behind it (ABI 79) stays there, and so does every round
    /// behind it ([`ChainedRounds::settle`]): its rows land only once the round before it was collected, by the host's
    /// next words (`collect_step_greedy`, `stage_side_rows_behind`), which settle nothing.
    pub(super) fn settle_chained(&mut self) {
        let mut live = false;
        for record in self.engines.values_mut() {
            let super::EngineRecord {
                engine, chained, ..
            } = record;
            chained.rounds.settle(
                |pass| {
                    engine
                        .complete_chained(pass)
                        .map(|(records, elapsed)| (picks(records), elapsed))
                        .map_err(|refusal| carried(&refusal))
                },
                answered,
            );
            if chained.rounds.on_device() == 0 {
                engine.chains_completed();
            } else {
                live = true;
            }
        }
        self.chains_live = live;
    }

    /// **`stage_side_rows_behind`** (ABI 79, group 50): the side rows of the oldest live chained round of the
    /// workspace's model, which waits on the device for them before its first n-gram layer, keyed by the picks the host
    /// collected (the shared book's keys, [`ChainedRounds::side_rows_behind`]); admitted whole before any effect, then
    /// written into the round's lane and the round let go. Runs on the plugin's state as it stands: settling would wait
    /// on the very round this word lets go.
    ///
    /// # Errors
    /// A seat that is not the workspace's; a ticket that is not the oldest live round waiting for its rows, or rows that
    /// are not its keys (`INVALID`); the engine's refusal of rows of another shape.
    pub fn stage_side_rows_behind(
        &mut self,
        seat: &SeatContextRepr,
        ticket: u64,
        rows: &tenta_device::plugin::repr::StepSideRows,
    ) -> Result<(), Status> {
        let refused = |refusal: AppleRefusal| refusal.refused();
        if seat.slot != 0 {
            return Err(refused(AppleRefusal::MalformedStepPayload(
                "stage_side_rows_behind names the workspace, slot zero",
            )));
        }
        let model = self
            .admit_seat(seat, GroupFunction::StageSideRowsBehind)
            .map_err(refused)?;
        let record = self.engines.get_mut(&model).ok_or_else(|| {
            refused(AppleRefusal::NoEngine(
                "the model resident on this device has no Metal engine",
            ))
        })?;
        let keys = record.chained.rounds.side_rows_behind(ticket)?;
        if !tenta_pool_runtime::side_rows::rows_are_the_keys(&keys, rows) {
            return Err(refused(AppleRefusal::MalformedStepPayload(
                "side rows behind a chained round that are not its rows",
            )));
        }
        let key = record
            .chained
            .holds
            .iter()
            .map(|(key, _, _)| *key)
            .find(|key| key.1 == ticket)
            .ok_or(Status::INVALID)?;
        let lane = record
            .chained
            .rounds
            .device_pass(key)
            .map(ChainPass::lane)
            .ok_or(Status::INVALID)?;
        record
            .engine
            .stage_side_rows_behind(lane, &keys, rows)
            .map_err(refused)?;
        if let Some(pass) = record.chained.rounds.device_pass(key) {
            pass.release_behind();
        }
        record.chained.rounds.mark_staged_behind(ticket);
        Ok(())
    }

    /// **Drops the chained tickets of an executable that is going away**: each round is completed and forgotten, and its
    /// seats, never collected, hold nothing (their next step starts at zero). A model's rounds that wait for side rows
    /// are let go first and every round of the model drained ([`ModelChains::cancel_and_drain`]): a seat's clearing is
    /// a synchronous submit, which would wait on the queue behind a round nothing will stage any more.
    ///
    /// # Errors
    /// The first refusal of a seat's clearing (a device that failed), once every ticket was dropped.
    pub(super) fn abandon_chained_of(&mut self, raw: u64) -> Result<(), AppleRefusal> {
        let mut failed = None;
        let device_of: Vec<(u64, u64)> = self
            .models
            .iter()
            .map(|(model, held)| (*model, held.device))
            .collect();
        for (model, record) in self.engines.iter_mut() {
            let super::EngineRecord {
                engine, chained, ..
            } = record;
            let keys: Vec<TicketKey> = chained
                .holds
                .iter()
                .map(|(key, _, _)| *key)
                .filter(|key| key.0 == raw)
                .collect();
            if keys.is_empty() {
                continue;
            }
            chained.cancel_and_drain(engine);
            for key in keys {
                let dropped = chained.rounds.abandon(key, |pass| {
                    engine
                        .complete_chained(pass)
                        .map(|(records, elapsed)| (picks(records), elapsed))
                        .map_err(|refusal| carried(&refusal))
                });
                let device = device_of
                    .iter()
                    .find(|(held, _)| held == model)
                    .and_then(|(_, device)| self.devices.get(device));
                if let Some(device) = device {
                    for seat in dropped {
                        if let Err(refusal) = engine.truncate_seat(&device.device, seat, 0) {
                            failed.get_or_insert(refusal);
                        }
                    }
                }
            }
            chained.release_holds();
            if chained.rounds.on_device() == 0 {
                engine.chains_completed();
            }
        }
        failed.map_or(Ok(()), Err)
    }

    /// **Whether a chained round of any model waits on the device for its side rows** (ABI 79): every word but this
    /// group's, `poll_step` and a teardown is then the ordinary `BUSY` before any effect (`plugin::guard`), since the
    /// staging word needs the plugin and a synchronous submit would wait behind the round.
    pub(crate) fn chained_waits_behind(&self) -> bool {
        self.engines
            .values()
            .any(|record| record.chained.waits_behind())
    }

    /// **Whether any model has a live chained round** (a quiesce refuses while one is).
    pub(super) fn chained_live(&self) -> bool {
        self.engines
            .values()
            .any(|record| record.chained.rounds.is_live())
    }
}
