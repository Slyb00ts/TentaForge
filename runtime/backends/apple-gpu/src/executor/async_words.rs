// =============================================================================
// File: async_words.rs
// Description: ABI 36 group 35 `AsyncStep` on Metal (ADR-0064): the ticket book, the worker that runs an enqueued pass, and the four words `enqueue_step_rows`, `enqueue_encode_features`, `poll_step` and `collect_step`.
// Example: backend.enqueue_step_rows(executable, &seat, &steps, 7)?; let rows = collect_step(executable, 7, &mut rows, &mut presence)?;
// =============================================================================

//! **What a ticket is here.** One step in flight per executable (the shared book's limits,
//! [`APPLE_TICKET_LIMITS`]: the engine owns one set of working buffers), or two chained greedy rounds
//! (ABI 44 group 41, `executor::chained_words`, which keeps their rounds on the model). The
//! step is admitted at enqueue as `step_rows` admits it (under the backend's lock, which is then
//! released), and its pass runs on the backend's worker thread, which takes the lock for the pass
//! and commits and waits for the command buffer there; the thread that enqueued is free meanwhile.
//! **The book is the shared one** (`tenta_pool_runtime::tickets`, ADR-0069 step 5): the
//! `TicketBook` of every live ticket and, per executable, its `FlightSlot`, whose pass on the
//! device is the worker's join (an [`AppleTicketSlot`] the worker answers). The book is its own
//! lock, never held across work: `poll_step` reads a ticket's state and never waits, `collect_step`
//! takes the executable's flight out of the book and waits on the join outside it, neither takes
//! the backend's lock. A ticket live when its executable is unloaded answers `CANCELLED`
//! (`tickets::RELEASED_MODEL`); nothing the caller passed is read after the enqueue returns.

use super::{AppleBackend, backend};
use crate::reason::Refused as _;
use std::collections::HashMap;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    BatchedStepRepr, ExecutableHandle, FeatureWindowInput, SeatContextRepr,
};
use tenta_device::plugin::status::Status;
use tenta_pool_runtime::tickets::{
    FlightSlot, StepPoll, TicketAnswer, TicketBook, TicketErrors, TicketKey, TicketLimits,
    TicketRefusal,
};

/// **What one executable holds in flight** (ADR-0064 §1): one plain step on the worker, or two chained greedy rounds on
/// the device (ABI 44 group 41).
pub(crate) const APPLE_TICKET_LIMITS: TicketLimits = TicketLimits {
    plain: 1,
    chained: 2,
};

/// **The Apple GPU's refusals as the shared book speaks them**: a status, the reason record noted where it is the
/// book's own `BUSY`.
#[derive(Debug)]
pub(crate) struct AppleTickets;

impl TicketErrors for AppleTickets {
    type Refusal = Status;

    fn refusal(refusal: TicketRefusal) -> Status {
        match refusal {
            TicketRefusal::InFlight(text) => {
                crate::reason::note(
                    tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
                    &in_flight_sentence(refusal).unwrap_or_else(|| text.to_owned()),
                );
                Status::BUSY
            }
            TicketRefusal::Malformed(_) => Status::INVALID,
            TicketRefusal::BehindAFailedRound | TicketRefusal::RecordCount => Status::INVALID,
        }
    }

    fn status(refusal: &Status) -> Status {
        *refusal
    }
}

/// **A wait on a live step, recorded by the contract's whole sentence** (`a step is in flight: <name>`, the names
/// `tickets::STEP_IN_FLIGHT` and `CHAINED_ROUND_IN_FLIGHT` that `TicketRefusal::waits_on` answers; the host matches
/// whole sentences, `tenta-device`'s doc of `acquire_seat`); `None` where the book's wait is on no step.
fn in_flight_sentence(refusal: TicketRefusal) -> Option<String> {
    refusal.waits_on().map(step_in_flight)
}

/// The contract's sentence of a wait on the live step `name`.
pub(super) fn step_in_flight(name: &str) -> String {
    format!("a step is in flight: {name}")
}

/// **A worker's answer that is a status**, carried through the shared book's `io::Error`.
#[derive(Debug)]
pub(super) struct CarriedStatus(pub(super) Status);

impl std::fmt::Display for CarriedStatus {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "the pass answered {:?}", self.0)
    }
}

impl std::error::Error for CarriedStatus {}

/// The status an `io::Error` of the join carries (`PANIC` for any other).
pub(super) fn answered(error: &std::io::Error) -> Status {
    error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<CarriedStatus>())
        .map_or(Status::PANIC, |answered| answered.0)
}

/// What a ticket's worker answers.
#[derive(Debug)]
enum AppleTicketState {
    /// The pass has not completed.
    Running,
    /// The rows of a step, flat, one vocabulary a step.
    Rows { rows: Vec<f32>, vocabulary: usize },
    /// An encode's cross positions.
    Encode(u64),
    /// A pass that failed after it was accepted, or a ticket whose executable was unloaded.
    Failed(Status),
}

/// **The worker's join of one ticket**: its state and the condition its collect waits on (the `F` of the shared
/// `FlightSlot`).
#[derive(Debug)]
struct AppleTicketSlot {
    state: Mutex<AppleTicketState>,
    changed: Condvar,
}

impl AppleTicketSlot {
    fn running() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(AppleTicketState::Running),
            changed: Condvar::new(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, AppleTicketState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Records the pass's answer unless the ticket was already failed (cancelled).
    fn finish(&self, answer: AppleTicketState) {
        let mut state = self.lock();
        if matches!(*state, AppleTicketState::Running) {
            *state = answer;
        }
        self.changed.notify_all();
    }

    /// Waits until the pass has answered.
    fn wait(&self) -> MutexGuard<'_, AppleTicketState> {
        let mut state = self.lock();
        while matches!(*state, AppleTicketState::Running) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        state
    }
}

/// Answers a ticket `PANIC` if its job unwinds before it answered.
struct AnswerOnUnwind<'a>(&'a AppleTicketSlot);

impl Drop for AnswerOnUnwind<'_> {
    fn drop(&mut self) {
        self.0.finish(AppleTicketState::Failed(Status::PANIC));
    }
}

/// **The shared book and every executable's flight**, one lock.
#[derive(Debug)]
pub(super) struct AppleBook {
    pub(super) book: TicketBook<AppleTickets, ()>,
    flights: HashMap<u64, FlightSlot<Arc<AppleTicketSlot>, AppleTickets>>,
}

pub(super) fn book() -> MutexGuard<'static, AppleBook> {
    static BOOK: OnceLock<Mutex<AppleBook>> = OnceLock::new();
    BOOK.get_or_init(|| {
        Mutex::new(AppleBook {
            book: TicketBook::new(APPLE_TICKET_LIMITS),
            flights: HashMap::new(),
        })
    })
    .lock()
    .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Forgets every ticket (the plugin was reset).
pub(super) fn forget_tickets() {
    let mut held = book();
    held.book = TicketBook::new(APPLE_TICKET_LIMITS);
    held.flights.clear();
}

/// **Fails every live ticket of an executable that is going away**: its flight goes, so each live ticket answers
/// `CANCELLED` at its poll and collect (`tickets::RELEASED_MODEL`), and a new one is admitted once they are collected.
pub(super) fn cancel_executable_tickets(raw: u64) {
    book().flights.remove(&raw);
}

/// **Opens a ticket, before any effect**: a live number is `INVALID`; past [`APPLE_TICKET_LIMITS`] live tickets of the
/// executable, `BUSY`. Answers the join the worker answers.
fn open_ticket(
    key: TicketKey,
    steps: Vec<(u32, u32, u64)>,
    seats: Vec<usize>,
    vocabulary: usize,
) -> Result<Arc<AppleTicketSlot>, Status> {
    let mut held = book();
    if let Err(status) = held.book.admit(key) {
        if status == Status::BUSY {
            // not room: a wait on the executable's one live step, recorded by the contract's whole sentence (AMD's
            // `ticket_refusal`, 2396f23ac)
            crate::reason::note(
                tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
                &step_in_flight(tenta_pool_runtime::tickets::STEP_IN_FLIGHT),
            );
        }
        return Err(status);
    }
    let flight = held.flights.entry(key.0).or_default();
    flight.admit()?;
    let slot = AppleTicketSlot::running();
    flight.start(key, steps, seats, vocabulary, Ok(Arc::clone(&slot)));
    held.book.insert(key, TicketAnswer::OnModel(key.0));
    Ok(slot)
}

/// **The seats an enqueued step names until its pass has run**, by model: a seat image word refuses
/// them `BUSY` (ABI 49 group 43), since the step was admitted under the lock and runs after it.
fn seats_in_flight() -> MutexGuard<'static, std::collections::BTreeMap<(u64, usize), usize>> {
    static SEATS: Mutex<std::collections::BTreeMap<(u64, usize), usize>> =
        Mutex::new(std::collections::BTreeMap::new());
    SEATS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Whether an enqueued step names `seat` of `model` and has not run.
pub(super) fn seat_in_flight(model: u64, seat: usize) -> bool {
    seats_in_flight().contains_key(&(model, seat))
}

/// **An enqueued step's hold on its seats**, given back when the pass has run (or unwound), or a chained round's,
/// given back at its collect.
pub(super) struct SeatsInFlight(Vec<(u64, usize)>);

impl SeatsInFlight {
    pub(super) fn hold(seats: Vec<(u64, usize)>) -> Self {
        let mut held = seats_in_flight();
        for seat in &seats {
            *held.entry(*seat).or_insert(0) += 1;
        }
        Self(seats)
    }
}

impl Drop for SeatsInFlight {
    fn drop(&mut self) {
        let mut held = seats_in_flight();
        for seat in &self.0 {
            if let Some(count) = held.get_mut(seat) {
                *count -= 1;
                if *count == 0 {
                    held.remove(seat);
                }
            }
        }
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// Runs a pass on the backend's worker thread, in the order passes were enqueued.
fn run_on_worker(job: Job) {
    static WORKER: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();
    let sender = WORKER.get_or_init(|| {
        let (sender, receiver) = channel::<Job>();
        std::thread::Builder::new()
            .name("tenta-apple-async".to_owned())
            .spawn(move || {
                for job in receiver {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                }
            })
            .expect("the worker thread starts");
        Mutex::new(sender)
    });
    let _ = sender
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .send(job);
}

impl AppleBackend {
    /// **`enqueue_step_rows`**: the steps admitted as `step_rows` admits them, the pass left to the
    /// worker, the rows kept under `ticket` until the collect.
    pub fn enqueue_step_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        ticket: u64,
    ) -> Result<(), Status> {
        self.admit_call(GroupFunction::EnqueueStepRows)
            .map_err(|refusal| refusal.refused())?;
        let raw = self.executable_raw(executable).map_err(|r| r.refused())?;
        let admitted = self
            .admit_async_steps(executable, seat, steps)
            .map_err(|refusal| refusal.refused())?;
        let slot = open_ticket(
            (raw, ticket),
            steps
                .iter()
                .map(|step| (step.slot, step.token, step.position))
                .collect(),
            admitted.seats().map(|(_, seat)| seat).collect(),
            admitted.vocabulary(),
        )?;
        let steps = steps.to_vec();
        let stepping = SeatsInFlight::hold(admitted.seats().collect());
        // the pass is this word's: the worker writes a refusal to the device the admission resolved
        let word = crate::reason::word();
        run_on_worker(Box::new(move || {
            crate::reason::carry_word(word);
            let _unwind = AnswerOnUnwind(&slot);
            let _stepping = stepping;
            let answer = match backend().run_async_steps(&admitted, &steps) {
                Ok(rows) => AppleTicketState::Rows {
                    rows,
                    vocabulary: admitted.vocabulary(),
                },
                Err(refusal) => AppleTicketState::Failed(refusal.refused()),
            };
            slot.finish(answer);
        }));
        Ok(())
    }

    /// **`enqueue_encode_features`**: the window copied, encoded by the worker, its cross
    /// positions kept under `ticket`.
    pub fn enqueue_encode_features(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        window: &FeatureWindowInput<'_>,
        ticket: u64,
    ) -> Result<(), Status> {
        self.admit_call(GroupFunction::EnqueueEncodeFeatures)
            .map_err(|refusal| refusal.refused())?;
        let raw = self.executable_raw(executable).map_err(|r| r.refused())?;
        window.admit().map_err(|_| Status::INVALID)?;
        // an encode carries no step: it answers its cross positions and no row
        let slot = open_ticket((raw, ticket), Vec::new(), Vec::new(), 0)?;
        let (seat, values) = (*seat, window.values.to_vec());
        let (bins, frames, flags) = (window.bins, window.frames, window.flags);
        let (grid_width, grid_height) = (window.grid_width, window.grid_height);
        run_on_worker(Box::new(move || {
            // a job begins as a word does: the encode's own admission resolves its device on this thread
            crate::reason::begin_word();
            let _unwind = AnswerOnUnwind(&slot);
            let input = FeatureWindowInput {
                bins,
                frames,
                values: &values,
                flags,
                grid_width,
                grid_height,
            };
            let answer = match backend().encode_features(executable, &seat, &input) {
                Ok(positions) => AppleTicketState::Encode(positions),
                Err(refusal) => AppleTicketState::Failed(refusal.refused()),
            };
            slot.finish(answer);
        }));
        Ok(())
    }
}

/// **`poll_step`**: never waits and never retires; `INVALID` for an unknown ticket.
pub(crate) fn poll_step(executable: ExecutableHandle, ticket: u64) -> Result<StepPoll, Status> {
    let key = (executable.0.raw, ticket);
    // a chained round is the model's: asked outside the book's lock (the backend's is taken after the book's nowhere)
    let chained = match book().book.get(key) {
        Some(TicketAnswer::Chained(model)) => Some(*model),
        _ => None,
    };
    if let Some(model) = chained {
        return Ok(super::chained_words::poll_chained(key, model));
    }
    let held = book();
    held.book.poll(key, |raw| {
        held.flights.get(&raw)?.poll(
            key,
            |slot| match &*slot.lock() {
                AppleTicketState::Running => Ok(false),
                AppleTicketState::Failed(status) => {
                    Err(std::io::Error::other(CarriedStatus(*status)))
                }
                AppleTicketState::Rows { .. } | AppleTicketState::Encode(_) => Ok(true),
            },
            answered,
        )
    })
}

/// **`collect_step`**: waits for the pass, admits the destinations (one vocabulary row and one presence byte per step,
/// or none for an encode; a refusal leaves the ticket live), copies the rows and retires the ticket. A failed ticket is
/// retired and answers its status; one whose executable was unloaded answers `CANCELLED`.
pub(crate) fn collect_step(
    executable: ExecutableHandle,
    ticket: u64,
    rows: &mut [&mut [f32]],
    presence: &mut [u8],
) -> Result<u64, Status> {
    let key = (executable.0.raw, ticket);
    // the pass is waited for on a clone of its join, outside the book's lock; the flight stays in the book
    let join = {
        let mut held = book();
        // a chained round is collected by its own word alone, and stays live (ADR-0013 amendment of 2026-11-06,
        // conformance check 48)
        if matches!(held.book.get(key), None | Some(TicketAnswer::Chained(_))) {
            return Err(Status::INVALID);
        }
        match held
            .flights
            .get(&key.0)
            .filter(|flight| flight.seats_of(key).is_some())
        {
            Some(flight) => flight.device_pass().cloned(),
            None => {
                // its executable was unloaded while it was live
                held.book.remove(key);
                return Err(tenta_pool_runtime::tickets::RELEASED_MODEL);
            }
        }
    };
    if let Some(join) = join {
        drop(join.wait());
    }
    let mut held = book();
    let AppleBook {
        book: tickets,
        flights,
    } = &mut *held;
    let Some(flight) = flights
        .get_mut(&key.0)
        .filter(|flight| flight.seats_of(key).is_some())
    else {
        tickets.remove(key);
        return Err(tenta_pool_runtime::tickets::RELEASED_MODEL);
    };
    let mut positions = None;
    let collected = flight.collect(
        key,
        rows,
        presence,
        |slot, rows| {
            let state = slot.wait();
            match &*state {
                AppleTicketState::Running => {
                    Err(std::io::Error::other(CarriedStatus(Status::INVALID)))
                }
                AppleTicketState::Failed(status) => {
                    Err(std::io::Error::other(CarriedStatus(*status)))
                }
                AppleTicketState::Encode(at) => {
                    positions = Some(*at);
                    Ok(std::time::Duration::ZERO)
                }
                AppleTicketState::Rows {
                    rows: staged,
                    vocabulary,
                    ..
                } => {
                    for (row, source) in rows.iter_mut().zip(staged.chunks((*vocabulary).max(1))) {
                        row.copy_from_slice(source);
                    }
                    Ok(std::time::Duration::ZERO)
                }
            }
        },
        answered,
    );
    let still_live = flight.is_live();
    match collected {
        // destinations refused: the ticket stays live
        Err(Status::INVALID) if still_live => Err(Status::INVALID),
        Err(status) => {
            tickets.remove(key);
            // the pass's refusal was recorded by the worker that ran it: the record standing is this word's. A pass
            // that unwound or a ticket that was cancelled recorded nothing, and its collect sets none.
            if status != Status::PANIC && status != Status::CANCELLED {
                crate::reason::keep_standing();
            }
            Err(status)
        }
        Ok(done) => {
            tickets.remove(key);
            Ok(positions.unwrap_or(done.steps.len() as u64))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_pool_runtime::tickets::{CHAINED_ROUND_IN_FLIGHT, STEP_IN_FLIGHT};

    /// **The book's live-step waits are recorded by the contract's whole sentence**, as AMD's and NVIDIA's
    /// (2396f23ac, 92f011ee8): each of the book's three texts of a wait on a step maps to `a step is in flight: <name>`
    /// and answers `BUSY`; a wait the book names no step for keeps its own text.
    ///
    /// **Mutation.** Record the book's text again: the sentence is the book's and this fails.
    #[test]
    fn a_wait_on_a_live_step_is_recorded_by_the_contracts_whole_sentence() {
        for (book, name) in [
            (
                "this model's engine holds one step in flight; collect it first",
                STEP_IN_FLIGHT,
            ),
            (
                "two chained greedy rounds are live on this model",
                CHAINED_ROUND_IN_FLIGHT,
            ),
            (
                "a given token on a seat that holds a chained round",
                CHAINED_ROUND_IN_FLIGHT,
            ),
        ] {
            // the record the refusal writes, under the lock every reset of the records is taken under
            let _lock = crate::executor::plugin_lock();
            let device = 0x5ee5_0001;
            crate::reason::begin_word();
            crate::reason::word_device(device);
            let refusal = TicketRefusal::InFlight(book);
            assert_eq!(AppleTickets::refusal(refusal), Status::BUSY);
            let reason = crate::reason::last(device);
            assert_eq!(
                reason.code,
                tenta_device::plugin::repr::RefusalReasonRepr::OTHER
            );
            assert_eq!(
                String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize]),
                format!("a step is in flight: {name}")
            );
            crate::reason::closed(device);
        }
        assert_eq!(
            in_flight_sentence(TicketRefusal::InFlight("a ticket of another kind")),
            None
        );
    }

    /// **A second ticket of an executable whose one step is live waits by the same sentence** (`open_ticket`, where
    /// the book refuses before the flight is asked: Apple's first refusal of a second step): `BUSY`, OTHER
    /// `a step is in flight: a-step-in-flight`, nothing opened.
    ///
    /// **Mutation.** Note the book's old text (`a step of this executable is still in flight`): this fails.
    #[test]
    fn a_second_ticket_of_an_executable_waits_on_its_live_step_by_the_contracts_sentence() {
        let _lock = crate::executor::plugin_lock();
        let (executable, device) = (0x5ee5_0a01_u64, 0x5ee5_0002_u64);
        book()
            .book
            .insert((executable, 1), TicketAnswer::OnModel(executable));
        crate::reason::begin_word();
        crate::reason::word_device(device);
        let refused = open_ticket((executable, 2), Vec::new(), Vec::new(), 0).err();
        book().book.remove((executable, 1));
        assert_eq!(refused, Some(Status::BUSY));
        assert!(
            book().book.remove((executable, 2)).is_none(),
            "nothing opened"
        );
        let reason = crate::reason::last(device);
        crate::reason::closed(device);
        assert_eq!(
            reason.code,
            tenta_device::plugin::repr::RefusalReasonRepr::OTHER
        );
        assert_eq!(
            String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize]),
            format!("a step is in flight: {STEP_IN_FLIGHT}")
        );
    }
}
