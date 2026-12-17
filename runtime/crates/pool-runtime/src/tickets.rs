// =============================================================================
// File: tickets.rs
// Description: The asynchronous step's ticket book every backend keeps (ADR-0069 step 5; ABI 36 group 35 `AsyncStep`, ABI 44 group 41 `ChainedGreedy`): which tickets are live on which executable and where each one's answer is, a model's one plain step in flight, and its chained greedy rounds with the picks a round behind reads, moved from AMD's `plugin::async_step` and generic over the backend's refusal and what its device holds of a pass.
// Example: let mut book: TicketBook<Amd, Staged> = TicketBook::new(TicketLimits { plain: 1, chained: 2 }); book.admit((executable, 7))?;
// =============================================================================

//! **What is in flight, and what owns what** (AMD's book, the source of this one, ADR-0064).
//!
//! - **The device's engine** owns the pass while it is on the device (its plan, argument blocks, completion signal and
//!   the scratch it reads and writes). Nothing else is submitted on that engine before the pass is completed: every
//!   plugin word that reaches the model settles it first ([`FlightSlot::settle`], [`ChainedRounds::settle`]).
//! - **The model** owns its ticket's step ([`FlightSlot`]) or rounds ([`ChainedRounds`]): the steps, their seats, the
//!   pass while it is on the device (`F`, the backend's own type), then its staged rows or records, or the refusal of a
//!   pass that failed. A seat's positions move only at collect, as the synchronous word moves them on return.
//! - **The plugin** owns the [`TicketBook`]: every live ticket of every executable and where its answer is, on a
//!   model or staged at enqueue (`A`, the backend's staged answer) for an engine that cannot leave a pass in flight,
//!   which then ran the synchronous word at enqueue.
//!
//! **The seams a backend fills** (its own adoption, each backend's owner):
//! - [`TicketErrors`]: its refusal type, the status each crosses as, and how the book's own refusals are worded
//!   (AMD: `AmdPluginRefusal`, the texts below byte for byte).
//! - [`TicketLimits`]: what its engines hold in flight (AMD's mixed engine of one card: one plain step, two chained
//!   rounds; NVIDIA the same; the Apple GPU's worker one plain step and no chained round; the CPU, which answers inside
//!   the enqueue, one, every ticket staged).
//! - `F`, what the device holds of a pass, with the closures that wait for it (`complete`), ask it without waiting
//!   (`done`) and word the device's error (`refusal`): AMD's engine `StepFlight` and its signal, NVIDIA's pass event,
//!   the Apple GPU's worker's join, none on the CPU.
//! - `A`, the answer staged at enqueue (AMD: the rows of a synchronous step, an encode's cross positions).
//!
//! **No lock is held across the device work**: the book answers and records; waiting is the `complete` closure's,
//! called by the word that needs the answer.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::time::Duration;
use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr, SamplingParamsRepr};
use tenta_device::plugin::status::Status;

/// A live ticket's name: the executable's raw handle and the host's ticket number.
pub type TicketKey = (u64, u64);

/// **What a backend's engines hold in flight on one executable.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TicketLimits {
    /// Group 35's tickets: a plain step owns the engine's one set of scratch and row buffers (ADR-0064 §1: 1 is a legal
    /// and useful answer).
    pub plain: usize,
    /// Group 41's chained greedy tickets: the first round and the round behind it reading its picks on the device (zero
    /// where the backend does not chain).
    pub chained: usize,
}

/// **The step a refused word waits on, as the refusal contract names it** (`tenta-device`'s doc of `acquire_seat`:
/// the record `a step is in flight: <name>` under `OTHER`, which a host matches as a whole sentence): a plain step's
/// ticket, and a chained greedy round. A backend writes its record of a wait on a step with these names, never
/// with words of its own, so a host tells such a wait from a pool run dry on every backend alike.
pub const STEP_IN_FLIGHT: &str = "a-step-in-flight";
/// [`STEP_IN_FLIGHT`]'s second name: a chained greedy round holds what the word needs.
pub const CHAINED_ROUND_IN_FLIGHT: &str = "a-chained-round-in-flight";

/// The book's own words for its three waits on a step ([`TicketRefusal::waits_on`]).
const ONE_STEP_LIVE: &str = "this model's engine holds one step in flight; collect it first";
const ROUNDS_LIVE: &str = "two chained greedy rounds are live on this model";
const SEAT_HOLDS_A_ROUND: &str = "a given token on a seat that holds a chained round";

/// **A refusal of the book's own**, which the backend words in its own type ([`TicketErrors::refusal`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TicketRefusal {
    /// The ordinary `BUSY`: a ticket in flight holds what the word needs; collect it first.
    InFlight(&'static str),
    /// `INVALID`: the word names a ticket or a destination the book does not admit.
    Malformed(&'static str),
    /// The device's own class: the chained round ahead of this one failed, so this one answers as its own would have.
    BehindAFailedRound,
    /// A broken invariant of the device's pass: it answered another count of records than it had steps.
    RecordCount,
}

impl TicketRefusal {
    /// **The contract's name of the step this refusal waits on** ([`STEP_IN_FLIGHT`],
    /// [`CHAINED_ROUND_IN_FLIGHT`]): what a backend writes in its record of the refusal. `None` for a refusal that
    /// is no wait on a live step (a malformed word, a failed round, a ticket's own end).
    #[must_use]
    pub fn waits_on(&self) -> Option<&'static str> {
        match self {
            Self::InFlight(ONE_STEP_LIVE) => Some(STEP_IN_FLIGHT),
            Self::InFlight(ROUNDS_LIVE | SEAT_HOLDS_A_ROUND) => Some(CHAINED_ROUND_IN_FLIGHT),
            _ => None,
        }
    }
}

impl fmt::Display for TicketRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InFlight(text) | Self::Malformed(text) => formatter.write_str(text),
            Self::BehindAFailedRound => {
                formatter.write_str("the chained round ahead of this one failed")
            }
            Self::RecordCount => formatter
                .write_str("a chained pass answered another count of records than it had steps, or a record of another kind"),
        }
    }
}

/// **A backend's refusals, as the book speaks them** (the seam of [`crate::DeviceErrors`] for tickets).
pub trait TicketErrors {
    /// The backend's refusal.
    type Refusal: fmt::Debug;

    /// **The backend's refusal for one of the book's own**, its text [`TicketRefusal`]'s and its class the
    /// backend's (AMD: `StepInFlight`, `MalformedStepPayload`, `Device`, `NoResidentModel`).
    fn refusal(refusal: TicketRefusal) -> Self::Refusal;

    /// **The status `refusal` crosses as**, which a poll answers of a failed ticket.
    fn status(refusal: &Self::Refusal) -> Status;
}

/// Where a live ticket's answer is.
#[derive(Debug)]
pub enum TicketAnswer<R, A> {
    /// On the model `raw`: its [`FlightSlot`] holds the step, on the device or staged.
    OnModel(u64),
    /// A chained greedy round (ABI 44 group 41) on the model `raw`: in its [`ChainedRounds`].
    Chained(u64),
    /// Staged at enqueue (the synchronous word ran there): the backend's answer.
    Staged(A),
    /// A word that failed after it was accepted, with the refusal its collect answers (and notes on the device's
    /// group 39 record, ABI 42: the collect is the word that answers it).
    Failed(R),
}

/// What `poll_step` answers of a ticket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepPoll {
    Pending,
    Done,
    Failed(Status),
}

/// **What a ticket answers when its model was released while it was live** (a close with live tickets collects them
/// as failed, ADR-0064 §3): `CANCELLED`, which is neither an argument refusal (the host would keep it live) nor a lost
/// device (the host would fence).
pub const RELEASED_MODEL: Status = Status::CANCELLED;

/// **Every live ticket of one plugin instance**, by executable and number.
#[derive(Debug)]
pub struct TicketBook<E: TicketErrors, A> {
    limits: TicketLimits,
    live: HashMap<TicketKey, TicketAnswer<E::Refusal, A>>,
}

impl<E: TicketErrors, A> TicketBook<E, A> {
    /// An empty book under `limits`.
    #[must_use]
    pub fn new(limits: TicketLimits) -> Self {
        Self {
            limits,
            live: HashMap::new(),
        }
    }

    /// The limits the book admits under.
    #[must_use]
    pub const fn limits(&self) -> TicketLimits {
        self.limits
    }

    /// **Whether a new plain ticket may be accepted**, before any effect: a number live on the executable is
    /// `INVALID`; past [`TicketLimits::plain`] live tickets of the executable, `BUSY` (retryable after a collect).
    ///
    /// # Errors
    /// The status the enqueue answers.
    pub fn admit(&self, key: TicketKey) -> Result<(), Status> {
        if self.live.contains_key(&key) {
            return Err(Status::INVALID);
        }
        if self.live.keys().filter(|(raw, _)| *raw == key.0).count() >= self.limits.plain {
            return Err(Status::BUSY);
        }
        Ok(())
    }

    /// **Whether a chained greedy ticket may be accepted** (ABI 44 group 41), before any effect: a number live on the
    /// executable is `INVALID`; beside a live ticket of another word, or past [`TicketLimits::chained`] chained tickets
    /// of the executable, `BUSY`.
    ///
    /// # Errors
    /// The status the enqueue answers.
    pub fn admit_chained(&self, key: TicketKey) -> Result<(), Status> {
        if self.live.contains_key(&key) {
            return Err(Status::INVALID);
        }
        let (mut chained, mut other) = (0, 0);
        for ((raw, _), answer) in &self.live {
            if *raw != key.0 {
                continue;
            }
            if matches!(answer, TicketAnswer::Chained(_)) {
                chained += 1;
            } else {
                other += 1;
            }
        }
        if other != 0 || chained >= self.limits.chained {
            return Err(Status::BUSY);
        }
        Ok(())
    }

    /// Records an accepted ticket.
    pub fn insert(&mut self, key: TicketKey, answer: TicketAnswer<E::Refusal, A>) {
        self.live.insert(key, answer);
    }

    /// Where a live ticket's answer is; `None` for an unknown or collected ticket.
    #[must_use]
    pub fn get(&self, key: TicketKey) -> Option<&TicketAnswer<E::Refusal, A>> {
        self.live.get(&key)
    }

    /// Retires a ticket.
    pub fn remove(&mut self, key: TicketKey) -> Option<TicketAnswer<E::Refusal, A>> {
        self.live.remove(&key)
    }

    /// **Retires every live ticket of the executable `raw`** (it was unloaded), in ticket order, answering where each
    /// one's answer was, so the backend can tell the models that hold them to drop their steps.
    pub fn retire_executable(&mut self, raw: u64) -> Vec<(TicketKey, TicketAnswer<E::Refusal, A>)> {
        let mut keys: Vec<TicketKey> = self
            .live
            .keys()
            .filter(|(executable, _)| *executable == raw)
            .copied()
            .collect();
        keys.sort_unstable();
        keys.into_iter()
            .filter_map(|key| self.live.remove(&key).map(|answer| (key, answer)))
            .collect()
    }

    /// **What `poll_step` answers** of a ticket: `INVALID` for an unknown one; a ticket on a model is asked of
    /// `on_model` (the model's raw handle), whose `None` is a model no longer resident, a ticket live at its close,
    /// failed as the synchronous word on a released model is.
    ///
    /// # Errors
    /// `INVALID` for a ticket the book does not hold.
    pub fn poll(
        &self,
        key: TicketKey,
        on_model: impl FnOnce(u64) -> Option<StepPoll>,
    ) -> Result<StepPoll, Status> {
        match self.live.get(&key) {
            None => Err(Status::INVALID),
            Some(TicketAnswer::Failed(refusal)) => Ok(StepPoll::Failed(E::status(refusal))),
            Some(TicketAnswer::Staged(_)) => Ok(StepPoll::Done),
            Some(TicketAnswer::OnModel(raw) | TicketAnswer::Chained(raw)) => {
                Ok(on_model(*raw).unwrap_or(StepPoll::Failed(RELEASED_MODEL)))
            }
        }
    }
}

// ---- ABI 36 group 35: a model's one plain step in flight ---------------------------------------------------------

/// **A model's step in flight, generic over what the device holds of it** (`F`), so its rules are tested without a
/// device.
#[derive(Debug)]
pub struct FlightSlot<F, E: TicketErrors> {
    live: Option<Flight<F, E::Refusal>>,
}

impl<F, E: TicketErrors> Default for FlightSlot<F, E> {
    fn default() -> Self {
        Self { live: None }
    }
}

#[derive(Debug)]
struct Flight<F, R> {
    key: TicketKey,
    /// `(slot, token, position)` of every step, in order.
    steps: Vec<(u32, u32, u64)>,
    /// The seat of every step.
    seats: Vec<usize>,
    vocabulary: usize,
    state: FlightState<F, R>,
}

#[derive(Debug)]
enum FlightState<F, R> {
    /// On the device.
    Device(F),
    /// Completed into the model's staging (another word needed the engine first): the rows, flat, one vocabulary a
    /// step, and the device time.
    Staged(Vec<f32>, Duration),
    /// Failed after it was accepted.
    Failed(R),
}

/// **What a collected step leaves for its seats**: the steps and seats it carried and the device time, which the model
/// applies as `step_rows` does on return.
#[derive(Debug, PartialEq, Eq)]
pub struct Collected {
    pub steps: Vec<(u32, u32, u64)>,
    pub seats: Vec<usize>,
    pub elapsed: Duration,
}

impl<F, E: TicketErrors> FlightSlot<F, E> {
    /// **Refuses a second ticket while one is live** (`BUSY`): the engine's one set of scratch.
    ///
    /// # Errors
    /// A ticket is live on this model.
    pub fn admit(&self) -> Result<(), E::Refusal> {
        if self.live.is_some() {
            return Err(E::refusal(TicketRefusal::InFlight(ONE_STEP_LIVE)));
        }
        Ok(())
    }

    /// Whether a ticket is live on this model.
    #[must_use]
    pub const fn is_live(&self) -> bool {
        self.live.is_some()
    }

    /// **What the device still holds of the live step**: `None` with no step, or one completed into staging or failed.
    #[must_use]
    pub fn device_pass(&self) -> Option<&F> {
        match &self.live.as_ref()?.state {
            FlightState::Device(on_device) => Some(on_device),
            FlightState::Staged(..) | FlightState::Failed(_) => None,
        }
    }

    /// Whether the live step names `seat`.
    #[must_use]
    pub fn holds_seat(&self, seat: usize) -> bool {
        self.live
            .as_ref()
            .is_some_and(|flight| flight.seats.contains(&seat))
    }

    /// The seats `key`'s step names, when it is this model's live ticket.
    #[must_use]
    pub fn seats_of(&self, key: TicketKey) -> Option<Vec<usize>> {
        self.live
            .as_ref()
            .filter(|flight| flight.key == key)
            .map(|flight| flight.seats.clone())
    }

    /// **A step accepted on the device** (`Ok`) or one whose pass failed at its submission (`Err`, answered at collect
    /// exactly as the synchronous word would have refused).
    pub fn start(
        &mut self,
        key: TicketKey,
        steps: Vec<(u32, u32, u64)>,
        seats: Vec<usize>,
        vocabulary: usize,
        submitted: Result<F, E::Refusal>,
    ) {
        self.live = Some(Flight {
            key,
            steps,
            seats,
            vocabulary,
            state: match submitted {
                Ok(flight) => FlightState::Device(flight),
                Err(refusal) => FlightState::Failed(refusal),
            },
        });
    }

    /// **Completes a step still on the device into the model's own staging**, before another word uses the engine
    /// whose scratch the pass reads and writes. `complete` waits for the pass and reads its rows into the destinations
    /// it is given. Nothing to do for no step, or one already staged or failed.
    pub fn settle(
        &mut self,
        complete: impl FnOnce(F, &mut [&mut [f32]]) -> io::Result<Duration>,
        refusal: impl FnOnce(&io::Error) -> E::Refusal,
    ) {
        let Some(flight) = self.live.as_mut() else {
            return;
        };
        let FlightState::Device(_) = flight.state else {
            return;
        };
        let state = std::mem::replace(
            &mut flight.state,
            FlightState::Failed(E::refusal(TicketRefusal::InFlight("settling"))),
        );
        let FlightState::Device(on_device) = state else {
            return;
        };
        let width = flight.vocabulary.max(1);
        let mut staged = vec![0.0_f32; flight.steps.len().saturating_mul(flight.vocabulary)];
        let completed = {
            let mut rows: Vec<&mut [f32]> = staged.chunks_mut(width).collect();
            complete(on_device, &mut rows)
        };
        flight.state = match completed {
            Ok(elapsed) => FlightState::Staged(staged, elapsed),
            Err(error) => FlightState::Failed(refusal(&error)),
        };
    }

    /// **What `poll_step` answers** of `key` on this model, without waiting: `done` says whether a pass still on the
    /// device has completed (an error is the device's, a failed ticket). `None` when `key` is not this model's live
    /// ticket.
    pub fn poll(
        &self,
        key: TicketKey,
        done: impl FnOnce(&F) -> io::Result<bool>,
        refusal: impl FnOnce(&io::Error) -> E::Refusal,
    ) -> Option<StepPoll> {
        let flight = self.live.as_ref().filter(|flight| flight.key == key)?;
        Some(match &flight.state {
            FlightState::Device(on_device) => match done(on_device) {
                Ok(true) => StepPoll::Done,
                Ok(false) => StepPoll::Pending,
                Err(error) => StepPoll::Failed(E::status(&refusal(&error))),
            },
            FlightState::Staged(..) => StepPoll::Done,
            FlightState::Failed(refusal) => StepPoll::Failed(E::status(refusal)),
        })
    }

    /// **`collect_step` of `key`**: the destinations admitted first (one row of the vocabulary and one presence byte
    /// per step; a refusal leaves the ticket live), then the step waited for (`complete`, reading straight into the
    /// caller's rows) or its staged rows copied, and the ticket retired whatever it answers.
    ///
    /// # Errors
    /// `INVALID` for a key that is not this model's live ticket or destinations that do not match its steps; the
    /// pass's own refusal.
    pub fn collect(
        &mut self,
        key: TicketKey,
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
        complete: impl FnOnce(F, &mut [&mut [f32]]) -> io::Result<Duration>,
        refusal: impl FnOnce(&io::Error) -> E::Refusal,
    ) -> Result<Collected, E::Refusal> {
        let Some(flight) = self.live.as_ref().filter(|flight| flight.key == key) else {
            return Err(E::refusal(TicketRefusal::Malformed(
                "collect_step of a ticket this model does not hold",
            )));
        };
        if rows.len() != flight.steps.len()
            || presence.len() != flight.steps.len()
            || rows.iter().any(|row| row.len() != flight.vocabulary)
        {
            return Err(E::refusal(TicketRefusal::Malformed(
                "collect_step destinations that are not one vocabulary row and one presence byte per step",
            )));
        }
        let Some(flight) = self.live.take() else {
            return Err(E::refusal(TicketRefusal::Malformed(
                "collect_step of a ticket this model does not hold",
            )));
        };
        let elapsed = match flight.state {
            FlightState::Device(on_device) => {
                complete(on_device, rows).map_err(|error| refusal(&error))?
            }
            FlightState::Staged(staged, elapsed) => {
                for (row, source) in rows.iter_mut().zip(staged.chunks(flight.vocabulary.max(1))) {
                    row.copy_from_slice(source);
                }
                elapsed
            }
            FlightState::Failed(refusal) => return Err(refusal),
        };
        presence.fill(1);
        Ok(Collected {
            steps: flight.steps,
            seats: flight.seats,
            elapsed,
        })
    }

    /// **Forgets the live ticket** (a collect the plugin refused before the model was reached: a consumed fault): a
    /// pass still on the device is completed first, so nothing it reads is reused under it, and its answer is dropped.
    pub fn abandon(
        &mut self,
        key: TicketKey,
        complete: impl FnOnce(F, &mut [&mut [f32]]) -> io::Result<Duration>,
    ) {
        if self.live.as_ref().is_some_and(|flight| flight.key == key) {
            self.settle(complete, |_| {
                E::refusal(TicketRefusal::InFlight("abandoned"))
            });
            self.live = None;
        }
    }
}

// ---- ABI 44 group 41: chained rounds of greedy and (ABI 70) sampled picks -----------------------------------------

/// **One step of a chained ticket**, as the model admitted it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainedStep {
    /// The slot the step named, and its seat.
    pub slot: u32,
    pub seat: usize,
    /// The position the step writes, and the positions its seat holds once it has run.
    pub position: u64,
    pub reach: u64,
    /// The row of the previous ticket whose pick the step reads (`PREVIOUS_PICK`), or `None` for a step whose token the
    /// host gave.
    pub source: Option<usize>,
    /// The token the host gave a step whose source is `None` (zero for a step that reads the previous pick).
    pub token: u32,
    /// Whether the step answers its sampled pick (ABI 70, kind `2`) rather than its greedy pick.
    pub sampled: bool,
}

/// **A step as the word names it**: its slot, its token, its position, whether its token is the previous pick of its
/// seat, and whether it answers its sampled pick (ABI 70; the backend keeps the step's parameters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainedAsk {
    pub slot: u32,
    pub token: u32,
    pub position: u64,
    pub previous: bool,
    pub sampled: bool,
}

/// **Which word enqueued a chained round** (ABI 70): `enqueue_step_greedy`'s is collected by `collect_step_greedy`
/// only and `enqueue_step_picks`'s by `collect_step_picks` only; the other collect word is refused `INVALID` and leaves
/// the ticket live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainedWord {
    /// `enqueue_step_greedy` (ABI 44).
    Greedy,
    /// `enqueue_step_picks` (ABI 70).
    Picks,
}

/// **A chained step's pick, of its kind** (ABI 44's greedy record, ABI 70's sampled record).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainedPick {
    Greedy(GreedyPickRepr),
    Sampled(SampledPickRepr),
}

impl ChainedPick {
    /// The token the pick chooses (`NONE_TOKEN`, `u32::MAX`, for no token, in both kinds): a greedy record with no
    /// candidate is no token ([`GreedyPickRepr::chosen`]), so the ticket book records no token for it, as the host's
    /// round does, and a step behind it answers no token.
    #[must_use]
    pub const fn token(&self) -> u32 {
        match self {
            Self::Greedy(pick) => match pick.chosen() {
                Some(token) => token,
                None => GreedyPickRepr::NONE_TOKEN,
            },
            Self::Sampled(pick) => pick.token,
        }
    }

    /// Whether the pick is a sampled one.
    #[must_use]
    pub const fn is_sampled(&self) -> bool {
        matches!(self, Self::Sampled(_))
    }
}

/// Where a chained ticket's pass is.
#[derive(Debug)]
enum ChainedState<F, R> {
    /// On the device.
    Device(F),
    /// Completed into the model's staging (another word needed the engine first): one record a step, and the device
    /// time.
    Staged(Vec<ChainedPick>, Duration),
    /// Failed after it was accepted, or behind a ticket that failed.
    Failed(R),
}

#[derive(Debug)]
struct ChainedFlight<F, R> {
    key: TicketKey,
    word: ChainedWord,
    steps: Vec<ChainedStep>,
    state: ChainedState<F, R>,
    /// Whether this call waits on the device for side rows the host stages behind it (ABI 79), until it does, once.
    waits_behind: bool,
}

/// **A model's chained tickets** (ABI 44 group 41, of either word since ABI 70), oldest first, at most the book's
/// [`TicketLimits::chained`], generic over what the device holds of a pass (`F`) so the rules are tested without a
/// device; and the `(seat, token)` picks of the ticket collected last, which a ticket behind it read on the device.
#[derive(Debug)]
pub struct ChainedRounds<F, E: TicketErrors> {
    most: usize,
    flights: VecDeque<ChainedFlight<F, E::Refusal>>,
    collected: Vec<(usize, u32)>,
    errors: PhantomData<fn() -> E>,
}

/// **The record a row answers when the pick it read was no token** (the no-token rows amendment of 2026-11-06): the
/// all-`NaN` row's record of `GreedyPickRepr::of_row`, or of `SampledPickRepr::of_row` for a sampled row (whose no-token
/// record reads no parameter).
#[must_use]
pub fn no_token_record(sampled: bool) -> ChainedPick {
    if sampled {
        ChainedPick::Sampled(SampledPickRepr::of_row(
            &[f32::NAN],
            &SamplingParamsRepr::default(),
        ))
    } else {
        ChainedPick::Greedy(GreedyPickRepr::of_row(&[f32::NAN]))
    }
}

/// What [`ChainedRounds::collect`] leaves for its seats: the steps, and the device time.
#[derive(Debug, PartialEq, Eq)]
pub struct ChainedCollected {
    pub steps: Vec<ChainedStep>,
    pub elapsed: Duration,
}

impl<F, E: TicketErrors> ChainedRounds<F, E> {
    /// A model's empty rounds, holding at most `most` live (the book's [`TicketLimits::chained`]).
    #[must_use]
    pub fn new(most: usize) -> Self {
        Self {
            most,
            flights: VecDeque::new(),
            collected: Vec::new(),
            errors: PhantomData,
        }
    }

    /// Whether any chained ticket is live.
    #[must_use]
    pub fn is_live(&self) -> bool {
        !self.flights.is_empty()
    }

    /// How many chained tickets are live.
    #[must_use]
    pub fn live(&self) -> usize {
        self.flights.len()
    }

    /// **What the device still holds of `key`'s pass**: `None` for a ticket not live here, or one completed into
    /// staging or failed.
    #[must_use]
    pub fn device_pass(&self, key: TicketKey) -> Option<&F> {
        match &self.flights.iter().find(|flight| flight.key == key)?.state {
            ChainedState::Device(on_device) => Some(on_device),
            ChainedState::Staged(..) | ChainedState::Failed(_) => None,
        }
    }

    /// **The pick row `row` of the newest round answered, when that round was completed into staging** (another word
    /// needed the engine): a step behind it reads that pick from here as its given token, since the device no longer
    /// holds the round's page for it. `None` while the newest round is on the device (its step reads the pick there)
    /// or failed.
    #[must_use]
    pub fn staged_pick(&self, row: usize) -> Option<u32> {
        match &self.flights.back()?.state {
            ChainedState::Staged(records, _) => records.get(row).map(ChainedPick::token),
            _ => None,
        }
    }

    /// How many live tickets' passes are on the device.
    #[must_use]
    pub fn on_device(&self) -> usize {
        self.flights
            .iter()
            .filter(|flight| matches!(flight.state, ChainedState::Device(_)))
            .count()
    }

    /// Whether every live ticket's pass is still on the device (none staged or failed): a ticket behind a staged one
    /// would read a page the device no longer holds for it.
    #[must_use]
    pub fn all_on_device(&self) -> bool {
        self.flights
            .iter()
            .all(|flight| matches!(flight.state, ChainedState::Device(_)))
    }

    /// Whether `key` is one of this model's live chained tickets.
    #[must_use]
    pub fn holds(&self, key: TicketKey) -> bool {
        self.flights.iter().any(|flight| flight.key == key)
    }

    /// Whether a live chained ticket holds a step of `seat`.
    #[must_use]
    pub fn holds_seat(&self, seat: usize) -> bool {
        self.flights
            .iter()
            .any(|flight| flight.steps.iter().any(|step| step.seat == seat))
    }

    /// **The steps of a new chained ticket, admitted against the live ones** before any effect: `seat` names each
    /// slot's seat. A ticket past the most, and a `GIVEN` step on a seat a live ticket holds, are `BUSY`; a seat named
    /// twice, a `PREVIOUS_PICK` step behind no step of its seat in the newest ticket (`chained-no-previous`) or not at
    /// the position that step leaves the seat at, are `INVALID`.
    ///
    /// # Errors
    /// The refusal the enqueue answers, or `seat`'s own.
    pub fn plan(
        &self,
        asks: &[ChainedAsk],
        seat: impl Fn(u32) -> Result<usize, E::Refusal>,
    ) -> Result<Vec<ChainedStep>, E::Refusal> {
        if self.flights.len() >= self.most {
            return Err(E::refusal(TicketRefusal::InFlight(ROUNDS_LIVE)));
        }
        if asks.is_empty() {
            return Err(E::refusal(TicketRefusal::Malformed(
                "a chained round of no steps",
            )));
        }
        let newest = self.flights.back();
        let mut steps: Vec<ChainedStep> = Vec::with_capacity(asks.len());
        for ask in asks {
            let seat = seat(ask.slot)?;
            if steps.iter().any(|step| step.seat == seat) {
                return Err(E::refusal(TicketRefusal::Malformed(
                    "a chained round that names one seat twice",
                )));
            }
            let source = if ask.previous {
                let behind = newest.and_then(|flight| {
                    flight
                        .steps
                        .iter()
                        .enumerate()
                        .find(|(_, step)| step.seat == seat)
                        .map(|(row, step)| (row, step.reach))
                });
                let Some((row, reach)) = behind else {
                    return Err(E::refusal(TicketRefusal::Malformed(
                        "chained-no-previous: a previous pick behind no chained step of this seat",
                    )));
                };
                if ask.token != 0 || ask.position != reach {
                    return Err(E::refusal(TicketRefusal::Malformed(
                        "a chained step that does not continue where the step before it leaves its seat",
                    )));
                }
                Some(row)
            } else {
                if self.holds_seat(seat) {
                    return Err(E::refusal(TicketRefusal::InFlight(SEAT_HOLDS_A_ROUND)));
                }
                None
            };
            steps.push(ChainedStep {
                slot: ask.slot,
                seat,
                position: ask.position,
                reach: ask.position.saturating_add(1),
                source,
                token: if ask.previous { 0 } else { ask.token },
                sampled: ask.sampled,
            });
        }
        Ok(steps)
    }

    /// **A ticket accepted on the device** (`Ok`), or one whose pass failed at its submission (`Err`, answered at its
    /// collect).
    pub fn start(
        &mut self,
        key: TicketKey,
        word: ChainedWord,
        steps: Vec<ChainedStep>,
        submitted: Result<F, E::Refusal>,
    ) {
        self.flights.push_back(ChainedFlight {
            key,
            word,
            steps,
            waits_behind: false,
            state: match submitted {
                Ok(flight) => ChainedState::Device(flight),
                Err(refusal) => ChainedState::Failed(refusal),
            },
        });
    }

    /// **Completes every pass still on the device into the model's staging**, oldest first, so the engine is free for
    /// a word that needs it; a pass that fails fails every ticket behind it. `complete` waits for the oldest pass on
    /// the device and answers its records.
    pub fn settle(
        &mut self,
        mut complete: impl FnMut(F) -> io::Result<(Vec<ChainedPick>, Duration)>,
        refusal: impl Fn(&io::Error) -> E::Refusal,
    ) {
        let mut failed = false;
        for flight in &mut self.flights {
            // a call that waits on the device for its side rows (ABI 79) stays there, and so does every call behind it:
            // its rows are staged once the call before it is collected, and only that lets it complete
            if flight.waits_behind && matches!(flight.state, ChainedState::Device(_)) {
                break;
            }
            let state = std::mem::replace(
                &mut flight.state,
                ChainedState::Failed(E::refusal(TicketRefusal::InFlight("settling"))),
            );
            flight.state = match (state, failed) {
                (ChainedState::Device(on_device), false) => match complete(on_device) {
                    Ok((records, elapsed)) => ChainedState::Staged(records, elapsed),
                    Err(error) => {
                        failed = true;
                        ChainedState::Failed(refusal(&error))
                    }
                },
                (ChainedState::Device(_), true) => {
                    ChainedState::Failed(E::refusal(TicketRefusal::BehindAFailedRound))
                }
                (other, _) => other,
            };
        }
    }

    /// **What `poll_step` answers of `key`** without waiting: `done` asks the device whether the pass at that place of
    /// the flight queue has completed. `None` when `key` is not live here.
    pub fn poll(
        &self,
        key: TicketKey,
        done: impl FnOnce(usize) -> io::Result<bool>,
        refusal: impl FnOnce(&io::Error) -> E::Refusal,
    ) -> Option<StepPoll> {
        let (at, flight) = self
            .flights
            .iter()
            .enumerate()
            .find(|(_, flight)| flight.key == key)?;
        Some(match &flight.state {
            ChainedState::Device(_) => match done(at) {
                Ok(true) => StepPoll::Done,
                Ok(false) => StepPoll::Pending,
                Err(error) => StepPoll::Failed(E::status(&refusal(&error))),
            },
            ChainedState::Staged(..) => StepPoll::Done,
            ChainedState::Failed(refusal) => StepPoll::Failed(E::status(refusal)),
        })
    }

    /// **`collect_step_greedy` or `collect_step_picks` of `key`**: the oldest ticket only, collected by the word that
    /// matches the one that enqueued it (`word`), and destinations of one record
    /// a step of each kind, `greedy` for its greedy steps and `sampled` for its sampled ones (a refusal of either leaves
    /// the ticket live), then its pass waited for (`complete`) or its staged records taken, each record of its step's
    /// kind, a row whose source pick was no token answered the no-token record of its kind (every other row its own
    /// pick), and the ticket retired whatever it answers. A ticket that failed fails every ticket behind it.
    ///
    /// # Errors
    /// `INVALID` for a ticket that is not the oldest, the other word's collect, or destinations that are not its kinds'
    /// records; the pass's own
    /// refusal, or the device's for a round behind a failed one.
    pub fn collect(
        &mut self,
        key: TicketKey,
        word: ChainedWord,
        greedy: &mut [GreedyPickRepr],
        sampled: &mut [SampledPickRepr],
        complete: impl FnOnce(F) -> io::Result<(Vec<ChainedPick>, Duration)>,
        refusal: impl FnOnce(&io::Error) -> E::Refusal,
    ) -> Result<ChainedCollected, E::Refusal> {
        let Some(front) = self.flights.front() else {
            return Err(E::refusal(TicketRefusal::Malformed(
                "a chained collect of a ticket this model does not hold",
            )));
        };
        if front.key != key {
            return Err(E::refusal(TicketRefusal::Malformed(
                "the oldest chained round of this model is collected first",
            )));
        }
        if front.word != word {
            return Err(E::refusal(TicketRefusal::Malformed(
                "a chained round is collected by the word that matches the one that enqueued it",
            )));
        }
        let sampled_steps = front.steps.iter().filter(|step| step.sampled).count();
        if greedy.len() != front.steps.len() - sampled_steps || sampled.len() != sampled_steps {
            return Err(E::refusal(TicketRefusal::Malformed(
                "chained collect destinations that are not one record a step of its kind",
            )));
        }
        let Some(flight) = self.flights.pop_front() else {
            return Err(E::refusal(TicketRefusal::Malformed(
                "a chained collect of a ticket this model does not hold",
            )));
        };
        let answered = match flight.state {
            ChainedState::Device(on_device) => complete(on_device).map_err(|error| refusal(&error)),
            ChainedState::Staged(records, elapsed) => Ok((records, elapsed)),
            ChainedState::Failed(failed) => Err(failed),
        };
        let (mut records, elapsed) = match answered {
            Ok(answered)
                if answered.0.len() == flight.steps.len()
                    && flight
                        .steps
                        .iter()
                        .zip(&answered.0)
                        .all(|(step, record)| step.sampled == record.is_sampled()) =>
            {
                answered
            }
            Ok(_) => return Err(self.fail_behind(E::refusal(TicketRefusal::RecordCount))),
            Err(failed) => return Err(self.fail_behind(failed)),
        };
        for (step, record) in flight.steps.iter().zip(records.iter_mut()) {
            if step.source.is_some()
                && self
                    .collected
                    .iter()
                    .find(|(seat, _)| *seat == step.seat)
                    .is_some_and(|(_, token)| *token == GreedyPickRepr::NONE_TOKEN)
            {
                *record = no_token_record(step.sampled);
            }
        }
        self.collected = flight
            .steps
            .iter()
            .zip(&records)
            .map(|(step, record)| (step.seat, record.token()))
            .collect();
        // the kinds were held against the steps above, so each destination takes exactly its kind's records
        let (mut greedy, mut sampled) = (greedy.iter_mut(), sampled.iter_mut());
        for record in &records {
            match record {
                ChainedPick::Greedy(pick) => {
                    if let Some(slot) = greedy.next() {
                        *slot = *pick;
                    }
                }
                ChainedPick::Sampled(pick) => {
                    if let Some(slot) = sampled.next() {
                        *slot = *pick;
                    }
                }
            }
        }
        Ok(ChainedCollected {
            steps: flight.steps,
            elapsed,
        })
    }

    /// **The keys of the side rows the host stages behind the call of ticket `ticket`** (ABI 79, group 50 `stage_side_rows_behind`), one
    /// a step in step order, admitted before any effect: `key` is the oldest live call (the call its steps read the picks
    /// of was collected), still on the device, and not staged before. A step that reads the previous pick is keyed by the
    /// pick collected for its seat, and takes no row (`None`) where that pick was no token; a step the host gave its
    /// token is keyed by it. Each key's slot is the step's slot, its position the step's position.
    ///
    /// # Errors
    /// `INVALID` for a ticket that is not the oldest live one, one completed, failed or staged already, or a step whose
    /// seat's pick was not collected.
    pub fn side_rows_behind(
        &self,
        ticket: u64,
    ) -> Result<Vec<Option<tenta_device::plugin::repr::SideRowKey>>, E::Refusal> {
        let malformed = |why: &'static str| E::refusal(TicketRefusal::Malformed(why));
        // the word names its call by the host's ticket (the key's second word): the workspace names the model
        let Some(front) = self.flights.front().filter(|front| front.key.1 == ticket) else {
            return Err(malformed(
                "side rows are staged behind the oldest live chained call only",
            ));
        };
        if !front.waits_behind || !matches!(front.state, ChainedState::Device(_)) {
            return Err(malformed(
                "side rows behind a chained call that is no longer waiting for them",
            ));
        }
        front
            .steps
            .iter()
            .map(|step| {
                let token = match step.source {
                    None => step.token,
                    Some(_) => self
                        .collected
                        .iter()
                        .find(|(seat, _)| *seat == step.seat)
                        .map(|(_, token)| *token)
                        .ok_or_else(|| {
                            malformed("side rows behind a step whose seat's pick was not collected")
                        })?,
                };
                Ok((token != GreedyPickRepr::NONE_TOKEN).then_some(
                    tenta_device::plugin::repr::SideRowKey {
                        slot: step.slot,
                        token,
                        position: step.position,
                    },
                ))
            })
            .collect()
    }

    /// **Whether the oldest chained call, `key`, waits for side rows none of its steps takes** (ABI 79): every step reads
    /// a source pick that was no token, so [`Self::side_rows_behind`] keys each by nothing (the review of `9edf74d9b`: a
    /// pick with no candidate is one). No stage crosses for it (a stage carries one row at least), so the backend lets its
    /// pass go on at its collect on the rows of no token a mixed stage leaves its no-token steps (zeros), every rank of a
    /// group alike, marks it staged ([`Self::mark_staged_behind`]) and completes it, and [`Self::collect`] answers each of
    /// its steps the no-token record. `false` for any other call: one whose rows a step still wants and that was never
    /// staged fails at its collect, as before.
    #[must_use]
    pub fn behind_takes_no_row(&self, key: TicketKey) -> bool {
        self.flights.front().is_some_and(|front| front.key == key)
            && self
                .side_rows_behind(key.1)
                .is_ok_and(|keys| !keys.is_empty() && keys.iter().all(Option::is_none))
    }

    /// **Marks the call of `key` as one that waits on the device for its side rows** (ABI 79), right after its
    /// [`Self::start`]: [`Self::settle`] leaves it and every call behind it on the device until
    /// [`Self::mark_staged_behind`].
    pub fn await_side_rows(&mut self, key: TicketKey) {
        if let Some(flight) = self
            .flights
            .iter_mut()
            .rev()
            .find(|flight| flight.key == key)
        {
            flight.waits_behind = true;
        }
    }

    /// **Marks the side rows of ticket `ticket`'s call staged behind it** (ABI 79), once the backend took them.
    pub fn mark_staged_behind(&mut self, ticket: u64) {
        if let Some(flight) = self
            .flights
            .iter_mut()
            .find(|flight| flight.key.1 == ticket)
        {
            flight.waits_behind = false;
        }
    }

    /// Fails every ticket behind a failed one, and answers the failure.
    fn fail_behind(&mut self, refusal: E::Refusal) -> E::Refusal {
        for behind in &mut self.flights {
            if matches!(
                behind.state,
                ChainedState::Device(_) | ChainedState::Staged(..)
            ) {
                behind.state = ChainedState::Failed(E::refusal(TicketRefusal::BehindAFailedRound));
            }
        }
        self.collected.clear();
        refusal
    }

    /// The seats `key`'s steps name, when it is live here.
    #[must_use]
    pub fn seats_of(&self, key: TicketKey) -> Option<Vec<usize>> {
        self.flights
            .iter()
            .find(|flight| flight.key == key)
            .map(|flight| flight.steps.iter().map(|step| step.seat).collect())
    }

    /// **Forgets `key`'s ticket** (a collect the plugin refused before the model was reached, or a model closed): every
    /// pass on the device is completed first, so nothing it reads is reused under it, and the answer is dropped. The
    /// seats of the forgotten ticket are answered.
    pub fn abandon(
        &mut self,
        key: TicketKey,
        complete: impl FnMut(F) -> io::Result<(Vec<ChainedPick>, Duration)>,
    ) -> Vec<usize> {
        if !self.holds(key) {
            return Vec::new();
        }
        self.settle(complete, |_| {
            E::refusal(TicketRefusal::InFlight("abandoned"))
        });
        let mut seats = Vec::new();
        self.flights.retain(|flight| {
            if flight.key == key {
                seats.extend(flight.steps.iter().map(|step| step.seat));
                false
            } else {
                true
            }
        });
        self.collected.clear();
        seats
    }
}
