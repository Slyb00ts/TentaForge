// =============================================================================
// File: async_step.rs
// Description: The CPU backend's side of ABI 36 group 35 (ADR-0064): `enqueue_step_rows`, `enqueue_encode_features`, `poll_step` and `collect_step`, completed inside the enqueue. The step runs on the calling thread before the enqueue returns and its rows wait in the ticket; `poll_step` answers `DONE` at once and `collect_step` copies the rows out and retires the ticket.
// Example: let written = async_step::collect(executable, ticket, &mut rows, &mut presence)?;
// =============================================================================

//! **Why complete-inside-enqueue** (`max_in_flight` 1): the CPU's step runs on the very threads a
//! host would overlap its own work with, so a split between accepting and answering overlaps
//! nothing; the group is declared so that every backend answers the host's one driver, never to
//! promise a speed-up. The words keep the contract: every input is copied, a live ticket is
//! refused `INVALID` before any effect, a second ticket of the executable while one is live is
//! `BUSY` (the declared `max_in_flight` 1), a failed ticket answers the synchronous word's refusal
//! at collect, and a collect retires its ticket.
//!
//! **The book is the shared runtime's** (`tenta_pool_runtime::tickets`, ADR-0069 step 5): the CPU
//! states its refusals ([`CpuTickets`]) and its staged answers ([`CpuStaged`]), every ticket staged at
//! its enqueue. Until it moved, the CPU admitted by seat and held no limit an executable, so a second
//! ticket of one executable over other seats was accepted against its declared `max_in_flight` 1;
//! it is `BUSY` now (the coordinator's ruling of 2026-11-22).

use crate::encoder_load::CpuResidentError;
use std::sync::{LazyLock, Mutex};
use tenta_device::plugin::repr::{
    BatchedStepRepr, ExecutableHandle, FeatureWindowInput, SeatContextRepr, StepStateRepr,
};
use tenta_device::plugin::status::Status;
use tenta_pool_runtime::tickets::{
    StepPoll, TicketAnswer, TicketBook, TicketErrors, TicketLimits, TicketRefusal,
};

/// **The CPU's refusals, as the shared book speaks them**: a status, which a ticket's refusal already is.
#[derive(Debug)]
pub(crate) struct CpuTickets;

impl TicketErrors for CpuTickets {
    type Refusal = Status;

    fn refusal(refusal: TicketRefusal) -> Status {
        match refusal {
            TicketRefusal::InFlight(_) => Status::BUSY,
            TicketRefusal::Malformed(_)
            | TicketRefusal::BehindAFailedRound
            | TicketRefusal::RecordCount => Status::INVALID,
        }
    }

    fn status(refusal: &Status) -> Status {
        *refusal
    }
}

/// What a finished ticket holds (every one staged at its enqueue).
#[derive(Debug)]
pub(crate) enum CpuStaged {
    /// The rows of a step word, one a step, and the presence bytes.
    Rows {
        rows: Vec<Vec<f32>>,
        presence: Vec<u8>,
    },
    /// The cross positions an encode left.
    Encoded(u64),
}

/// **What the CPU holds in flight on one executable**: one ticket (its declared `max_in_flight`), and no chained round
/// (group 41 absent).
const CPU_TICKET_LIMITS: TicketLimits = TicketLimits {
    plain: 1,
    chained: 0,
};

static TICKETS: LazyLock<Mutex<TicketBook<CpuTickets, CpuStaged>>> =
    LazyLock::new(|| Mutex::new(TicketBook::new(CPU_TICKET_LIMITS)));

fn tickets() -> std::sync::MutexGuard<'static, TicketBook<CpuTickets, CpuStaged>> {
    TICKETS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// **Whether a new ticket may be accepted**, before any effect: a live number `INVALID`, a second live ticket of the
/// executable `BUSY`.
fn admit_enqueue(executable: ExecutableHandle, ticket: u64) -> Result<(), CpuResidentError> {
    tickets()
        .admit((executable.0.raw, ticket))
        .map_err(|status| {
            if status == Status::BUSY {
                CpuResidentError::step_in_flight()
            } else {
                CpuResidentError::invalid_unrecorded("a ticket the book refuses")
            }
        })
}

/// The ticket's answer as the book holds it: staged, or the synchronous word's refusal.
fn answer_of(result: Result<CpuStaged, CpuResidentError>) -> TicketAnswer<Status, CpuStaged> {
    match result {
        Ok(staged) => TicketAnswer::Staged(staged),
        Err(error) => TicketAnswer::Failed(error.status()),
    }
}

/// **`enqueue_step_rows`**: the step of every named seat, run now, its rows kept under `ticket`.
pub(crate) fn enqueue_step(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    steps: &[BatchedStepRepr],
    ticket: u64,
) -> Result<(), CpuResidentError> {
    admit_enqueue(executable, ticket)?;
    let (speech, width) = crate::greedy_rows::kind_and_width(
        seat,
        tenta_device::plugin::groups::GroupFunction::EnqueueStepRows,
    )?;
    let mut rows = vec![vec![0.0_f32; width]; steps.len()];
    let mut presence = vec![0_u8; steps.len()];
    let result = {
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        if speech {
            crate::whisper_resident::step_rows(executable, seat, steps, &mut views, &mut presence)
        } else {
            crate::hybrid_words::step_rows(executable, seat, steps, &mut views, &mut presence)
        }
    };
    let answer = answer_of(result.map(|_| CpuStaged::Rows { rows, presence }));
    tickets().insert((executable.0.raw, ticket), answer);
    Ok(())
}

/// **`enqueue_encode_features`**: the encode of one window, run now, its cross positions kept under `ticket`.
pub(crate) fn enqueue_encode(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    window: &FeatureWindowInput<'_>,
    vision: bool,
    ticket: u64,
) -> Result<(), CpuResidentError> {
    admit_enqueue(executable, ticket)?;
    let result: Result<u64, CpuResidentError> = if vision {
        crate::vision_resident::encode_features(executable, seat, window)
    } else {
        crate::whisper_resident::encode_features(executable, seat, window)
    };
    let answer = answer_of(result.map(CpuStaged::Encoded));
    tickets().insert((executable.0.raw, ticket), answer);
    Ok(())
}

/// **`poll_step`**: `DONE` or `FAILED(status)` at once; a ticket nobody holds is `INVALID`. Never retires the ticket.
pub(crate) fn poll(executable: ExecutableHandle, ticket: u64) -> Result<StepStateRepr, Status> {
    // every ticket is staged at its enqueue, so none is on a model
    Ok(
        match tickets().poll((executable.0.raw, ticket), |_| None)? {
            StepPoll::Failed(status) => StepStateRepr::failed(status.0),
            StepPoll::Done | StepPoll::Pending => StepStateRepr::done(),
        },
    )
}

/// **`collect_step`**: a step ticket's rows into the caller's destinations and its presence bytes, an encode ticket's positions; the ticket is retired. A failed ticket answers the
/// synchronous word's refusal; destinations of the wrong shape are `INVALID` and leave the ticket live.
pub(crate) fn collect(
    executable: ExecutableHandle,
    ticket: u64,
    destinations: &mut [&mut [f32]],
    presence: &mut [u8],
) -> Result<u64, Status> {
    let mut book = tickets();
    let key = (executable.0.raw, ticket);
    let written = match book.get(key).ok_or(Status::INVALID)? {
        TicketAnswer::Failed(status) => {
            let status = *status;
            book.remove(key);
            return Err(status);
        }
        TicketAnswer::OnModel(_) | TicketAnswer::Chained(_) => return Err(Status::INVALID),
        TicketAnswer::Staged(CpuStaged::Encoded(positions)) => {
            if !destinations.is_empty() || !presence.is_empty() {
                return Err(Status::INVALID);
            }
            *positions
        }
        TicketAnswer::Staged(CpuStaged::Rows {
            rows,
            presence: marks,
        }) => {
            if destinations.len() != rows.len()
                || presence.len() != marks.len()
                || destinations
                    .iter()
                    .zip(rows)
                    .any(|(to, from)| to.len() != from.len())
            {
                return Err(Status::INVALID);
            }
            for (to, from) in destinations.iter_mut().zip(rows) {
                to.copy_from_slice(from);
            }
            presence.copy_from_slice(marks);
            rows.len() as u64
        }
    };
    book.remove(key);
    Ok(written)
}
