// =============================================================================
// File: chained_greedy.rs
// Description: ABI 44 group 41 `ChainedGreedy` on NVIDIA (ADR-0013 amendments of 2026-11-06): `enqueue_step_greedy`
//              queues a greedy decode round of a one-card model behind the previous one, which it may read its tokens
//              from on the card (`PREVIOUS_PICK`), and `collect_step_greedy` waits for the oldest round and writes one
//              pick a step. The rounds in flight live on the model (`serving::chained`); the plugin keeps the ticket book.
// Example: let table = chained_greedy::chained_greedy_table();
// =============================================================================

//! **The tickets.** A chained ticket is `(executable, number)` in [`Models::tickets`](crate::plugin::models) (the shared
//! book), as a group 35 ticket is, and says its answer is on the model, named by its raw handle. An executable holds at most two (the second a
//! `PREVIOUS_PICK` round behind the first). `poll_step` (group 35) polls either word's ticket; `collect_step` of a chained
//! ticket is `INVALID`, as is this word's collect of any other. **No lock is held across the device work.**

use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::ffi;
use crate::plugin::model_tables::admitted;
use crate::plugin::models::{LiveTicket, models};
use tenta_device::plugin::api::ChainedGreedyApi;
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ChainedStepRepr, ExecutableHandle, GreedyPickRepr, MutSliceRepr, SeatContextRepr, SliceRepr,
};
use tenta_device::plugin::status::Status;
use tenta_pool_runtime::tickets::TicketAnswer;

/// `enqueue_step_greedy` (function 570): the steps copied, admitted, the pool's blocks mapped and the pass left on the
/// card behind the previous one. Every refusal has no effect.
extern "C" fn enqueue_step_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<ChainedStepRepr>,
    ticket: u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let Ok(steps) = core_ffi::read_slice(GroupFunction::EnqueueStepGreedy, steps) else {
            return Status::INVALID;
        };
        if steps.is_empty() {
            return Status::INVALID;
        }
        match enqueue(executable, &seat, &steps, ticket) {
            Ok(()) => Status::OK,
            Err(refusal) => refusal.cross(),
        }
    })
}

fn enqueue(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    steps: &[ChainedStepRepr],
    ticket: u64,
) -> NvidiaResult<()> {
    let function = GroupFunction::EnqueueStepGreedy;
    admitted(function)?;
    let key = (executable.0.raw, ticket);
    let cell = {
        let mut state = models();
        state.admit_ticket(key, true)?;
        let dev = state.device_of_model(seat.model)?;
        state.admit_binding(executable, seat)?;
        state.served(&dev, seat, function)?
    };
    // nothing else is in flight on this model to settle first: a model holding a plain ticket answers `BUSY` before it
    // touches its engine, and the chained rounds stay on the card
    cell.with_unsettled(|served| served.enqueue_chained(key, steps))?;
    models().note_ticket(key, TicketAnswer::Chained(seat.model.0.raw));
    Ok(())
}

/// `collect_step_greedy` (function 571): waits for the oldest round of the executable and writes one pick a step, then
/// retires the ticket. A destination of the wrong shape is refused and leaves the ticket live.
extern "C" fn collect_step_greedy(
    executable: ExecutableHandle,
    ticket: u64,
    answers: MutSliceRepr<GreedyPickRepr>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(collected) =
            ffi::with_out_values(answers, |records| collect(executable, ticket, records))
        else {
            return Status::INVALID;
        };
        match collected {
            Ok(delivered) if ffi::write_out(out, delivered) => Status::OK,
            Ok(_) => Status::INVALID,
            Err(refusal) => refusal.cross(),
        }
    })
}

fn collect(
    executable: ExecutableHandle,
    ticket: u64,
    records: &mut [GreedyPickRepr],
) -> NvidiaResult<u64> {
    admitted(GroupFunction::CollectStepGreedy)?;
    let key = (executable.0.raw, ticket);
    // the map's lock is not held while the model's is taken: where the answer is is read first
    let live = models().ticket(key);
    let Some(LiveTicket::Chained(cell)) = live else {
        return Err(NvidiaRefusal::InvalidCall(
            "a ticket of the chained greedy word live on this executable",
        ));
    };
    // a released model: the ticket is collected as failed
    let Some(cell) = cell else {
        models().retire_ticket(key);
        return Err(NvidiaRefusal::TicketCancelled("its model was released"));
    };
    // the pass is waited for with the model's lock held, as a step word is; the map's lock is not
    let collected = cell.with_unsettled(|served| {
        let answer = served.collect_chained(key, records);
        Ok((answer, served.is_chained(key)))
    });
    let (answer, still_live) = match collected {
        Ok(pair) => pair,
        // a released model: the ticket is collected as failed
        Err(NvidiaRefusal::UnknownHandle(_)) => {
            models().retire_ticket(key);
            return Err(NvidiaRefusal::TicketCancelled("its model was released"));
        }
        Err(refusal) => return Err(refusal),
    };
    if !still_live {
        models().retire_ticket(key);
    }
    answer
}

/// The group's two words.
#[must_use]
pub(crate) fn chained_greedy_table() -> ChainedGreedyApi {
    ChainedGreedyApi {
        struct_size: std::mem::size_of::<ChainedGreedyApi>(),
        enqueue_step_greedy: Some(enqueue_step_greedy),
        collect_step_greedy: Some(collect_step_greedy),
        // chained sampled picks (ABI 70) are not computed here: `chained-sampled` is undeclared
        enqueue_step_picks: None,
        collect_step_picks: None,
    }
}
