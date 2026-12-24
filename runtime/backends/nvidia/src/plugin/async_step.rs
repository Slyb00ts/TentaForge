// =============================================================================
// File: async_step.rs
// Description: ABI 36 group 35 `AsyncStep` on NVIDIA (ADR-0064): `enqueue_step_rows` submits a decode round on the
//              card's stream and returns, `poll_step` asks the pass's event without waiting, `collect_step` waits and
//              writes the rows of `step_rows`; `enqueue_encode_features` runs the encode at enqueue. The step in
//              flight lives on the model (`serving::flight`); the plugin keeps the ticket book, which is the shared
//              runtime's (`tenta_pool_runtime::tickets`, ADR-0069 step 5): NVIDIA's side here is its refusals' words,
//              its limits and its staged answer (an encode's cross positions).
// Example: let table = async_step::async_step_table();
// =============================================================================

//! **The tickets.** A live ticket is `(executable, number)` in [`Models::tickets`](crate::plugin::models) (the shared
//! [`TicketBook`] under [`NVIDIA_TICKET_LIMITS`]), and says where its answer is: a decode step on its model (a plain step
//! holds the engine's one set of scratch: one live ticket on the executable; the chained greedy rounds of group 41 are the
//! exception, two), or an encode's cross positions, the encode having run at enqueue. A ticket on a model names it by its
//! raw handle; its cell is read from the map when the word runs, so a released model answers as one with no cell. **No lock is held across
//! the device work**: an enqueue returns with the model's lock released, a poll reads the pass's event under it, a collect
//! waits as a step word does. A model whose engine cannot leave a pass on the card (a tensor group, a drafter, a
//! tower) runs the step inside the enqueue, which the group's contract allows.

use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::ffi;
use crate::plugin::model_tables::admitted;
use crate::plugin::models::{LiveTicket, models};
use tenta_device::plugin::api::AsyncStepApi;
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    BatchedStepRepr, ExecutableHandle, FeatureWindowRepr, MutSliceRepr, SeatContextRepr, SliceRepr,
    StepStateRepr,
};
use tenta_device::plugin::status::Status;
use tenta_pool_runtime::tickets::{
    StepPoll, TicketAnswer, TicketBook, TicketErrors, TicketLimits, TicketRefusal,
};

/// **What NVIDIA's engines hold in flight on one executable**: a plain step owns the engine's one set of scratch and row
/// buffers, so one pass; the chained greedy rounds of ABI 44 group 41 are two (the first round and the second reading its
/// picks from the first's pick slot on the card), as the capability row declares for a text decoder (`max_in_flight` 2).
pub(crate) const NVIDIA_TICKET_LIMITS: TicketLimits = TicketLimits {
    plain: 1,
    chained: 2,
};

/// **NVIDIA's refusals, as the shared book speaks them**: every text NVIDIA's own book answered, byte for byte, so the
/// group 39 records (`a step is in flight: ..`, the invalid calls' sentences) are the ones its words always wrote.
#[derive(Debug)]
pub(crate) struct NvidiaTickets;

impl TicketErrors for NvidiaTickets {
    type Refusal = NvidiaRefusal;

    fn refusal(refusal: TicketRefusal) -> NvidiaRefusal {
        match refusal {
            // a wait on a live step is recorded by the contract's name (`a step is in flight: <name>`), which a
            // host matches whole; the book's other in-flight ends keep its words
            TicketRefusal::InFlight(text) => {
                NvidiaRefusal::StepInFlight(refusal.waits_on().unwrap_or(text))
            }
            TicketRefusal::Malformed("a chained round of no steps") => NvidiaRefusal::Empty,
            TicketRefusal::Malformed(text) => NvidiaRefusal::InvalidCall(match text {
                "collect_step of a ticket this model does not hold"
                | "a chained collect of a ticket this model does not hold" => {
                    "a ticket this model holds"
                }
                "collect_step destinations that are not one vocabulary row and one presence byte per step" => {
                    "one vocabulary-wide row and one mark a step"
                }
                "a chained round that names one seat twice" => "a batch that names one seat twice",
                "chained-no-previous: a previous pick behind no chained step of this seat" => {
                    "a previous pick behind no chained step of this seat"
                }
                "a chained step that does not continue where the step before it leaves its seat" => {
                    "a chained step that does not continue where the first leaves its seat"
                }
                "the oldest chained round of this model is collected first" => {
                    "the oldest chained ticket of this model is collected first"
                }
                "chained collect destinations that are not one record a step of its kind" => {
                    "one record a chained step"
                }
                other => other,
            }),
            // the round ahead failed on the card: the pick's own driver refusal, as NVIDIA's book answered it
            TicketRefusal::BehindAFailedRound => NvidiaRefusal::Driver {
                call: "engine-pick",
                code: -1,
            },
            TicketRefusal::RecordCount => {
                NvidiaRefusal::InvalidCall("a pass that answered another count")
            }
        }
    }

    fn status(refusal: &NvidiaRefusal) -> Status {
        refusal.status()
    }
}

/// **Every live ticket of this plugin instance** (the shared [`TicketBook`] under [`NVIDIA_TICKET_LIMITS`]); a ticket
/// staged at enqueue is an encode's cross positions.
pub(crate) struct NvidiaTicketBook(pub(crate) TicketBook<NvidiaTickets, u64>);

impl Default for NvidiaTicketBook {
    fn default() -> Self {
        Self(TicketBook::new(NVIDIA_TICKET_LIMITS))
    }
}

/// **What NVIDIA's enqueue answers for the shared book's admission**, NVIDIA's own sentences: a number live on the
/// executable `INVALID`, a ticket the executable cannot hold now `BUSY`.
pub(crate) fn ticket_refusal(status: Status) -> NvidiaRefusal {
    if status == Status::BUSY {
        NvidiaRefusal::StepInFlight("this executable holds its tickets; collect one first")
    } else {
        NvidiaRefusal::InvalidCall("a ticket number live on this executable")
    }
}

fn finish_unit(result: NvidiaResult<()>) -> Status {
    match result {
        Ok(()) => Status::OK,
        Err(refusal) => refusal.cross(),
    }
}

/// `enqueue_step_rows` (function 510): the steps copied, admitted as `step_rows` admits them, the pool's blocks mapped
/// and the pass left on the card where the model's engine can leave it.
extern "C" fn enqueue_step_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    ticket: u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let Ok(steps) = core_ffi::read_slice(GroupFunction::EnqueueStepRows, steps) else {
            return Status::INVALID;
        };
        if steps.is_empty() {
            return Status::INVALID;
        }
        finish_unit(enqueue_steps(executable, &seat, &steps, ticket))
    })
}

fn enqueue_steps(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    steps: &[BatchedStepRepr],
    ticket: u64,
) -> NvidiaResult<()> {
    let function = GroupFunction::EnqueueStepRows;
    admitted(function)?;
    let key = (executable.0.raw, ticket);
    let cell = {
        let mut state = models();
        state.admit_ticket(key, false)?;
        let dev = state.device_of_model(seat.model)?;
        state.admit_binding(executable, seat)?;
        state.served(&dev, seat, function)?
    };
    // nothing is in flight to settle first: a model holding a ticket answers `BUSY` before it touches its engine
    cell.with_unsettled(|served| served.enqueue_rows(key, steps))?;
    models().note_ticket(key, TicketAnswer::OnModel(seat.model.0.raw));
    Ok(())
}

/// `enqueue_encode_features` (function 511): the encode runs here, complete on return (the contract allows it), and its
/// positions are kept for the collect.
extern "C" fn enqueue_encode_features(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    window: *const FeatureWindowRepr,
    ticket: u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let (Some(seat), Some(window)) = (ffi::read_in(seat), ffi::read_in(window)) else {
            return Status::INVALID;
        };
        // a queued window carries no cut budget (ABI 91)
        if window.admit().is_err() || window.cut_ms() != 0 {
            return Status::INVALID;
        }
        let Ok(values) =
            core_ffi::read_slice(GroupFunction::EnqueueEncodeFeatures, window.frames_data)
        else {
            return Status::INVALID;
        };
        finish_unit((|| {
            admitted(GroupFunction::EnqueueEncodeFeatures)?;
            let key = (executable.0.raw, ticket);
            models().admit_ticket(key, false)?;
            let positions = crate::plugin::speech::run_encode(
                GroupFunction::EnqueueEncodeFeatures,
                executable,
                &seat,
                &window,
                &values,
            )?;
            models().note_ticket(key, TicketAnswer::Staged(positions));
            Ok(())
        })())
    })
}

/// `poll_step` (function 512): never waits and never retires the ticket.
extern "C" fn poll_step(
    executable: ExecutableHandle,
    ticket: u64,
    out: *mut StepStateRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let polled = (|| {
            admitted(GroupFunction::PollStep)?;
            let key = (executable.0.raw, ticket);
            // the map's lock is not held while the model's is taken: where the answer is is read first
            let live = models().ticket(key);
            match live {
                None => Err(NvidiaRefusal::InvalidCall(
                    "a ticket live on this executable",
                )),
                Some(LiveTicket::Staged(_)) => Ok(StepPoll::Done),
                Some(LiveTicket::Failed(status)) => Ok(StepPoll::Failed(status)),
                Some(LiveTicket::OnModel(cell) | LiveTicket::Chained(cell)) => Ok(cell
                    .and_then(|cell| {
                        cell.with_unsettled(|served| Ok(served.poll_flight(key)))
                            .ok()
                            .flatten()
                    })
                    // a released model, or a ticket dropped with its executable: failed as a closed one is
                    .unwrap_or(StepPoll::Failed(
                        tenta_pool_runtime::tickets::RELEASED_MODEL,
                    ))),
            }
        })();
        let state = match polled {
            Err(refusal) => return refusal.cross(),
            Ok(StepPoll::Pending) => StepStateRepr::pending(),
            Ok(StepPoll::Done) => StepStateRepr::done(),
            Ok(StepPoll::Failed(status)) => StepStateRepr::failed(status.0),
        };
        if ffi::write_out(out, state) {
            Status::OK
        } else {
            Status::INVALID
        }
    })
}

/// `collect_step` (function 513): waits for the ticket, writes the rows and presence bytes of `step_rows` (or an
/// encode's cross positions, with no destinations), then retires it. A destination of the wrong shape is refused and
/// leaves the ticket live.
extern "C" fn collect_step(
    executable: ExecutableHandle,
    ticket: u64,
    rows: SliceRepr<MutSliceRepr<f32>>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Ok(destinations) = core_ffi::read_slice(GroupFunction::CollectStep, rows) else {
            return Status::INVALID;
        };
        let collected = if destinations.is_empty() && presence.len == 0 {
            collect(executable, ticket, &mut [], &mut [])
        } else {
            let Some(Some(collected)) = ffi::with_out_rows(&destinations, |words| {
                ffi::with_out_slice(presence, |marks| collect(executable, ticket, words, marks))
            }) else {
                return Status::INVALID;
            };
            collected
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
    rows: &mut [&mut [f32]],
    marks: &mut [u8],
) -> NvidiaResult<u64> {
    admitted(GroupFunction::CollectStep)?;
    let key = (executable.0.raw, ticket);
    // the map's lock is not held while the model's is taken: where the answer is is read first
    let live = models().ticket(key);
    match live {
        None => Err(NvidiaRefusal::InvalidCall(
            "a ticket live on this executable",
        )),
        Some(LiveTicket::Staged(positions)) => {
            if !rows.is_empty() || !marks.is_empty() {
                return Err(NvidiaRefusal::InvalidCall(
                    "an encode ticket carries no rows",
                ));
            }
            models().retire_ticket(key);
            Ok(positions)
        }
        Some(LiveTicket::Failed(_)) => match models().retire_ticket(key) {
            Some(TicketAnswer::Failed(refusal)) => Err(refusal),
            _ => Err(NvidiaRefusal::InvalidCall(
                "a ticket live on this executable",
            )),
        },
        Some(LiveTicket::Chained(_)) => Err(NvidiaRefusal::InvalidCall(
            "a ticket of the chained greedy word",
        )),
        Some(LiveTicket::OnModel(cell)) => {
            // a released model: the ticket is collected as failed
            let Some(cell) = cell else {
                models().retire_ticket(key);
                return Err(NvidiaRefusal::TicketCancelled("its model was released"));
            };
            // the pass is waited for with the model's lock held, as a step word is; the map's lock is not
            let collected = cell.with_unsettled(|served| {
                let answer = served.collect_flight(key, rows, marks);
                Ok((answer, served.is_flight(key)))
            });
            let (answer, still_live) = match collected {
                Ok(pair) => pair,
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
    }
}

/// The group's four words.
#[must_use]
pub(crate) fn async_step_table() -> AsyncStepApi {
    AsyncStepApi {
        struct_size: std::mem::size_of::<AsyncStepApi>(),
        enqueue_step_rows: Some(enqueue_step_rows),
        enqueue_encode_features: Some(enqueue_encode_features),
        poll_step: Some(poll_step),
        collect_step: Some(collect_step),
    }
}

#[cfg(test)]
mod tests {
    //! NVIDIA's words of the shared book's refusals and admission (the book's own rules are
    //! `tenta_pool_runtime::tickets`' tests).
    use super::*;
    use std::io;
    use std::time::Duration;
    use tenta_device::plugin::repr::GreedyPickRepr;
    use tenta_pool_runtime::tickets::{CHAINED_ROUND_IN_FLIGHT, STEP_IN_FLIGHT};
    use tenta_pool_runtime::tickets::{
        ChainedAsk, ChainedPick, ChainedRounds, ChainedWord, FlightSlot,
    };

    fn given(slot: u32, token: u32, position: u64) -> ChainedAsk {
        ChainedAsk {
            slot,
            token,
            position,
            previous: false,
            sampled: false,
        }
    }

    fn previous(slot: u32, position: u64) -> ChainedAsk {
        ChainedAsk {
            slot,
            token: 0,
            position,
            previous: true,
            sampled: false,
        }
    }

    fn seat(slot: u32) -> NvidiaResult<usize> {
        Ok(slot as usize)
    }

    fn finish(records: usize) -> io::Result<(Vec<ChainedPick>, Duration)> {
        Ok((
            vec![ChainedPick::Greedy(GreedyPickRepr::default()); records],
            Duration::ZERO,
        ))
    }

    /// **Every refusal the shared book answers is NVIDIA's own sentence**, the variant and the text NVIDIA's book wrote
    /// (so the group 39 record and the status are unchanged): driven through the book's own words, plain and chained,
    /// and the admission's two statuses.
    ///
    /// **Mutation.** Drop any arm of [`NvidiaTickets::refusal`]'s translation, or swap the admission's two words: the
    /// shared text or the other sentence answers and this fails.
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
            let refusal = NvidiaTickets::refusal(TicketRefusal::InFlight(book));
            assert_eq!(refusal, NvidiaRefusal::StepInFlight(name));
            assert_eq!(refusal.to_string(), format!("a step is in flight: {name}"));
        }
    }

    #[test]
    fn the_books_refusals_are_nvidias_words() {
        // the plain step's collect
        let mut slot: FlightSlot<(), NvidiaTickets> = FlightSlot::default();
        slot.start((1, 1), vec![(0, 5, 3)], vec![0], 4, Ok(()));
        let complete = |(), _: &mut [&mut [f32]]| Ok(Duration::ZERO);
        let device = |_: &io::Error| NvidiaRefusal::Empty;
        assert_eq!(
            slot.collect((1, 2), &mut [], &mut [], complete, device),
            Err(NvidiaRefusal::InvalidCall("a ticket this model holds"))
        );
        assert_eq!(
            slot.collect((1, 1), &mut [], &mut [], complete, device),
            Err(NvidiaRefusal::InvalidCall(
                "one vocabulary-wide row and one mark a step"
            ))
        );
        assert_eq!(
            slot.admit(),
            Err(NvidiaRefusal::StepInFlight(STEP_IN_FLIGHT))
        );
        // the chained rounds' plan
        let mut rounds: ChainedRounds<usize, NvidiaTickets> =
            ChainedRounds::new(NVIDIA_TICKET_LIMITS.chained);
        assert_eq!(rounds.plan(&[], seat), Err(NvidiaRefusal::Empty));
        assert_eq!(
            rounds.plan(&[previous(0, 4)], seat),
            Err(NvidiaRefusal::InvalidCall(
                "a previous pick behind no chained step of this seat"
            ))
        );
        assert_eq!(
            rounds.plan(&[given(0, 1, 4), given(0, 2, 4)], seat),
            Err(NvidiaRefusal::InvalidCall(
                "a batch that names one seat twice"
            ))
        );
        let steps = rounds.plan(&[given(0, 1, 4)], seat).expect("a round");
        rounds.start((1, 1), ChainedWord::Greedy, steps, Ok(1));
        assert_eq!(
            rounds.plan(&[previous(0, 7)], seat),
            Err(NvidiaRefusal::InvalidCall(
                "a chained step that does not continue where the first leaves its seat"
            ))
        );
        assert_eq!(
            rounds.plan(&[given(0, 1, 5)], seat),
            Err(NvidiaRefusal::StepInFlight(CHAINED_ROUND_IN_FLIGHT))
        );
        let steps = rounds.plan(&[previous(0, 5)], seat).expect("behind it");
        rounds.start((1, 2), ChainedWord::Greedy, steps, Ok(2));
        assert_eq!(
            rounds.plan(&[given(1, 1, 0)], seat),
            Err(NvidiaRefusal::StepInFlight(CHAINED_ROUND_IN_FLIGHT))
        );
        // the chained collect
        let mut one = [GreedyPickRepr::default(); 1];
        assert_eq!(
            rounds.collect(
                (1, 2),
                ChainedWord::Greedy,
                &mut one,
                &mut [],
                |_| finish(1),
                device
            ),
            Err(NvidiaRefusal::InvalidCall(
                "the oldest chained ticket of this model is collected first"
            ))
        );
        assert_eq!(
            rounds.collect(
                (1, 1),
                ChainedWord::Greedy,
                &mut [],
                &mut [],
                |_| finish(1),
                device
            ),
            Err(NvidiaRefusal::InvalidCall("one record a chained step"))
        );
        assert_eq!(
            rounds.collect(
                (1, 1),
                ChainedWord::Greedy,
                &mut one,
                &mut [],
                |_| finish(2),
                device
            ),
            Err(NvidiaRefusal::InvalidCall(
                "a pass that answered another count"
            ))
        );
        assert_eq!(
            rounds.collect(
                (1, 2),
                ChainedWord::Greedy,
                &mut one,
                &mut [],
                |_| finish(1),
                device
            ),
            Err(NvidiaRefusal::Driver {
                call: "engine-pick",
                code: -1
            }),
            "a round behind a failed one"
        );
        assert_eq!(
            rounds.collect(
                (1, 3),
                ChainedWord::Greedy,
                &mut one,
                &mut [],
                |_| finish(1),
                device
            ),
            Err(NvidiaRefusal::InvalidCall("a ticket this model holds"))
        );
        // the book's admission
        assert_eq!(
            ticket_refusal(Status::INVALID),
            NvidiaRefusal::InvalidCall("a ticket number live on this executable")
        );
        assert_eq!(
            ticket_refusal(Status::BUSY),
            NvidiaRefusal::StepInFlight("this executable holds its tickets; collect one first")
        );
        let mut book = NvidiaTicketBook::default();
        book.0.insert((1, 1), TicketAnswer::Staged(3));
        assert_eq!(book.0.admit((1, 1)), Err(Status::INVALID));
        assert_eq!(book.0.admit((1, 2)), Err(Status::BUSY));
        assert_eq!(book.0.admit_chained((1, 2)), Err(Status::BUSY));
        book.0.admit((2, 1)).expect("another executable's ticket");
    }
}
