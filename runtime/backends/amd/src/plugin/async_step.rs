// =============================================================================
// File: async_step.rs
// Description: ABI 36 group 35 `AsyncStep` and ABI 44 group 41 `ChainedGreedy` on AMD (ADR-0064): AMD's side of the shared ticket book (`tenta_pool_runtime::tickets`, ADR-0069 step 5): its refusals' words, its staged answer and its limits; the book, a model's one step in flight and its chained rounds are the shared crate's.
// Example: let mut book: TicketBook<AmdTickets, AmdStaged> = TicketBook::new(AMD_TICKET_LIMITS); book.admit((executable, 7))?;
// =============================================================================

//! **What is in flight, and what owns what.**
//!
//! - **The engine** owns the pass on the card: its plan, its argument blocks, its completion
//!   signal and the scratch the pass reads and writes (`ScheduleEngine::deferred`, the runner's
//!   pending submission). Nothing else is submitted on that engine before the pass is completed: the
//!   runner waits for a pending plan before any other submission, the engine refuses any other pass
//!   while one is deferred, and every plugin word that reaches the model completes it first
//!   ([`super::resident::LoadedModel::settle_in_flight`]). A runner dropped with a pass in flight
//!   waits for it before its buffers go (ADR-0032's retention owner then holds what it releases).
//! - **The model** owns the ticket's step (the shared [`FlightSlot`], its pass the engine's `StepFlight`): the steps it carries, its seats, and
//!   the pass while it is on the card, then its staged rows, or the refusal of a pass that failed.
//!   The seat's written positions and occupancy move only at collect, as `step_rows` moves them on
//!   return; the engine's own fold records move at the submission, as they always did.
//! - **The plugin** owns the shared [`TicketBook`]: every live ticket of every executable and where its
//!   answer is — on a model, or staged at enqueue for an engine that cannot leave a pass in flight
//!   (the dense, Whisper and vision engines, spanned and tensor-group models), which then ran
//!   the synchronous word at enqueue.
//!
//! **No lock is held across the device work**: the enqueue returns with the model back in the
//! plugin's state and the state's lock released; `poll_step` reads the completion signal under the
//! lock without waiting; `collect_step` takes the model out of the state for its wait, as a step
//! word does.

use crate::plugin::error::AmdPluginRefusal;
use tenta_device::plugin::status::Status;
pub(crate) use tenta_pool_runtime::tickets::{
    ChainedAsk, RELEASED_MODEL, StepPoll, TicketAnswer, TicketKey,
};
#[cfg(doc)]
use tenta_pool_runtime::tickets::{FlightSlot, TicketBook};
use tenta_pool_runtime::tickets::{TicketErrors, TicketLimits, TicketRefusal};

/// **What AMD's engines hold in flight on one executable**: a plain step owns the engine's one set of scratch and row
/// buffers, so one pass in flight (ADR-0064 §1: 1 is a legal and useful answer); the chained greedy rounds of ABI 44
/// group 41 are the exception, two on the mixed engine of one card (the first round, and the second behind it reading
/// its picks on the card), whose selection pages, token ids, row tables, argument arena and completion signal are
/// doubled for them.
pub(crate) const AMD_TICKET_LIMITS: TicketLimits = TicketLimits {
    plain: 1,
    chained: 2,
};

/// **AMD's refusals, as the shared book speaks them**: its texts byte for byte as AMD's own book wrote them.
#[derive(Debug)]
pub(crate) struct AmdTickets;

impl TicketErrors for AmdTickets {
    type Refusal = AmdPluginRefusal;

    fn refusal(refusal: TicketRefusal) -> AmdPluginRefusal {
        match refusal {
            // a wait on a live step is recorded by the contract's name (`a step is in flight: <name>`), which a
            // host matches whole; the book's other in-flight ends keep its words
            TicketRefusal::InFlight(text) => {
                AmdPluginRefusal::StepInFlight(refusal.waits_on().unwrap_or(text))
            }
            TicketRefusal::Malformed(text) => AmdPluginRefusal::MalformedStepPayload(text),
            TicketRefusal::BehindAFailedRound => AmdPluginRefusal::Device(refusal.to_string()),
            TicketRefusal::RecordCount => AmdPluginRefusal::NoResidentModel(
                "a chained pass answered another count of records than it had steps",
            ),
        }
    }

    fn status(refusal: &AmdPluginRefusal) -> Status {
        refusal.status()
    }
}

/// **An answer staged at enqueue** for an engine that cannot leave a pass in flight (the dense, Whisper and vision
/// engines, spanned and tensor-group models), which ran the synchronous word there.
#[derive(Debug)]
pub(crate) enum AmdStaged {
    /// The rows, flat, one vocabulary a step, and the count the step wrote.
    Rows {
        rows: Vec<f32>,
        vocabulary: usize,
        steps: usize,
        written: u64,
    },
    /// An encode's cross positions.
    Encode(u64),
}

#[cfg(test)]
mod tests {
    //! AMD's words of the shared book's refusals (the book's own rules are `tenta_pool_runtime::tickets`' tests).
    use super::*;

    /// **The texts and classes are AMD's own book's**, byte for byte: a step in flight `BUSY`, a malformed collect
    /// `INVALID`, a round behind a failed one the device's, a pass's record count a broken invariant.
    ///
    /// **Mutation (by reading).** Word a refusal in another variant: its status or its text moves.
    #[test]
    fn the_books_refusals_are_amds_words() {
        let in_flight = AmdTickets::refusal(TicketRefusal::InFlight("x"));
        assert!(matches!(in_flight, AmdPluginRefusal::StepInFlight("x")));
        // the book's wait on a live step is recorded by the contract's name, a whole sentence a host matches
        let waits = AmdTickets::refusal(TicketRefusal::InFlight(
            "this model's engine holds one step in flight; collect it first",
        ));
        assert_eq!(
            waits.to_string(),
            "a step is in flight: a-step-in-flight",
            "{waits:?}"
        );
        assert_eq!(AmdTickets::status(&in_flight), Status::BUSY);
        let malformed = AmdTickets::refusal(TicketRefusal::Malformed("y"));
        assert!(matches!(
            malformed,
            AmdPluginRefusal::MalformedStepPayload("y")
        ));
        assert_eq!(AmdTickets::status(&malformed), Status::INVALID);
        let behind = AmdTickets::refusal(TicketRefusal::BehindAFailedRound);
        assert!(
            matches!(&behind, AmdPluginRefusal::Device(text) if text == "the chained round ahead of this one failed")
        );
        assert_eq!(AmdTickets::status(&behind), Status::DEVICE_LOST);
        assert!(matches!(
            AmdTickets::refusal(TicketRefusal::RecordCount),
            AmdPluginRefusal::NoResidentModel(
                "a chained pass answered another count of records than it had steps"
            )
        ));
    }
}
