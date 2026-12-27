// =============================================================================
// File: lib.rs
// Description: Chapter 25's Speculation Runtime: providers behind a registry, one verification
//              contract, one selection shared with the path that does not speculate, and a rollback
//              that restores state rather than marking it.
// Example: let outcome = session.cycle(&target)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! Speculation is the easiest place in an inference engine to be quietly wrong. A verification that
//! accepts a token it should have rejected changes the model's answer and nothing crashes — no
//! assertion fires, no test fails, and the only symptom is a different sentence. Every decision in
//! this crate follows from taking that seriously.
//!
//! ## Acceptance is the target's own selection, not a comparison
//!
//! ```text
//! accept proposal[i]  iff  draw_at(target_logits[i]) == proposal[i]
//! ```
//!
//! [`mask::draw_at`] is the **only** function here that turns logits into a token, and both
//! [`session::SpeculationSession`] and [`driver::PlainDecoder`] call it. So "the accepted prefix is
//! what the target would have produced" is true by construction rather than by argument, and the
//! constraint mask that narrowed the selection is the same value the acceptance check reads —
//! there is no second place a mask is applied, which is the failure the card names as its second
//! risk and this tree has paid for five times.
//!
//! ## The generator is indexed by position, not by attempt
//!
//! [`rng::SpeculationRngPolicy`] gives every generation position a fixed slot of the counter-based
//! stream. After `n` committed tokens the counter is `base + n * stride` whatever the proposal
//! length and whatever the acceptance rate, so a rejected proposal leaves no trace to subtract and
//! the deterministic answer cannot depend on how busy the machine was.
//!
//! ## Rollback restores, it does not mark
//!
//! [`state::DecodeState`] is a state a rollback has to work on: drafting appends blocks, the
//! constraint advances and has neither fork nor restore, and the outbox grows.
//! [`state::DecodeState::rollback_to`] truncates the blocks, rebuilds the constraint from its
//! factory and replays the committed tokens, puts the generator back on its slot, and then
//! **recomputes the logical digest and refuses if it is not the one the safe point recorded**. The
//! representation generation goes forward, never back: a generation counter that rewound would let
//! a stale writer's publication pass for a fresh one.
//!
//! ## What this crate does not own
//!
//! The selection, the generator and the logit vector are `tenta-processors`'. The token mask and
//! the six constrained forms are `tenta-structured-output`'s. The step commit, the outbox and the
//! detokenizer are `tenta-request-runtime`'s — [`session::SpeculationSession::decode_payload`]
//! fills that crate's `DecodeStepPayload` rather than defining a second one. The decision *whether*
//! to speculate in a given step is `TF-P02-020`'s; this crate hands it
//! [`metrics::SpeculationMetrics`] and no opinion. Providing a draft **model** is `TF-P02-023`'s.

pub mod budget;
pub mod composition;
pub mod config;
pub mod copy;
pub mod drafter;
pub mod driver;
pub mod error;
pub mod flow;
pub mod load;
pub mod lookup;
pub mod mask;
pub mod metrics;
pub mod mode;
pub mod ngram;
pub mod phase;
pub mod provider;
pub mod registry;
pub mod rng;
pub mod session;
pub mod state;
pub mod target;
pub mod verify;

#[cfg(test)]
mod tests;

pub use budget::{
    MAX_PARALLEL_PROVIDERS, MAX_PROPOSAL_LENGTH, MAX_SPECULATION_MEMORY_BYTES, SpeculationBudget,
};
pub use composition::CompositionPolicy;
pub use config::{
    SPECULATION_FINGERPRINT_SCHEMA_VERSION, SpeculationConfig, SpeculationFingerprint,
};
pub use copy::{COPY_LEAST_MATCH, COPY_LONG_MATCH, Copy, CopyRecord, TextIndex};
pub use driver::PlainDecoder;
pub use error::{SpeculationRefusal, SpeculationResult};
pub use load::{CrowdRound, DraftedLoads, LoadSide};
pub use lookup::{GreedyWalk, LookupDrafter, WalkStep, argmax};
pub use mask::{PositionDraw, draw_at};
pub use metrics::{AcceptanceStatistic, SpeculationMetrics};
pub use mode::{LossyProfile, VerificationMode};
pub use ngram::{PROMPT_LOOKUP_PROVIDER, PROMPT_LOOKUP_VERSION, PromptLookupSpeculator};
pub use phase::SpeculationPhase;
pub use provider::{
    Proposal, ProposalTicket, ProposedToken, ProviderId, SPECULATOR_SNAPSHOT_SCHEMA_VERSION,
    SpecContext, Speculator, SpeculatorCapabilities, SpeculatorSnapshot,
};
pub use registry::{CompositionOutcome, SpeculatorRegistry};
pub use rng::{MAX_DRAWS_PER_POSITION, SpeculationRngPolicy};
pub use session::{
    CycleOutcome, SPECULATION_CHECKPOINT_SCHEMA_VERSION, SpeculationCheckpoint, SpeculationSession,
};
pub use state::{
    ConstraintFactory, DECODE_STATE_SCHEMA_VERSION, DecodeState, OutboxRecord,
    SpeculationSafePoint, StateBlock,
};
pub use target::{TargetModel, TargetOutput};
pub use verify::{
    AcceptedToken, ProposalVerificationContext, ProposalVerifier, RejectionReason,
    StandardVerifier, TargetCorrection, Verification, VerificationOutcome,
};
