// =============================================================================
// File: lib.rs
// Description: The ordered path from logits to a committed token: the output transform pipeline,
//              the sampling pipeline, the generator, termination, logprobs and branching.
// Example: let draw = pipeline.sample(&mut logits, &mut context)?;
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

//! Chapter 9.1 says the order of the output transforms — logit scale, softcap, masking and
//! suppression, processors, final transforms — *is part of the model fingerprint*. Chapter 21 says
//! the sampling pipeline is *"an explicit, versioned pipeline of logit processors"* whose order is
//! configurable and recorded in the request state. Both sentences say the same thing: **the order
//! is data, not the order of calls in a function**, and this crate is written so that there is
//! nowhere for a second order to live.
//!
//! ## The two ordered pipelines
//!
//! [`transforms::OutputTransformProgram`] executes a [`tenta_ir::ModelOutputTransformPipeline`].
//! The pipeline and its [`tenta_ir::OutputTransformOrderingVersion`] belong to `tenta-ir`, and the
//! canonical order of stage kinds is that crate's one table — this crate reads
//! [`tenta_ir::OutputTransformOrderingVersion::canonical_order`] and does not restate it.
//!
//! [`sampling::SamplingPipeline`] executes the chapter 21 order:
//!
//! ```text
//! logit bias -> penalties -> constraints -> temperature -> top-k/top-p/min-p/typical -> selection
//! ```
//!
//! The phases are fixed by [`sampling::SamplingPhase`] and the *stages within a phase* are the
//! configurable part: `top-k` before `top-p` and `top-p` before `top-k` are both legal and produce
//! different answers, while `temperature` before `constraints` is refused. A pipeline can only be
//! built through [`sampling::SamplingPipelineBuilder::finish`], which checks the phase order — so
//! an out-of-order composition is not something the type system lets you run.
//!
//! ## One order, recorded and executed
//!
//! [`sampling::SamplingPipeline::checkpoint_body`] encodes the pipeline's own stage list, and
//! [`sampling::SamplingPipeline::from_checkpoint_body`] reads it back through the same validating
//! builder. The recorded order *is* the executed order because it is the same `Vec` — there is no
//! second list to keep in agreement, which is the failure mode the card names.
//!
//! ## Determinism
//!
//! [`rng::LogicalRng`] is counter-based: a draw is a function of `(seed, stream, counter)` and
//! nothing else. Preemption, migration and branch reordering therefore cannot change what is drawn,
//! and the whole generator is thirty-two bytes that go into
//! [`tenta_request_runtime::CheckpointKind::Rng`].
//!
//! ## What this crate does not own
//!
//! The token mask and the six constrained forms are `tenta-structured-output`'s. The chat template
//! is `tenta-templates`'. Streaming detokenization and the stop-string suffix hold are
//! `tenta-request-runtime`'s — [`termination`] drives that detokenizer rather than scanning for
//! stop strings a second time. Building and verifying the signed bundle envelope is `TF-P02-023`'s;
//! [`coverage`] consumes the result.
//!
//! ## One type rule, with a compilation that must fail
//!
//! A sandboxed session cannot be forged, so there is no unsandboxed evaluation path:
//!
//! ```compile_fail
//! use tenta_processors::sandbox::SandboxSession;
//!
//! fn forge(budget: tenta_processors::sandbox::SandboxBudget) -> SandboxSession {
//!     SandboxSession::new(budget)
//! }
//! ```

pub mod branching;
pub mod coverage;
pub mod error;
pub mod logits;
pub mod logprobs;
pub mod processor;
pub mod rng;
pub mod sampling;
pub mod sandbox;
pub mod termination;
pub mod transforms;

#[cfg(test)]
mod tests;

pub use branching::{BestOfPolicy, BranchId, BranchSet, PrefixState};
pub use coverage::{AssertedBundleCoverage, BUNDLE_COVERAGE_SCHEMA_VERSION, SignedComponentRole};
pub use error::{ProcessorRefusal, ProcessorResult};
pub use logits::Logits;
pub use logprobs::{CaptureIdentity, LogprobCapture, TokenLogprob};
pub use processor::{
    PROCESSOR_CONTRACT_SCHEMA_VERSION, ProcessorContract, ProcessorKind, ProcessorSet,
    ProcessorVersion,
};
pub use rng::{LogicalRng, RNG_CHECKPOINT_SCHEMA_VERSION, SamplingStreamId};
pub use sampling::{
    SAMPLING_ORDER_SCHEMA_VERSION, SamplingContext, SamplingDraw, SamplingPhase, SamplingPipeline,
    SamplingPipelineBuilder, SamplingStage,
};
pub use sandbox::{Sandbox, SandboxBudget, SandboxOutcome, SandboxSession, SandboxUsage};
pub use termination::{TerminationCause, TerminationPolicy, TerminationVerdict};
pub use transforms::{OutputTransformProgram, OutputTransformRegistry, OutputTransformSemantics};
