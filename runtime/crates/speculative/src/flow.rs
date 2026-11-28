// =============================================================================
// File: flow.rs
// Description: This crate as a `FlowBackend` decorator — the one road by which speculation can
//              reach the serving path, and the two frictions that road has.
// Example: let backend = SpeculatingBackend::over(inner, config, registry)?;
// =============================================================================
//
//! **Why this module exists.**
//!
//! `TF-P02-021`'s last acceptance criterion wants the speculative and non-speculative paths
//! compared token for token on the two models' *frozen prompts*. That proof cannot be taken while
//! nothing in the workspace depends on this crate: measured on 2026-09-05,
//! `cargo tree -p tenta -e normal -i tenta-speculative` answers that the package is not in the
//! binary's graph at all, and the only mention of the name outside these files is a comment in
//! `tenta-request-runtime`. The proof therefore stands on an exact CPU reference target instead.
//!
//! `tenta-request-runtime` is already a dependency of this crate, so the orphan rule allows the
//! implementation to live here: [`FlowBackend`] is a foreign trait and [`SpeculatingBackend`] is a
//! local type. What this module does **not** do is add the edge that would put speculation on the
//! serving path — that is one line in `runtime/crates/serving/Cargo.toml` and a composition
//! decision, both outside this card's `code_scope`. The point of the module is to turn "blocked by
//! an integration nobody has designed" into "blocked by one edge somebody has to choose", which is
//! a much smaller thing to be blocked by.
//!
//! # The two frictions, named rather than smoothed
//!
//! **One.** [`TargetModel::logits`] takes `&self` and [`FlowBackend::logits`] takes `&mut self`, so
//! the target view of the inner backend needs interior mutability. It is a `RefCell` around a
//! borrow, not a lock: nothing here is `Sync` and nothing calls it from two places.
//!
//! **Two.** [`FlowBackend`] splits a step into `propose` and `verify`, called separately by the
//! flow, while [`crate::SpeculationSession::cycle`] does propose, verify and commit as one
//! movement. So this decorator does **not** wrap a session; it drives the registry and the verifier
//! directly and keeps only what the two calls have to share.
//!
//! # The finding this module carries, and it is the important part
//!
//! **Under `tenta-request-runtime`'s call order this decorator cannot speculate, and it declines
//! rather than guessing.** A blind critic measured the order on 2026-09-05: the flow calls
//! `propose` and `verify` at the **top** of a decode step, before any `logits` of that step, and
//! the continuation it later hands `logits` carries the generated tokens **without the prompt**.
//! So the prefix this type can see is always one token short of the position it is asked about,
//! and the prompt is never in it at all.
//!
//! The first version of this module used that prefix anyway. Measured consequence: a perfect
//! drafter was accepted at position zero and then rejected at every position after it, and
//! `verify` returned `accepted` for a token the target does **not** produce at that position —
//! because `TargetOutput::over` derives the position from the prefix's length. Step 19 caught it
//! downstream, so no wrong token was committed, but `VerifiedProposal::accepted` is the claim *the
//! target confirmed this* and the claim was false; the chapter 25 attribution was computed at the
//! wrong position; and the acceptance rate a scheduler reads bore no relation to anything.
//!
//! Both `propose` and `verify` now refuse unless `history.len() == position`, which under today's
//! flow means they always refuse. **That is the honest state**: this module is the *shape* of the
//! road, and the road does not carry traffic until the flow either hands `propose` the continuation
//! or calls `logits` for the position first. That is a change to `tenta-request-runtime`'s
//! contract, outside `TF-P02-021`'s `code_scope`, and it is the next thing somebody has to decide. The session remains the road for a
//! caller that owns the whole step, and this is the road for a caller that owns neither half.

use std::cell::RefCell;

use crate::config::SpeculationConfig;
use crate::error::{SpeculationRefusal, SpeculationResult};
use crate::provider::{Proposal, SpecContext};
use crate::registry::SpeculatorRegistry;
use crate::target::{TargetModel, TargetOutput};
use crate::verify::{ProposalVerificationContext, StandardVerifier};

use tenta_core_types::RequestId;
use tenta_device::concurrency::BatchMutationCapabilities;
use tenta_device::isolation::ExecutionIsolationCapabilities;
use tenta_executor::recovery::AttemptRecoveryCapabilities;
use tenta_processors::{LogicalRng, Logits};
use tenta_request_runtime::intake::PinnedVersions;
use tenta_request_runtime::stub::{FlowBackend, VerifiedProposal};
use tenta_request_runtime::{
    PreparedStepContext, StepCommitRefusal, StepCommitResult, StepLogits, TokenId, TokenPiece,
};
use tenta_structured_output::{GenerationState, GrammarLimits, VocabularySize};

/// A [`FlowBackend`] that speculates in front of another one.
///
/// Every method that is not `propose` or `verify` is the inner backend's, unchanged: this decorator
/// has no opinion about prefill, about the vocabulary, about versions or about where a sequence
/// ends. It has an opinion about exactly two of the twenty-six steps.
pub struct SpeculatingBackend<B: FlowBackend> {
    inner: B,
    config: SpeculationConfig,
    registry: SpeculatorRegistry,
    vocabulary: VocabularySize,
    limits: GrammarLimits,
    seed: u64,
    /// The continuation of the **last** `logits` call, and the position it was for.
    ///
    /// `FlowBackend::propose` is handed a position and nothing else, while `logits` is handed the
    /// exact continuation. So a proposer inside a backend tracks the history from the calls that
    /// carry it — and the tracking is only as good as the order the flow calls in, which is the
    /// finding recorded on this type.
    history: Vec<TokenId>,
    /// The proposal `propose` produced, kept for the `verify` that follows it.
    ///
    /// `verify` is handed the proposed **tokens** but not the provider that supplied each one, and
    /// the attribution is a requirement of chapter 25. Holding the proposal is how the attribution
    /// survives the gap between the two calls.
    outstanding: Option<Proposal>,
}

impl<B: FlowBackend> SpeculatingBackend<B> {
    /// Wraps `inner`, refusing a registry that does not answer the configured policy.
    pub fn over(
        inner: B,
        config: SpeculationConfig,
        registry: SpeculatorRegistry,
        vocabulary: VocabularySize,
        limits: GrammarLimits,
        seed: u64,
    ) -> SpeculationResult<Self> {
        registry.admit(config.policy())?;
        Ok(Self {
            inner,
            config,
            registry,
            vocabulary,
            limits,
            seed,
            history: Vec::new(),
            outstanding: None,
        })
    }

    /// The backend underneath, for a caller that has to reach past the decoration.
    pub const fn inner(&self) -> &B {
        &self.inner
    }

    /// The proposal awaiting verification, if a `propose` produced one.
    pub const fn outstanding(&self) -> Option<&Proposal> {
        self.outstanding.as_ref()
    }

    /// The committed prefix as this decorator has learned it.
    pub fn history(&self) -> &[TokenId] {
        &self.history
    }
}

/// The inner backend seen as a target model.
///
/// See the module note: `&self` here, `&mut self` there.
struct InnerTarget<'a, B: FlowBackend> {
    inner: RefCell<&'a mut B>,
    request: RequestId,
    vocabulary: VocabularySize,
    context: &'a PreparedStepContext,
}

impl<B: FlowBackend> TargetModel for InnerTarget<'_, B> {
    fn logits(&self, prefix: &[TokenId]) -> SpeculationResult<Logits> {
        let raw: Vec<u32> = prefix.iter().map(|token| token.get()).collect();
        let position = prefix.len() as u64;
        let step = self
            .inner
            .borrow_mut()
            .logits(self.request, position, &raw, self.context)
            .map_err(|refusal| SpeculationRefusal::MalformedSnapshot {
                reason: refusal_reason(&refusal),
            })?;
        Ok(Logits::new(self.vocabulary, step.into_values())?)
    }
}

/// A refusal from the inner backend, reduced to a reason this crate's error type can carry.
///
/// Deliberately lossy and deliberately named: `SpeculationRefusal` has no variant for "the backend
/// underneath refused", and inventing one here would put a second error vocabulary in a crate that
/// already has one. The inner refusal's own `Debug` reaches the operator through the flow, which is
/// where it belongs; what this crate needs is only to stop.
const fn refusal_reason(_refusal: &StepCommitRefusal) -> &'static str {
    "could not be verified because the target backend refused the pass"
}

impl<B: FlowBackend> FlowBackend for SpeculatingBackend<B> {
    fn attempt_recovery(&self) -> &AttemptRecoveryCapabilities {
        self.inner.attempt_recovery()
    }

    fn isolation(&self) -> &ExecutionIsolationCapabilities {
        self.inner.isolation()
    }

    fn batch_mutation(&self) -> &BatchMutationCapabilities {
        self.inner.batch_mutation()
    }

    fn prefill_chunk(
        &mut self,
        request: RequestId,
        from: u64,
        to: u64,
        context: &PreparedStepContext,
    ) -> StepCommitResult<()> {
        self.inner.prefill_chunk(request, from, to, context)
    }

    /// The hand-back goes where the row came from: this decorator allocates no row of its own.
    fn recycle_row(&mut self, row: Vec<f32>) {
        self.inner.recycle_row(row);
    }

    /// Step 17, through the configured providers and composition policy.
    ///
    /// An empty answer is a legal answer and means "nothing to offer here" — the flow then takes
    /// the step it would have taken without speculation, which is what makes this decorator safe to
    /// put in front of any backend.
    fn propose(
        &mut self,
        request: RequestId,
        position: u64,
        _continuation: &[u32],
        _context: &PreparedStepContext,
    ) -> StepCommitResult<Vec<u32>> {
        let _ = request;
        // **No proposal unless the prefix this decorator holds is the prefix of this position.**
        //
        // See the note on `SpeculatingBackend`: under `tenta-request-runtime`'s call order this is
        // never true, so this decorator proposes nothing and the flow takes the step it would have
        // taken without speculation. That is the correct answer and not a workaround — proposing on
        // a prefix one token short produces a proposal for the wrong position, and verifying it
        // asks the target about the wrong position too.
        if self.history.len() as u64 != position {
            self.outstanding = None;
            return Ok(Vec::new());
        }
        let budget = self.config.budget();
        let context = SpecContext::new(position, &[], &self.history, self.vocabulary, budget);
        let Ok(ticket) = self.registry.propose(self.config.policy(), &context) else {
            self.outstanding = None;
            return Ok(Vec::new());
        };
        let proposal = ticket.into_ticket().proposal().clone();
        let tokens = proposal.tokens().iter().map(|token| token.get()).collect();
        self.outstanding = Some(proposal);
        Ok(tokens)
    }

    /// Step 18, through this crate's one verifier and one masking road.
    fn verify(
        &mut self,
        request: RequestId,
        position: u64,
        proposed: &[u32],
        context: &PreparedStepContext,
    ) -> StepCommitResult<VerifiedProposal> {
        let Some(proposal) = self.outstanding.take() else {
            return Ok(VerifiedProposal::accepting(Vec::new()));
        };
        // The flow may hand back a shorter list than was proposed; anything else is a mismatch this
        // decorator refuses to guess about, and answering "nothing accepted" is the safe reading.
        let offered: Vec<u32> = proposal.tokens().iter().map(|token| token.get()).collect();
        if proposed != offered.as_slice() || proposal.position() != position {
            return Ok(VerifiedProposal::accepting(Vec::new()));
        }

        // The same rule as `propose`, checked again rather than assumed: `verify` is a separate
        // call and the flow may reach it by a road `propose` did not take.
        if self.history.len() as u64 != position {
            return Ok(VerifiedProposal::accepting(Vec::new()));
        }
        let history = self.history.clone();
        let vocabulary = self.vocabulary;
        let target = InnerTarget {
            inner: RefCell::new(&mut self.inner),
            request,
            vocabulary,
            context,
        };
        let Ok(output) = TargetOutput::over(&target, &history, &proposal) else {
            return Ok(VerifiedProposal::accepting(Vec::new()));
        };

        let mut rng = LogicalRng::root(self.seed);
        // A generator slot this position cannot name is not something to guess about: answering
        // "nothing accepted" leaves the flow taking the step it would have taken with no
        // speculation at all, which is the safe reading everywhere in this file.
        if self.config.rng().settle(&mut rng, position).is_err() {
            return Ok(VerifiedProposal::accepting(Vec::new()));
        }
        let mut context = ProposalVerificationContext::new(
            &self.config,
            self.limits,
            history,
            GenerationState::start(vocabulary),
            rng,
            None,
        );
        let Ok(verification) =
            StandardVerifier.verify_bounded(&proposal, &output, &mut context, None)
        else {
            return Ok(VerifiedProposal::accepting(Vec::new()));
        };

        let accepted: Vec<u32> = verification
            .accepted()
            .iter()
            .map(|token| token.token().get())
            .collect();
        Ok(match verification.correction() {
            Some(correction) => VerifiedProposal::corrected(accepted, correction.token().get()),
            None => VerifiedProposal::accepting(accepted),
        })
    }

    fn logits(
        &mut self,
        request: RequestId,
        position: u64,
        continuation: &[u32],
        context: &PreparedStepContext,
    ) -> StepCommitResult<StepLogits> {
        // **The one place this decorator learns what was committed.** See the field.
        self.history = continuation.iter().copied().map(TokenId::new).collect();
        self.inner.logits(request, position, continuation, context)
    }

    fn current_versions(&self) -> &PinnedVersions {
        self.inner.current_versions()
    }

    fn piece(&self, token: u32) -> StepCommitResult<TokenPiece> {
        self.inner.piece(token)
    }

    fn is_end_of_sequence(&self, token: u32) -> bool {
        self.inner.is_end_of_sequence(token)
    }
}
