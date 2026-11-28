// =============================================================================
// File: session.rs
// Description: One propose/verify/commit cycle, the rollback that undoes an interrupted one, and
//              the versioned checkpoint that resumes it.
// Example: let outcome = session.cycle(&target)?;
// =============================================================================

use crate::config::SpeculationConfig;
use crate::error::{SpeculationRefusal, SpeculationResult};
use crate::metrics::SpeculationMetrics;
use crate::phase::SpeculationPhase;
use crate::provider::{ProviderId, SpecContext, SpeculatorSnapshot};
use crate::registry::SpeculatorRegistry;
use crate::state::{DecodeState, SpeculationSafePoint};
use crate::target::{TargetModel, TargetOutput};
use crate::verify::{
    ProposalVerificationContext, StandardVerifier, Verification, VerificationOutcome,
};
use std::time::Instant;
use tenta_core_types::{ContentHash, SchemaId, StateVersion};
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::{
    Checkpoint, CheckpointKind, DecodeStepPayload, StepCommitResult, TokenId,
};

/// The schema version of the speculation checkpoint encoding.
pub const SPECULATION_CHECKPOINT_SCHEMA_VERSION: u32 = 1;

/// What one cycle did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CycleOutcome {
    proposed: usize,
    verification: Option<Verification>,
    committed: Vec<TokenId>,
    version: StateVersion,
    interrupted: Option<SpeculationPhase>,
    consulted: Vec<ProviderId>,
}

impl CycleOutcome {
    /// How many tokens the providers offered.
    #[must_use]
    pub const fn proposed(&self) -> usize {
        self.proposed
    }

    /// What verification decided, unless the cycle was interrupted before it ran.
    #[must_use]
    pub const fn verification(&self) -> Option<&Verification> {
        self.verification.as_ref()
    }

    /// The tokens this cycle committed: the accepted prefix and then the target's own token.
    #[must_use]
    pub fn committed(&self) -> &[TokenId] {
        &self.committed
    }

    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    /// The phase the cycle stopped at, if it was interrupted. An interrupted cycle committed
    /// nothing and rolled the state back.
    #[must_use]
    pub const fn interrupted(&self) -> Option<SpeculationPhase> {
        self.interrupted
    }

    #[must_use]
    pub fn consulted(&self) -> &[ProviderId] {
        &self.consulted
    }
}

/// The speculation state a decode commit carries, and the resume it makes possible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculationCheckpoint {
    version: u32,
    position: u64,
    fingerprint: ContentHash,
    snapshots: Vec<SpeculatorSnapshot>,
}

impl SpeculationCheckpoint {
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    /// The execution fingerprint the speculation was running under. Carried so a resume cannot
    /// silently continue under a different verification mode from the one that produced the
    /// committed prefix.
    #[must_use]
    pub const fn fingerprint(&self) -> &ContentHash {
        &self.fingerprint
    }

    #[must_use]
    pub fn snapshots(&self) -> &[SpeculatorSnapshot] {
        &self.snapshots
    }

    pub fn digest(&self) -> SpeculationResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(self.version);
        writer.u64(self.position);
        writer.digest(&self.fingerprint);
        writer.list(self.snapshots.len());
        for snapshot in &self.snapshots {
            writer.digest(&snapshot.digest()?);
        }
        let domain = SchemaId::new(
            "speculation-checkpoint",
            SPECULATION_CHECKPOINT_SCHEMA_VERSION,
        )?;
        Ok(writer.hash(domain)?)
    }

    /// The checkpoint that fills `DecodeStepPayload`'s speculation slot.
    pub fn checkpoint(&self) -> SpeculationResult<Checkpoint> {
        Ok(Checkpoint::new(CheckpointKind::Speculation, self.digest()?))
    }
}

/// One request's speculation.
pub struct SpeculationSession {
    config: SpeculationConfig,
    registry: SpeculatorRegistry,
    verifier: StandardVerifier,
    state: DecodeState,
    metrics: SpeculationMetrics,
}

impl SpeculationSession {
    /// Opens a session, refusing a policy that names a provider nobody registered.
    pub fn open(
        config: SpeculationConfig,
        registry: SpeculatorRegistry,
        mut state: DecodeState,
    ) -> SpeculationResult<Self> {
        registry.admit(config.policy())?;
        state.settle_rng(&config.rng())?;
        let mut metrics = SpeculationMetrics::default();
        let mut capabilities = Vec::with_capacity(registry.len());
        for provider in config.policy().providers() {
            capabilities.push(registry.capabilities_of(provider)?);
        }
        metrics.declare_providers(&capabilities);
        Ok(Self {
            config,
            registry,
            verifier: StandardVerifier,
            state,
            metrics,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &SpeculationConfig {
        &self.config
    }

    #[must_use]
    pub const fn state(&self) -> &DecodeState {
        &self.state
    }

    #[must_use]
    pub const fn metrics(&self) -> &SpeculationMetrics {
        &self.metrics
    }

    /// Runs one full cycle.
    pub fn cycle(&mut self, target: &dyn TargetModel) -> SpeculationResult<CycleOutcome> {
        self.cycle_interrupted_after(target, None)
    }

    /// Runs a cycle that stops after `interrupt` and rolls the state back to its safe point.
    ///
    /// The interruption is not a test hook bolted on: preemption, cancellation and device loss all
    /// land at one of [`SpeculationPhase::SEQUENCE`], and chapter 23.2 requires that work resume
    /// only from a `CommittedSafePoint`. What this method proves is that stopping at *any* of them
    /// leaves the logical state exactly at that point.
    pub fn cycle_interrupted_after(
        &mut self,
        target: &dyn TargetModel,
        interrupt: Option<SpeculationPhase>,
    ) -> SpeculationResult<CycleOutcome> {
        let safe_point = self.state.safe_point()?;
        let position = self.state.position();

        // --- propose ------------------------------------------------------------------------
        let drafting = Instant::now();
        let committed = self.state.committed().to_vec();
        let prompt = self.state.prompt().to_vec();
        let context = SpecContext::new(
            position,
            &prompt,
            &committed,
            self.config.vocabulary(),
            self.config.budget(),
        );
        let outcome = self.registry.propose(self.config.policy(), &context)?;
        let consulted = outcome.consulted().to_vec();
        let ticket = outcome.into_ticket();
        let draft_cost = ticket
            .draft_cost_nanos()
            .saturating_add(nanos(drafting.elapsed()));
        let proposal = ticket.into_proposal();
        let proposed = proposal.len();

        if interrupt == Some(SpeculationPhase::Propose) {
            return self.abandon(
                &safe_point,
                proposed,
                None,
                consulted,
                SpeculationPhase::Propose,
            );
        }

        // --- draft append -------------------------------------------------------------------
        self.state.append_draft(&proposal.tokens())?;
        if interrupt == Some(SpeculationPhase::DraftAppend) {
            return self.abandon(
                &safe_point,
                proposed,
                None,
                consulted,
                SpeculationPhase::DraftAppend,
            );
        }

        // --- the target's answer ------------------------------------------------------------
        let history = self.state.history();
        let answer = TargetOutput::over(target, &history, &proposal)?;
        if interrupt == Some(SpeculationPhase::TargetAnswer) {
            return self.abandon(
                &safe_point,
                proposed,
                None,
                consulted,
                SpeculationPhase::TargetAnswer,
            );
        }

        // --- verification -------------------------------------------------------------------
        let verifying = Instant::now();
        let generation = self.state.generation_state().clone();
        let limits = *self.state.limits();
        let rng = self.state.rng();
        let config = self.config.clone();
        let bound = if interrupt == Some(SpeculationPhase::PartialAcceptance) {
            Some(1)
        } else {
            None
        };
        let mut verification_context = ProposalVerificationContext::new(
            &config,
            limits,
            history.clone(),
            generation,
            rng,
            self.state.constraint_mut(),
        );
        let verification =
            self.verifier
                .verify_bounded(&proposal, &answer, &mut verification_context, bound)?;

        if interrupt == Some(SpeculationPhase::PartialAcceptance)
            || interrupt == Some(SpeculationPhase::Verified)
        {
            let phase = interrupt.unwrap_or(SpeculationPhase::Verified);
            let verification = Some(verification);
            drop(verification_context);
            return self.abandon(&safe_point, proposed, verification, consulted, phase);
        }

        // --- the token the target itself produced --------------------------------------------
        //
        // The list is `Verification::committable`'s, not one built here. The two used to be written
        // separately and disagreed about exactly this: a fully accepted proposal owes the step a
        // bonus token that the other definition had no branch for.
        let accepted = verification.accepted().len();
        let bonus = match verification.outcome() {
            VerificationOutcome::Exhausted => {
                // A fully accepted proposal — including the empty one a provider with nothing to
                // offer produces — still owes the step a token, and it is the target's own at the
                // position after the accepted prefix. One extra forward pass, through the same
                // door every other token came through.
                let at = position.checked_add(accepted as u64).ok_or(
                    SpeculationRefusal::ArithmeticOverflow {
                        subject: "the bonus generation position",
                    },
                )?;
                let mut prefix = history.clone();
                prefix.extend_from_slice(&verification.accepted_prefix());
                let mut logits = target.logits(&prefix)?;
                let drawn = verification_context.draw_next(at, &mut logits)?;
                Some(drawn.token())
            }
            VerificationOutcome::Rejected { .. } | VerificationOutcome::Interrupted { .. } => None,
        };
        let tokens = verification.committable(bonus)?;
        // **A correction is the target disagreeing, not the cycle happening.**
        //
        // This line read `let corrections = 1;` until 2026-09-05, which made `corrections` equal to
        // `cycles` by construction — the only two outcomes reaching here are `Exhausted` and
        // `Rejected`, and an interrupted cycle leaves through `abandon` above. The metric carried
        // no information, `readings()` did not export it, and the test that guarded it asserted
        // `corrections() == cycles()`, which no mutation of this file could have made false. A
        // fully accepted proposal is the target agreeing all the way and owes a bonus token, not a
        // correction; a rejected one is the target substituting its own token, which is the thing
        // the name means and the thing a scheduler weighing speculation needs.
        let corrections = usize::from(matches!(
            verification.outcome(),
            VerificationOutcome::Rejected { .. }
        ));
        let verify_cost = nanos(verifying.elapsed());
        drop(verification_context);

        // Nothing outside the proposal may be in the accepted list. A guard, not a user error: this
        // is the one defect that would change the model's answer without failing anything else.
        for (offset, accepted_token) in verification.accepted().iter().enumerate() {
            if proposal.entries().get(offset).map(|entry| entry.token())
                != Some(accepted_token.token())
            {
                return Err(SpeculationRefusal::AcceptedTokenNotProposed {
                    token: accepted_token.token().get(),
                    offset,
                });
            }
        }

        let version = self.state.commit(&tokens, accepted)?;
        self.state.settle_rng(&self.config.rng())?;
        self.metrics
            .record_cycle(proposed, accepted, corrections, draft_cost, verify_cost);

        Ok(CycleOutcome {
            proposed,
            verification: Some(verification),
            committed: tokens,
            version,
            interrupted: None,
            consulted,
        })
    }

    /// The speculation checkpoint of the current position.
    pub fn checkpoint(&self) -> SpeculationResult<SpeculationCheckpoint> {
        Ok(SpeculationCheckpoint {
            version: SPECULATION_CHECKPOINT_SCHEMA_VERSION,
            position: self.state.position(),
            fingerprint: self.config.fingerprint()?.digest().clone(),
            snapshots: self.registry.checkpoint()?,
        })
    }

    /// Restores the speculators from a checkpoint.
    ///
    /// Refuses a checkpoint of an unknown schema version and one taken under a different execution
    /// fingerprint: resuming a lossless prefix under a lossy configuration would produce a
    /// generation half of which has one contract and half the other.
    pub fn restore(&mut self, checkpoint: &SpeculationCheckpoint) -> SpeculationResult<()> {
        if checkpoint.version() != SPECULATION_CHECKPOINT_SCHEMA_VERSION {
            return Err(SpeculationRefusal::SnapshotVersionMismatch {
                expected: SPECULATION_CHECKPOINT_SCHEMA_VERSION,
                found: checkpoint.version(),
            });
        }
        if checkpoint.fingerprint() != self.config.fingerprint()?.digest() {
            return Err(SpeculationRefusal::FingerprintMismatch);
        }
        // **The position the checkpoint was taken at has to be the position the session stands
        // at.** It is carried and hashed into the checkpoint's digest, and was never compared
        // until 2026-09-05: a checkpoint from position ten restored into a session at position
        // three, and every provider then held a state describing a history this session had not
        // lived. That is exactly what the snapshot exists to prevent, so the check belongs here
        // and not in a caller.
        if checkpoint.position() != self.state.position() {
            return Err(SpeculationRefusal::CheckpointPositionMismatch {
                expected: self.state.position(),
                found: checkpoint.position(),
            });
        }
        self.registry.restore(checkpoint.snapshots())
    }

    /// Assembles the decode payload of chapter 21.2 around this crate's checkpoints.
    ///
    /// The detokenizer checkpoint is an argument because streaming detokenization is
    /// `tenta-request-runtime`'s and this crate does not own a second one.
    pub fn decode_payload(
        &self,
        accepted_tokens: Vec<TokenId>,
        detokenizer: Checkpoint,
    ) -> SpeculationResult<StepCommitResult<DecodeStepPayload>> {
        let rng = self.state.rng_checkpoint()?;
        let sampler = self.config.pipeline().checkpoint()?;
        let constraints = self.state.constraint_checkpoint()?;
        let speculation = self.checkpoint()?.checkpoint()?;
        Ok(DecodeStepPayload::new(
            accepted_tokens,
            rng,
            sampler,
            constraints,
            speculation,
            detokenizer,
        ))
    }

    fn abandon(
        &mut self,
        safe_point: &SpeculationSafePoint,
        proposed: usize,
        verification: Option<Verification>,
        consulted: Vec<ProviderId>,
        phase: SpeculationPhase,
    ) -> SpeculationResult<CycleOutcome> {
        self.state.rollback_to(safe_point)?;
        Ok(CycleOutcome {
            proposed,
            verification,
            committed: Vec::new(),
            version: self.state.version(),
            interrupted: Some(phase),
            consulted,
        })
    }
}

fn nanos(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}
