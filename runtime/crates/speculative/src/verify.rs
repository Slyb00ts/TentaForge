// =============================================================================
// File: verify.rs
// Description: Chapter 25's `ProposalVerifier`: the accepted prefix is exactly what the target
//              would have produced on its own, and everything else is a rejection with a reason.
// Example: let verification = StandardVerifier.verify(&proposal, &target, &mut context)?;
// =============================================================================

//! Speculative decoding is the easiest place in an inference engine to be quietly wrong. A
//! verification that accepts a token it should have rejected changes the model's answer and nothing
//! crashes. So the acceptance rule here is not a comparison against a threshold — it is the target
//! model's **own selection**:
//!
//! ```text
//! accept proposal[i]  iff  draw_at(target_logits[i]) == proposal[i]
//! ```
//!
//! and `draw_at` is [`crate::mask::draw_at`], the same function the path without speculation calls.
//! The accepted prefix is therefore what the target would have produced by definition rather than
//! by argument, and `speculative_matches_non_speculative_token_for_token` checks the definition
//! held against an independent CPU reference target.
//!
//! ## The correction token
//!
//! At the first disagreement the target's own token for that position is already in hand. It is not
//! a proposal token — the proposal token was rejected and contributes nothing — but it *is* the
//! target's output at that position, drawn from that position's generator slot, so committing it is
//! committing what the target said. It is carried separately as [`TargetCorrection`] so no code
//! path can mistake it for an accepted proposal, and it is what makes a step with zero acceptances
//! still advance by one token.
//!
//! `tenta_request_runtime::stub::FlowBackend::verify` cannot carry it: its contract is that the
//! answer is a **prefix of the proposal**, and the flow refuses a token the proposal did not
//! contain. That is a shape `TF-P02-019` owns; see this card's evidence.

use crate::config::SpeculationConfig;
use crate::error::{SpeculationRefusal, SpeculationResult};
use crate::mask::draw_at;
use crate::mode::{LossyProfile, VerificationMode};
use crate::phase::SpeculationPhase;
use crate::provider::{Proposal, ProviderId};
use crate::target::TargetOutput;
use std::fmt;
use tenta_processors::{LogicalRng, Logits};
use tenta_request_runtime::TokenId;
use tenta_structured_output::{GenerationState, GrammarLimits, TokenConstraint};

/// Why a proposed token was not accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectionReason {
    /// The active grammar does not allow the proposed token at this position.
    ConstraintDenied,
    /// The target would have produced a different token.
    TargetDisagreed,
    /// A lossy profile was in force and the proposed token did not reach its threshold.
    LossyThresholdNotReached,
}

impl RejectionReason {
    /// Parses a reason by name, refusing one this build does not have.
    pub fn parse(spelling: &str) -> SpeculationResult<Self> {
        match spelling {
            "constraint-denied" => Ok(Self::ConstraintDenied),
            "target-disagreed" => Ok(Self::TargetDisagreed),
            "lossy-threshold-not-reached" => Ok(Self::LossyThresholdNotReached),
            other => Err(SpeculationRefusal::UnknownRejectionReason {
                spelling: other.to_owned(),
            }),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConstraintDenied => "constraint-denied",
            Self::TargetDisagreed => "target-disagreed",
            Self::LossyThresholdNotReached => "lossy-threshold-not-reached",
        }
    }
}

impl fmt::Display for RejectionReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One token verification accepted, and which provider supplied it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcceptedToken {
    token: TokenId,
    position: u64,
    provider: ProviderId,
    lossy: bool,
}

impl AcceptedToken {
    #[must_use]
    pub const fn token(&self) -> TokenId {
        self.token
    }

    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    /// Which provider supplied this token. The card's *"explicit description of which provider supplied
    /// the accepted token"*, and it survives a merging composition policy because the attribution
    /// travels on the proposed token rather than on the proposal.
    #[must_use]
    pub const fn provider(&self) -> &ProviderId {
        &self.provider
    }

    /// Whether this token was accepted under a lossy profile rather than by agreeing with the
    /// target's own selection.
    #[must_use]
    pub const fn is_lossy(&self) -> bool {
        self.lossy
    }
}

/// The target's own token at the position where verification stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetCorrection {
    token: TokenId,
    position: u64,
}

impl TargetCorrection {
    #[must_use]
    pub const fn token(&self) -> TokenId {
        self.token
    }

    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }
}

/// How verification ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerificationOutcome {
    /// Every proposed token was accepted.
    Exhausted,
    /// The proposal was rejected at one offset, for one reason.
    Rejected {
        offset: usize,
        reason: RejectionReason,
        proposed: TokenId,
    },
    /// The caller stopped verification before it decided about offset `offset`.
    Interrupted { offset: usize },
}

impl VerificationOutcome {
    /// The name a refusal about this outcome uses.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exhausted => "a fully accepted",
            Self::Rejected { .. } => "a rejected",
            Self::Interrupted { .. } => "an interrupted",
        }
    }
}

/// What verification produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verification {
    position: u64,
    accepted: Vec<AcceptedToken>,
    correction: Option<TargetCorrection>,
    outcome: VerificationOutcome,
    examined: usize,
}

impl Verification {
    /// The generation position the proposal started at.
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    #[must_use]
    pub fn accepted(&self) -> &[AcceptedToken] {
        &self.accepted
    }

    /// The target's own token at the rejection position, if verification rejected one.
    #[must_use]
    pub const fn correction(&self) -> Option<TargetCorrection> {
        self.correction
    }

    #[must_use]
    pub const fn outcome(&self) -> VerificationOutcome {
        self.outcome
    }

    /// How many proposed tokens verification looked at.
    #[must_use]
    pub const fn examined(&self) -> usize {
        self.examined
    }

    /// The accepted prefix on its own, in order.
    #[must_use]
    pub fn accepted_prefix(&self) -> Vec<TokenId> {
        self.accepted.iter().map(AcceptedToken::token).collect()
    }

    /// The tokens a commit may take. The **only** definition of that list.
    ///
    /// The rejected proposal token is never in it. It is not detokenized, not committed and not
    /// counted, which is the flow's rule from the other side.
    ///
    /// What it takes an argument for is the one case verification cannot answer alone. A rejected
    /// proposal already carries the target's own token as its correction, so the list is the
    /// accepted prefix and that correction, and a caller offering a bonus token is refused. A
    /// **fully accepted** proposal has no correction and still owes the step a token — the target's
    /// own at the position after the accepted prefix — which costs a forward pass this type has no
    /// way to take, so the caller draws it and hands it in, and a caller that does not is refused.
    /// An interrupted verification decided nothing and commits nothing.
    ///
    /// This shape is deliberate. The session used to build the same list by hand, and the two
    /// disagreed: this one had no bonus-token branch at all, so a consumer following its doc
    /// comment would have committed one token fewer than the session's own state advanced by,
    /// every time a proposal was fully accepted. Now there is one list, and the case the two
    /// differed over is an argument that cannot be left out.
    pub fn committable(&self, bonus: Option<TokenId>) -> SpeculationResult<Vec<TokenId>> {
        let mut tokens = self.accepted_prefix();
        match (self.outcome, bonus) {
            (VerificationOutcome::Rejected { .. }, None) => {
                let correction =
                    self.correction
                        .ok_or(SpeculationRefusal::CommitWithoutVerification {
                            phase: SpeculationPhase::Verified,
                        })?;
                tokens.push(correction.token());
            }
            (VerificationOutcome::Exhausted, Some(bonus)) => tokens.push(bonus),
            (VerificationOutcome::Interrupted { .. }, _) => {
                return Err(SpeculationRefusal::CommitWithoutVerification {
                    phase: SpeculationPhase::PartialAcceptance,
                });
            }
            (outcome, offered) => {
                return Err(SpeculationRefusal::BonusTokenDoesNotMatchOutcome {
                    outcome: outcome.as_str(),
                    offered: offered.is_some(),
                });
            }
        }
        Ok(tokens)
    }

    /// The acceptance rate of this proposal: accepted tokens over tokens proposed.
    ///
    /// The correction is not in the numerator. It is the target's own work, not the draft's, and
    /// counting it would make a speculator that never guesses right look like one that guesses
    /// right once per step.
    #[must_use]
    pub fn acceptance_rate(&self, proposed: usize) -> f64 {
        if proposed == 0 {
            return 0.0;
        }
        self.accepted.len() as f64 / proposed as f64
    }
}

/// What verification is run against.
///
/// Chapter 25 spells this type `VerificationContext`. It is named
/// `ProposalVerificationContext` here because `tenta_ir_verifier::VerificationContext` already
/// holds that name for the context an *IR* verification runs in, and two different things under one
/// name is what `E137` refuses.
///
/// It owns its working copies of the history, the constraint's committed view and the generator,
/// because verification advances all three as it accepts and the session takes them back when it
/// commits. The constraint itself is borrowed: it is the request's, it has no fork, and restoring
/// it is [`crate::state::DecodeState`]'s rebuild-and-replay.
pub struct ProposalVerificationContext<'ctx> {
    config: &'ctx SpeculationConfig,
    limits: GrammarLimits,
    history: Vec<TokenId>,
    state: GenerationState,
    rng: LogicalRng,
    constraint: Option<&'ctx mut dyn TokenConstraint>,
}

impl<'ctx> ProposalVerificationContext<'ctx> {
    #[must_use]
    pub fn new(
        config: &'ctx SpeculationConfig,
        limits: GrammarLimits,
        history: Vec<TokenId>,
        state: GenerationState,
        rng: LogicalRng,
        constraint: Option<&'ctx mut dyn TokenConstraint>,
    ) -> Self {
        Self {
            config,
            limits,
            history,
            state,
            rng,
            constraint,
        }
    }

    #[must_use]
    pub const fn config(&self) -> &SpeculationConfig {
        self.config
    }

    #[must_use]
    pub const fn rng(&self) -> LogicalRng {
        self.rng
    }

    #[must_use]
    pub fn history(&self) -> &[TokenId] {
        &self.history
    }

    #[must_use]
    pub const fn state(&self) -> &GenerationState {
        &self.state
    }

    /// Draws the target's own token at one position, through the same door verification uses.
    ///
    /// This is the bonus token of a fully accepted proposal and the single token of a step that
    /// proposed nothing. It goes through [`draw_at`] rather than through a second selection, so
    /// there is no position in a generation whose token came from anywhere else.
    pub fn draw_next(
        &mut self,
        position: u64,
        logits: &mut Logits,
    ) -> SpeculationResult<crate::mask::PositionDraw> {
        draw_at(
            self.config,
            position,
            logits,
            &self.history,
            &mut self.rng,
            self.constraint.as_deref_mut(),
            &self.state,
        )
    }
}

/// Chapter 25's verification contract.
pub trait ProposalVerifier: Send + Sync {
    fn verify(
        &self,
        proposal: &Proposal,
        target: &TargetOutput,
        context: &mut ProposalVerificationContext<'_>,
    ) -> SpeculationResult<Verification>;
}

/// The verifier of this crate.
///
/// One type for both modes rather than two: the lossless rule is *"the target chose it"* and the
/// lossy rule is *"the target chose something else and the configured profile admits it anyway"*,
/// so a lossy verifier that forgot the first half would be a second acceptance rule. Here the first
/// half runs unconditionally and the profile is only ever consulted after it has said no.
#[derive(Clone, Copy, Debug, Default)]
pub struct StandardVerifier;

impl StandardVerifier {
    /// Verifies at most `limit` offsets of the proposal.
    ///
    /// `None` verifies the whole proposal. A `Some` is a preemption landing inside verification,
    /// which is one of the phases the card requires a rollback test for; it is not a way to accept
    /// less than the rule accepts.
    pub fn verify_bounded(
        &self,
        proposal: &Proposal,
        target: &TargetOutput,
        context: &mut ProposalVerificationContext<'_>,
        limit: Option<usize>,
    ) -> SpeculationResult<Verification> {
        target.admit(proposal)?;
        let position = proposal.position();
        let mut accepted: Vec<AcceptedToken> = Vec::new();
        let mut examined = 0_usize;

        for (offset, entry) in proposal.entries().iter().enumerate() {
            if limit.is_some_and(|bound| offset >= bound) {
                return Ok(Verification {
                    position,
                    accepted,
                    correction: None,
                    outcome: VerificationOutcome::Interrupted { offset },
                    examined,
                });
            }
            let at = position.checked_add(offset as u64).ok_or(
                SpeculationRefusal::ArithmeticOverflow {
                    subject: "the verified generation position",
                },
            )?;
            let mut logits = target.at(offset)?;
            let drawn = draw_at(
                context.config,
                at,
                &mut logits,
                &context.history,
                &mut context.rng,
                context.constraint.as_deref_mut(),
                &context.state,
            )?;
            examined = examined.saturating_add(1);

            let proposed = entry.token();
            let verdict = if drawn.token() == proposed {
                Verdict::Accept { lossy: false }
            } else if !drawn.allows(proposed)? {
                // Checked against the mask this very position was narrowed by, so a token the
                // grammar denies can never be accepted no matter what the profile says. This arm is
                // before the lossy arm on purpose: a lossy profile relaxes agreement with the
                // target, never the constraint.
                Verdict::Reject(RejectionReason::ConstraintDenied)
            } else {
                match context.config.mode() {
                    VerificationMode::Lossless => Verdict::Reject(RejectionReason::TargetDisagreed),
                    VerificationMode::Lossy(profile) => {
                        if admits(profile, proposed, &drawn) {
                            Verdict::Accept { lossy: true }
                        } else {
                            Verdict::Reject(RejectionReason::LossyThresholdNotReached)
                        }
                    }
                }
            };

            match verdict {
                Verdict::Accept { lossy } => {
                    accepted.push(AcceptedToken {
                        token: proposed,
                        position: at,
                        provider: entry.provider().clone(),
                        lossy,
                    });
                    context.history.push(proposed);
                    context.state.commit(proposed, &context.limits)?;
                    if let Some(constraint) = context.constraint.as_deref_mut() {
                        constraint.update(proposed)?;
                    }
                }
                Verdict::Reject(reason) => {
                    return Ok(Verification {
                        position,
                        accepted,
                        correction: Some(TargetCorrection {
                            token: drawn.token(),
                            position: at,
                        }),
                        outcome: VerificationOutcome::Rejected {
                            offset,
                            reason,
                            proposed,
                        },
                        examined,
                    });
                }
            }
        }

        Ok(Verification {
            position,
            accepted,
            correction: None,
            outcome: VerificationOutcome::Exhausted,
            examined,
        })
    }
}

impl ProposalVerifier for StandardVerifier {
    fn verify(
        &self,
        proposal: &Proposal,
        target: &TargetOutput,
        context: &mut ProposalVerificationContext<'_>,
    ) -> SpeculationResult<Verification> {
        self.verify_bounded(proposal, target, context, None)
    }
}

enum Verdict {
    Accept { lossy: bool },
    Reject(RejectionReason),
}

/// Whether a lossy profile admits a token the target did not choose.
fn admits(profile: LossyProfile, proposed: TokenId, drawn: &crate::mask::PositionDraw) -> bool {
    let ranked = drawn.draw().ranked();
    match profile {
        LossyProfile::TopKAgreement { k } => ranked
            .iter()
            .take(k as usize)
            .any(|(token, _)| *token == proposed),
        LossyProfile::ProbabilityRatio { floor } => {
            let probability = |wanted: TokenId| {
                ranked
                    .iter()
                    .find(|(token, _)| *token == wanted)
                    .map(|(_, probability)| *probability)
            };
            match (probability(proposed), probability(drawn.token())) {
                (Some(proposed), Some(chosen)) if chosen > 0.0 => proposed / chosen >= floor,
                // Either token is absent from the ranked candidates, or the chosen one has no
                // probability to take a ratio against. A token absent from the ranked set is one a
                // truncation stage removed, and a lossy profile relaxes *agreement with the
                // target*, never the truncation the target's own distribution went through — so the
                // answer is no, and it is no for a reason rather than as a fallthrough.
                _ => false,
            }
        }
    }
}
