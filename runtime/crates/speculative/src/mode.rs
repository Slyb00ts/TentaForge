// =============================================================================
// File: mode.rs
// Description: The verification mode: `Lossless` by construction, and lossy profiles that exist
//              only as explicit configuration.
// Example: let mode = VerificationMode::parse("lossless")?;
// =============================================================================

use crate::error::{SpeculationRefusal, SpeculationResult};
use std::fmt;
use tenta_request_runtime::canonical::CanonicalWriter;

/// A lossy acceptance rule.
///
/// Both of these accept a draft token the target would **not** have chosen, which is why chapter 25
/// allows them only as explicit configuration that enters the execution fingerprint. Neither is a
/// default and neither can be reached by leaving a field out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LossyProfile {
    /// Accepts a draft token that is among the target's `k` best candidates.
    TopKAgreement { k: u32 },
    /// Accepts a draft token whose probability is at least `floor` of the target's own token's.
    ProbabilityRatio { floor: f64 },
}

impl LossyProfile {
    /// Parses a profile by name, refusing one this build does not have.
    pub fn parse(spelling: &str, parameter: f64) -> SpeculationResult<Self> {
        match spelling {
            "top-k-agreement" => {
                let k = if parameter.is_finite()
                    && parameter >= 1.0
                    && parameter <= f64::from(u32::MAX)
                {
                    parameter as u32
                } else {
                    return Err(SpeculationRefusal::UnknownLossyProfile {
                        spelling: format!("{spelling}({parameter})"),
                    });
                };
                Ok(Self::TopKAgreement { k })
            }
            "probability-ratio" => {
                if !parameter.is_finite() || parameter <= 0.0 || parameter > 1.0 {
                    return Err(SpeculationRefusal::UnknownLossyProfile {
                        spelling: format!("{spelling}({parameter})"),
                    });
                }
                Ok(Self::ProbabilityRatio { floor: parameter })
            }
            other => Err(SpeculationRefusal::UnknownLossyProfile {
                spelling: other.to_owned(),
            }),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TopKAgreement { .. } => "top-k-agreement",
            Self::ProbabilityRatio { .. } => "probability-ratio",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::TopKAgreement { .. } => 1,
            Self::ProbabilityRatio { .. } => 2,
        }
    }

    #[must_use]
    pub fn parameter(self) -> f64 {
        match self {
            Self::TopKAgreement { k } => f64::from(k),
            Self::ProbabilityRatio { floor } => floor,
        }
    }
}

impl fmt::Display for LossyProfile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}({})", self.as_str(), self.parameter())
    }
}

/// How a proposal is verified.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VerificationMode {
    /// The target's own draw decides: a proposed token is accepted if and only if it is the token
    /// the target's selection produced at that position.
    ///
    /// ## Exactly what this build does
    ///
    /// For each offset of the proposal, [`crate::verify::StandardVerifier`] runs the target's
    /// logits for that position through [`crate::mask::draw_at`] — the single selection function
    /// the path *without* speculation also calls, with the same sampling pipeline, the same
    /// constraint mask and the same per-position generator slot — and then accepts offset `i` if
    /// and only if `draw_at(target_logits[i]) == proposal[i]`. At the first disagreement
    /// verification stops; the token the target drew there becomes the correction and is what the
    /// commit takes. The draft's own distribution is never consulted.
    ///
    /// What follows from that is stronger than distributional equality: the committed sequence is,
    /// token for token, the *same realisation* the non-speculative path produces for the same
    /// prompt, seed and configuration — not another sample from the same law. That is what
    /// `speculative_matches_non_speculative_token_for_token` asserts, and it is true by
    /// construction rather than by argument.
    ///
    /// ## What this is not
    ///
    /// This is **not** rejection sampling. There is no draft distribution `q`, no `min(1, p/q)`
    /// acceptance test and no resample from the residual `(p - q)+` after a rejection. The two
    /// rules agree about the law of the committed tokens and disagree about acceptance: rejection
    /// sampling accepts an offset with probability `min(1, p/q)`, and this rule accepts it with the
    /// probability that the draft named the target's one seeded draw.
    ///
    /// ## Settled by `ADR-0006`
    ///
    /// Chapter 25 used to spell `Lossless` out as a mechanism — *"`Lossless` mode preserves the sampling
    /// distribution of the target model (rejection sampling)"* — which described an algorithm this
    /// engine does not have. `ADR-0006` (accepted by the PM on 2026-08-25) replaces that sentence:
    /// in this engine `Lossless` is **realisation equality with the non-speculative path**, and a
    /// rejection-sampling rule, which guarantees another sample from the same law rather than the
    /// same sample, would be a *different mode* rather than a different implementation of this one.
    /// The reason is the frozen-token contract of `ADR-0002`: a rule that may legally return
    /// different tokens cannot be checked against frozen tokens at all.
    ///
    /// What follows for observability is not cosmetic. The number reported under
    /// `MetricKind::SpeculationAcceptanceRate` is a **realisation-agreement rate** — the share of
    /// drafted tokens that named the target's own seeded draw — and not the acceptance rate of
    /// rejection sampling. A scheduler (`TF-P02-020`) tuned against one number is not tuned against
    /// the other. See [`crate::metrics::SpeculationMetrics::acceptance_rate`].
    Lossless,
    /// An explicitly configured rule that may accept a token the target would not have chosen.
    Lossy(LossyProfile),
}

impl VerificationMode {
    /// Parses a mode by name.
    ///
    /// `lossless` is the only name that parses to a mode with no further configuration. A lossy
    /// mode is [`Self::lossy`] and needs a profile, so a configuration file with a misspelled mode
    /// cannot land on one, and neither can a missing field.
    pub fn parse(spelling: &str) -> SpeculationResult<Self> {
        match spelling {
            "lossless" => Ok(Self::Lossless),
            other => Err(SpeculationRefusal::UnknownVerificationMode {
                spelling: other.to_owned(),
            }),
        }
    }

    #[must_use]
    pub const fn lossy(profile: LossyProfile) -> Self {
        Self::Lossy(profile)
    }

    #[must_use]
    pub const fn is_lossy(self) -> bool {
        matches!(self, Self::Lossy(_))
    }

    #[must_use]
    pub const fn profile(self) -> Option<LossyProfile> {
        match self {
            Self::Lossless => None,
            Self::Lossy(profile) => Some(profile),
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Lossless => 0,
            Self::Lossy(profile) => 0x1000 + profile.code(),
        }
    }

    pub(crate) fn write_canonical(self, writer: &mut CanonicalWriter) {
        writer.u32(self.code());
        match self {
            Self::Lossless => writer.list(0),
            Self::Lossy(profile) => {
                writer.list(1);
                writer.text(profile.as_str());
                writer.u64(profile.parameter().to_bits());
            }
        }
    }
}

impl fmt::Display for VerificationMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lossless => formatter.write_str("lossless"),
            Self::Lossy(profile) => write!(formatter, "lossy:{profile}"),
        }
    }
}
