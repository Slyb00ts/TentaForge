// =============================================================================
// File: logprobs.rs
// Description: Logprobs and top-logprobs, together with the capture identity that decides whether
//              two captures are comparable at all.
// Example: let capture = LogprobCapture::under(identity); capture.record(&draw, 3)?;
// =============================================================================

//! Chapter 19: *"The bundle version, tokenizer, processor, prompt and generation settings are part
//! of the identity of a logprob capture. A change of any of them invalidates the comparison, even
//! when the final text is the same."*
//!
//! That sentence is the whole reason this module exists as more than a `Vec<f64>`. Two captures
//! whose text is identical are *not* evidence that two builds agree if they were taken under
//! different tokenizers: the same string can be spelled by different token sequences with different
//! probabilities, and a comparison that ignored the tokenizer would call two different answers
//! equal.
//!
//! So a [`LogprobCapture`] carries a [`CaptureIdentity`], and [`LogprobCapture::compare`] refuses a
//! comparison across identities rather than answering it. The refusal is the finding.

use crate::error::{ProcessorRefusal, ProcessorResult};
use crate::sampling::SamplingDraw;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::TokenId;
use tenta_request_runtime::canonical::CanonicalWriter;

/// The schema version of the capture identity encoding.
pub const LOGPROB_CAPTURE_SCHEMA_VERSION: u32 = 1;

/// Everything that has to be equal for two captures to be comparable.
///
/// The five fields are the five chapter 19 names. They are all required — there is no constructor
/// that leaves one out, so a capture cannot be taken without saying what it was taken under.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureIdentity {
    bundle_version: ContentHash,
    tokenizer: ContentHash,
    processors: ContentHash,
    prompt: ContentHash,
    generation_settings: ContentHash,
    identity: ContentHash,
}

impl CaptureIdentity {
    /// Seals an identity from its five parts.
    pub fn seal(
        bundle_version: ContentHash,
        tokenizer: ContentHash,
        processors: ContentHash,
        prompt: ContentHash,
        generation_settings: ContentHash,
    ) -> ProcessorResult<Self> {
        let mut writer = CanonicalWriter::new();
        writer.u32(LOGPROB_CAPTURE_SCHEMA_VERSION);
        for part in [
            &bundle_version,
            &tokenizer,
            &processors,
            &prompt,
            &generation_settings,
        ] {
            writer.digest(part);
        }
        let domain = SchemaId::new("logprob-capture-identity", LOGPROB_CAPTURE_SCHEMA_VERSION)?;
        let identity = writer.hash(domain)?;
        Ok(Self {
            bundle_version,
            tokenizer,
            processors,
            prompt,
            generation_settings,
            identity,
        })
    }

    /// The digest of the whole identity.
    #[must_use]
    pub const fn digest(&self) -> &ContentHash {
        &self.identity
    }

    #[must_use]
    pub const fn bundle_version(&self) -> &ContentHash {
        &self.bundle_version
    }

    #[must_use]
    pub const fn tokenizer(&self) -> &ContentHash {
        &self.tokenizer
    }

    #[must_use]
    pub const fn processors(&self) -> &ContentHash {
        &self.processors
    }

    #[must_use]
    pub const fn prompt(&self) -> &ContentHash {
        &self.prompt
    }

    #[must_use]
    pub const fn generation_settings(&self) -> &ContentHash {
        &self.generation_settings
    }

    /// Which of the five parts differs, for a refusal that says something an operator can act on.
    #[must_use]
    pub fn first_difference(&self, other: &Self) -> Option<&'static str> {
        for (label, left, right) in [
            (
                "the bundle version",
                &self.bundle_version,
                &other.bundle_version,
            ),
            ("the tokenizer", &self.tokenizer, &other.tokenizer),
            ("the processors", &self.processors, &other.processors),
            ("the prompt", &self.prompt, &other.prompt),
            (
                "the generation settings",
                &self.generation_settings,
                &other.generation_settings,
            ),
        ] {
            if left != right {
                return Some(label);
            }
        }
        None
    }
}

/// One token's logprob and the alternatives ranked beside it.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    token: TokenId,
    logprob: f64,
    top: Vec<(TokenId, f64)>,
}

impl TokenLogprob {
    #[must_use]
    pub const fn token(&self) -> TokenId {
        self.token
    }

    /// The natural logarithm of the selected token's probability. Never positive.
    #[must_use]
    pub const fn logprob(&self) -> f64 {
        self.logprob
    }

    /// The `top_logprobs` alternatives, best first.
    #[must_use]
    pub fn top(&self) -> &[(TokenId, f64)] {
        &self.top
    }
}

/// A request's logprob stream.
#[derive(Clone, Debug, PartialEq)]
pub struct LogprobCapture {
    identity: CaptureIdentity,
    entries: Vec<TokenLogprob>,
}

impl LogprobCapture {
    /// An empty capture under one identity.
    #[must_use]
    pub const fn under(identity: CaptureIdentity) -> Self {
        Self {
            identity,
            entries: Vec::new(),
        }
    }

    #[must_use]
    pub const fn identity(&self) -> &CaptureIdentity {
        &self.identity
    }

    #[must_use]
    pub fn entries(&self) -> &[TokenLogprob] {
        &self.entries
    }

    /// Records one step from the draw the pipeline produced.
    ///
    /// The probabilities come from [`SamplingDraw::ranked`], which is the distribution the token was
    /// actually drawn from — after every narrowing stage. A capture built from the raw logits would
    /// report a probability the sampler never used.
    pub fn record(&mut self, draw: &SamplingDraw, top_logprobs: usize) -> ProcessorResult<()> {
        let selected = draw
            .ranked()
            .iter()
            .find(|(token, _)| *token == draw.token())
            .ok_or(ProcessorRefusal::NoCandidateRemains {
                stage: "a draw whose token is not in its own ranking",
            })?;
        let top = draw
            .ranked()
            .iter()
            .take(top_logprobs)
            .map(|(token, probability)| (*token, log_of(*probability)))
            .collect();
        self.entries.push(TokenLogprob {
            token: draw.token(),
            logprob: log_of(selected.1),
            top,
        });
        Ok(())
    }

    /// Compares two captures, refusing the comparison when they were not taken under the same
    /// identity.
    ///
    /// The refusal names the first field that differs. Answering `false` would be worse than
    /// useless: it looks like a numerical disagreement and it is not one.
    pub fn compare(&self, other: &Self) -> ProcessorResult<bool> {
        if let Some(field) = self.identity.first_difference(&other.identity) {
            return Err(ProcessorRefusal::ProcessorIdentityMismatch {
                expected: format!("a capture taken under the same {field}"),
                found: format!("a capture whose {field} differs"),
            });
        }
        Ok(self.entries == other.entries)
    }
}

/// The natural logarithm of a probability, with zero mapping to negative infinity.
fn log_of(probability: f64) -> f64 {
    if probability > 0.0 {
        probability.ln()
    } else {
        f64::NEG_INFINITY
    }
}
