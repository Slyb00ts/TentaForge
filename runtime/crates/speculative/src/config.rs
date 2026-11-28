// =============================================================================
// File: config.rs
// Description: One speculation configuration and the execution fingerprint it produces, which
//              carries the lossy mark or refuses.
// Example: let fingerprint = config.fingerprint()?;
// =============================================================================

use crate::budget::SpeculationBudget;
use crate::composition::CompositionPolicy;
use crate::error::{SpeculationRefusal, SpeculationResult};
use crate::mode::VerificationMode;
use crate::rng::SpeculationRngPolicy;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_processors::SamplingPipeline;
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_structured_output::VocabularySize;

/// The schema version of the speculation execution fingerprint encoding.
pub const SPECULATION_FINGERPRINT_SCHEMA_VERSION: u32 = 1;

/// Everything that decides what speculation does, in one value.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeculationConfig {
    mode: VerificationMode,
    policy: CompositionPolicy,
    budget: SpeculationBudget,
    rng: SpeculationRngPolicy,
    pipeline: SamplingPipeline,
    vocabulary: VocabularySize,
}

impl SpeculationConfig {
    /// Builds a configuration, refusing a policy that is past its own budget.
    pub fn new(
        mode: VerificationMode,
        policy: CompositionPolicy,
        budget: SpeculationBudget,
        rng: SpeculationRngPolicy,
        pipeline: SamplingPipeline,
        vocabulary: VocabularySize,
    ) -> SpeculationResult<Self> {
        policy.admit(&budget)?;
        Ok(Self {
            mode,
            policy,
            budget,
            rng,
            pipeline,
            vocabulary,
        })
    }

    #[must_use]
    pub const fn mode(&self) -> VerificationMode {
        self.mode
    }

    #[must_use]
    pub const fn policy(&self) -> &CompositionPolicy {
        &self.policy
    }

    #[must_use]
    pub const fn budget(&self) -> SpeculationBudget {
        self.budget
    }

    #[must_use]
    pub const fn rng(&self) -> SpeculationRngPolicy {
        self.rng
    }

    /// The sampling pipeline. **The same one the path without speculation runs**, which is the
    /// whole reason verification does not have a selection of its own.
    #[must_use]
    pub const fn pipeline(&self) -> &SamplingPipeline {
        &self.pipeline
    }

    #[must_use]
    pub const fn vocabulary(&self) -> VocabularySize {
        self.vocabulary
    }

    /// The same configuration with a different verification mode.
    ///
    /// Exists so the fingerprint test compares two fingerprints of configurations that differ in
    /// the mode and in nothing else.
    #[must_use]
    pub fn with_mode(&self, mode: VerificationMode) -> Self {
        Self {
            mode,
            ..self.clone()
        }
    }

    /// The execution fingerprint of this configuration.
    pub fn fingerprint(&self) -> SpeculationResult<SpeculationFingerprint> {
        let mut writer = CanonicalWriter::new();
        writer.u32(SPECULATION_FINGERPRINT_SCHEMA_VERSION);
        self.mode.write_canonical(&mut writer);
        self.policy.write_canonical(&mut writer);
        writer.u64(self.budget.proposal_length() as u64);
        writer.u64(self.budget.providers() as u64);
        writer.u64(self.budget.memory_bytes());
        writer.u64(self.rng.base());
        writer.u32(self.rng.stride());
        writer.u32(self.vocabulary.get());
        writer.digest(&self.pipeline.digest()?);
        let domain = SchemaId::new(
            "speculation-execution-fingerprint",
            SPECULATION_FINGERPRINT_SCHEMA_VERSION,
        )?;
        Ok(SpeculationFingerprint {
            digest: writer.hash(domain)?,
            lossy: self.mode.profile().map(|profile| profile.to_string()),
        })
    }
}

/// The fingerprint of one execution's speculation configuration.
///
/// Named for what it is rather than `ExecutionFingerprint`: `tenta_quant::ExecutionFingerprint` is
/// the *kernel launch's* determinism scope — backend, kernel version, parallel topology, operand
/// types, numeric contract — and this is the *request's* speculation configuration. Two different
/// things under one name is the confusion `E137` exists to stop.
///
/// It carries the lossy mark **separately** from the digest, because a digest alone cannot be
/// inspected: chapter 25 requires a lossy mode to be visible in the fingerprint, and a reader that
/// has to recompute the digest to find out is a reader that will not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculationFingerprint {
    digest: ContentHash,
    lossy: Option<String>,
}

impl SpeculationFingerprint {
    /// Takes a fingerprint as it was read back from a record or received from another node.
    ///
    /// Untrusted: [`Self::admit`] is what decides whether it describes the configuration about to
    /// run. This constructor is the only way to hold a fingerprint that does not, which is what
    /// makes the "lossy configuration with a lossless fingerprint" case testable at all.
    #[must_use]
    pub const fn declared(digest: ContentHash, lossy: Option<String>) -> Self {
        Self { digest, lossy }
    }

    #[must_use]
    pub const fn digest(&self) -> &ContentHash {
        &self.digest
    }

    /// Whether this fingerprint says a lossy verification mode was in force.
    #[must_use]
    pub const fn is_lossy(&self) -> bool {
        self.lossy.is_some()
    }

    /// The lossy profile this fingerprint names, if any.
    #[must_use]
    pub fn lossy_profile(&self) -> Option<&str> {
        self.lossy.as_deref()
    }

    /// Refuses a fingerprint that is not this configuration's.
    ///
    /// Two separate refusals, and the lossy one is checked first so the error names the reason that
    /// matters: a lossy run whose fingerprint does not say so is not a hash mismatch to be
    /// investigated, it is undeclared lossy execution.
    pub fn admit(&self, config: &SpeculationConfig) -> SpeculationResult<()> {
        if let Some(profile) = config.mode().profile()
            && !self.is_lossy()
        {
            return Err(SpeculationRefusal::LossyModeMissingFromFingerprint {
                profile: profile.to_string(),
            });
        }
        let expected = config.fingerprint()?;
        if expected != *self {
            return Err(SpeculationRefusal::FingerprintMismatch);
        }
        Ok(())
    }
}
