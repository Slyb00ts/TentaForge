// =============================================================================
// File: instance.rs
// Description: A profile resolved: the parameters that were actually chosen, the calibration that
//              produced them, and the error contract this instance carries.
// Example: instance.digest()?
// =============================================================================

use crate::canonical::CanonicalWriter;
use crate::encoding::error_contract::StateErrorContract;
use crate::encoding::profile::StateEncodingProfileRef;
use crate::error::{StateRefusal, StateResult};
use std::fmt;
use tenta_core_types::ContentHash;

/// How the parameters of an instance were arrived at.
///
/// Chapter 17.3 draws the line between the two online variants and it matters for durability: an
/// evolving `CalibrationState` is a state of its own — it has a version, a checkpoint, a handoff and
/// a publication through `StepCommit` — while a derivable result is a content-addressed function of
/// committed input and can be recomputed. The second still contributes its hash to the instance,
/// because an instance that did not name the calibration it used could not be reproduced.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateCalibrationMode {
    /// No calibration: the profile's parameters are its own.
    Static,
    /// Calibrated once, offline, from a named dataset.
    Offline { dataset: ContentHash },
    /// Calibrated online into an evolving state, which is a `StateKind::CalibrationState` with its
    /// own versions and its own publication.
    OnlineEvolving {
        calibration_state: crate::identity::StateId,
    },
    /// Derivable from committed input, the profile version and a deterministic algorithm.
    Derivable(DerivableCalibrationResult),
}

impl StateCalibrationMode {
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Offline { .. } => "offline",
            Self::OnlineEvolving { .. } => "online-evolving",
            Self::Derivable(_) => "derivable",
        }
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.as_str());
        match self {
            Self::Static => {}
            Self::Offline { dataset } => writer.digest(dataset),
            Self::OnlineEvolving { calibration_state } => writer.u64(calibration_state.get()),
            Self::Derivable(result) => result.encode(writer),
        }
    }

    /// The hash this mode contributes to an instance.
    pub fn digest(&self) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.encode(&mut writer);
        writer.hash(crate::canonical::schema("state-calibration-mode", 1)?)
    }
}

/// A calibration result that can be recomputed instead of stored.
///
/// Three inputs and nothing else: the committed input it was computed from, the profile version it
/// was computed under, and the deterministic algorithm that computed it. A result that depended on
/// anything else would not be derivable, and the hash below would be a hash of a claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerivableCalibrationResult {
    committed_input: ContentHash,
    profile_version: u32,
    algorithm: ContentHash,
}

impl DerivableCalibrationResult {
    #[must_use]
    pub const fn new(
        committed_input: ContentHash,
        profile_version: u32,
        algorithm: ContentHash,
    ) -> Self {
        Self {
            committed_input,
            profile_version,
            algorithm,
        }
    }

    #[must_use]
    pub const fn committed_input(&self) -> &ContentHash {
        &self.committed_input
    }

    #[must_use]
    pub const fn profile_version(&self) -> u32 {
        self.profile_version
    }

    #[must_use]
    pub const fn algorithm(&self) -> &ContentHash {
        &self.algorithm
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.digest(&self.committed_input);
        writer.u32(self.profile_version);
        writer.digest(&self.algorithm);
    }
}

/// The identity of one resolved instance: the digest of everything in it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateEncodingInstanceId(ContentHash);

impl StateEncodingInstanceId {
    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }

    /// Takes an identity as it was read back from a manifest.
    ///
    /// It is not a constructor for a *new* instance — that is [`StateEncodingInstance::resolve`],
    /// which computes the identity from the contents. This is for a value that arrived from
    /// outside, and `admit_identity` is what checks one.
    #[must_use]
    pub const fn from_hash(hash: ContentHash) -> Self {
        Self(hash)
    }
}

impl fmt::Display for StateEncodingInstanceId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "instance:")?;
        for byte in self.0.digest().iter().take(4) {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// A profile, resolved.
///
/// Immutable by construction: there is no method that changes a field, and the identity is the
/// digest of the whole thing. Two instances that differ anywhere are two instances, which is what
/// lets a manifest name one and mean it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateEncodingInstance {
    profile: StateEncodingProfileRef,
    resolved_parameters: ContentHash,
    calibration: StateCalibrationMode,
    error_contract: Option<StateErrorContract>,
    id: StateEncodingInstanceId,
}

impl StateEncodingInstance {
    /// Resolves a profile into an instance.
    ///
    /// The identity is computed here and nowhere else, so an instance cannot exist with an identity
    /// that is not the digest of its own contents.
    pub fn resolve(
        profile: StateEncodingProfileRef,
        resolved_parameters: ContentHash,
        calibration: StateCalibrationMode,
        error_contract: Option<StateErrorContract>,
    ) -> StateResult<Self> {
        let mut writer = CanonicalWriter::new();
        writer.text("state-encoding-instance");
        profile.encode(&mut writer);
        writer.digest(&resolved_parameters);
        calibration.encode(&mut writer);
        match &error_contract {
            Some(contract) => contract.encode(&mut writer),
            None => writer.text("exact"),
        }
        let id = StateEncodingInstanceId(
            writer.hash(crate::canonical::schema("state-encoding-instance", 1)?)?,
        );
        Ok(Self {
            profile,
            resolved_parameters,
            calibration,
            error_contract,
            id,
        })
    }

    #[must_use]
    pub const fn id(&self) -> &StateEncodingInstanceId {
        &self.id
    }

    #[must_use]
    pub const fn profile(&self) -> &StateEncodingProfileRef {
        &self.profile
    }

    #[must_use]
    pub const fn resolved_parameters(&self) -> &ContentHash {
        &self.resolved_parameters
    }

    #[must_use]
    pub const fn calibration(&self) -> &StateCalibrationMode {
        &self.calibration
    }

    #[must_use]
    pub const fn error_contract(&self) -> Option<&StateErrorContract> {
        self.error_contract.as_ref()
    }

    #[must_use]
    pub const fn is_exact(&self) -> bool {
        self.error_contract.is_none()
    }

    /// Refuses an instance whose identity is not the digest of its contents.
    ///
    /// Unreachable through [`Self::resolve`], which is the point: a value that arrived from outside
    /// this process — a manifest read back, a handoff — goes through this before it is believed.
    pub fn admit_identity(&self) -> StateResult<()> {
        let recomputed = Self::resolve(
            self.profile.clone(),
            self.resolved_parameters.clone(),
            self.calibration.clone(),
            self.error_contract.clone(),
        )?;
        if recomputed.id() != self.id() {
            return Err(StateRefusal::InstanceIdentityMismatch);
        }
        Ok(())
    }
}

impl fmt::Display for StateEncodingInstance {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} of {}", self.id, self.profile)
    }
}
