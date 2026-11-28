// =============================================================================
// File: profile.rs
// Description: A state encoding profile: the format, the optional algorithm, what it does about
//              outliers and residuals, and what it promises about error.
// Example: profile.reference().matches(&other)?
// =============================================================================

use crate::canonical::CanonicalWriter;
use crate::encoding::error_contract::StateErrorContract;
use crate::encoding::instance::StateCalibrationMode;
use crate::encoding::schema::{CodeKind, StateEncodingSchema, StateEncodingSchemaRef};
use crate::error::{StateRefusal, StateResult};
use std::fmt;
use tenta_core_types::ContentHash;
use tenta_device::state::StateEncodingProfilePattern;
use tenta_memory::StateBackingRule;
use tenta_quant::{NumericStorageDescriptor, RegisteredSemanticId};

/// A full reference to one profile.
///
/// Six fields and every one of them is compared. Chapter 17.3 spells the rule out because the
/// shortcut is so tempting: an identifier alone is illegal in a policy, a backing rule, a map, a
/// capability allowlist, a manifest and a handoff, and the same identifier with a different version
/// or body hash is a *conflict* rather than an update in place.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateEncodingProfileRef {
    name: String,
    version: u32,
    body_hash: ContentHash,
    schema: StateEncodingSchemaRef,
}

impl StateEncodingProfileRef {
    /// Builds a reference, refusing a name outside the canonical charset.
    pub fn new(
        name: &str,
        version: u32,
        body_hash: ContentHash,
        schema: StateEncodingSchemaRef,
    ) -> StateResult<Self> {
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        {
            return Err(StateRefusal::MalformedSemanticName);
        }
        Ok(Self {
            name: name.to_owned(),
            version,
            body_hash,
            schema,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    #[must_use]
    pub const fn body_hash(&self) -> &ContentHash {
        &self.body_hash
    }

    #[must_use]
    pub const fn schema(&self) -> &StateEncodingSchemaRef {
        &self.schema
    }

    /// The pattern this profile matches in a capability graph.
    ///
    /// A pattern is a name and a version and *not* a body hash: a transcode graph declares what a
    /// device can convert between, and a device cannot enumerate every body that will ever be
    /// written under a profile name. The body hash is checked where an actual representation is —
    /// in the map, the manifest and the registry lookup.
    pub fn pattern(&self) -> StateResult<StateEncodingProfilePattern> {
        StateEncodingProfilePattern::new(&self.name, self.version).map_err(Into::into)
    }

    /// Refuses a reference that agrees on the name and differs anywhere else.
    ///
    /// The refusal names which field differed, because a version skew and a body that moved under a
    /// stable version are two different operational problems.
    pub fn matches(&self, other: &Self) -> StateResult<()> {
        if self.name != other.name {
            return Err(StateRefusal::ProfileNotFound {
                name: other.name.clone(),
            });
        }
        if self.version != other.version {
            return Err(StateRefusal::ProfileConflict {
                name: self.name.clone(),
                field: ProfileField::Version,
            });
        }
        if self.body_hash != other.body_hash {
            return Err(StateRefusal::ProfileConflict {
                name: self.name.clone(),
                field: ProfileField::BodyHash,
            });
        }
        if self.schema.name() != other.schema.name() {
            return Err(StateRefusal::ProfileConflict {
                name: self.name.clone(),
                field: ProfileField::SchemaName,
            });
        }
        if self.schema.version() != other.schema.version() {
            return Err(StateRefusal::ProfileConflict {
                name: self.name.clone(),
                field: ProfileField::SchemaVersion,
            });
        }
        if self.schema.hash() != other.schema.hash() {
            return Err(StateRefusal::ProfileConflict {
                name: self.name.clone(),
                field: ProfileField::SchemaHash,
            });
        }
        Ok(())
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text("state-encoding-profile-ref");
        writer.text(&self.name);
        writer.u32(self.version);
        writer.digest(&self.body_hash);
        writer.text(self.schema.name());
        writer.u32(self.schema.version());
        writer.digest(self.schema.hash());
    }
}

impl fmt::Display for StateEncodingProfileRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}/v{} @ {}",
            self.name, self.version, self.schema
        )
    }
}

/// Which field of a profile reference disagreed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProfileField {
    Version,
    BodyHash,
    SchemaName,
    SchemaVersion,
    SchemaHash,
    Body,
}

impl ProfileField {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Version => "version",
            Self::BodyHash => "body hash",
            Self::SchemaName => "schema name",
            Self::SchemaVersion => "schema version",
            Self::SchemaHash => "schema hash",
            Self::Body => "body",
        }
    }
}

impl fmt::Display for ProfileField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Where the encoding sits relative to the positional transform.
///
/// It is part of the format, not a note about it: the same numbers encoded before and after a
/// rotary transform are different numbers, and a profile that did not say which would let a kernel
/// read one as the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum PositionalStage {
    BeforePositional,
    AfterPositional,
}

impl PositionalStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BeforePositional => "before-positional",
            Self::AfterPositional => "after-positional",
        }
    }
}

/// What the profile keeps at full precision alongside the encoded body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResidualTail {
    positions: u32,
}

impl ResidualTail {
    /// A tail, refusing a length of zero — a tail that keeps nothing is not a tail.
    pub fn of(positions: u32) -> StateResult<Self> {
        if positions == 0 {
            return Err(StateRefusal::MalformedSemanticName);
        }
        Ok(Self { positions })
    }

    #[must_use]
    pub const fn positions(self) -> u32 {
        self.positions
    }
}

/// A kind of sidecar the profile produces.
///
/// Sidecars are part of the object set: a primary block without the scales that decode it is not a
/// decodable block, which is why [`crate::encoding::manifest::StateBlockObjectSet`] treats them as
/// one unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum OutlierSidecarKind {
    Scales,
    ZeroPoints,
    Codebook,
    Rotation,
    OutlierIndex,
    OutlierValues,
}

impl OutlierSidecarKind {
    pub const ALL: [Self; 6] = [
        Self::Scales,
        Self::ZeroPoints,
        Self::Codebook,
        Self::Rotation,
        Self::OutlierIndex,
        Self::OutlierValues,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scales => "scales",
            Self::ZeroPoints => "zero-points",
            Self::Codebook => "codebook",
            Self::Rotation => "rotation",
            Self::OutlierIndex => "outlier-index",
            Self::OutlierValues => "outlier-values",
        }
    }
}

impl fmt::Display for OutlierSidecarKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One static format contract for state.
///
/// Note what is *not* here: a `QuantSpec`. There is no constructor, no conversion and no field that
/// takes one, which is the structural half of "the two contracts are separate". The numeric layer
/// they share is `tenta-quant`'s descriptor and registry, and sharing that is the point — it is
/// what stops this crate from growing a second spelling of FP8.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateEncodingProfile {
    reference: StateEncodingProfileRef,
    storage_alias: RegisteredSemanticId,
    storage: NumericStorageDescriptor,
    algorithm: Option<RegisteredSemanticId>,
    parameters: ContentHash,
    stage: PositionalStage,
    residual_tail: Option<ResidualTail>,
    sidecars: Vec<OutlierSidecarKind>,
    calibration: StateCalibrationMode,
    error_contract: Option<StateErrorContract>,
    backing: StateBackingRule,
}

impl StateEncodingProfile {
    /// Builds a profile and checks it against its schema.
    ///
    /// The storage format is named by its registry alias and resolved through the registry, never
    /// handed over as a loose descriptor. That is what makes chapter 8's role rule reach the state
    /// path: `StorageType::resolve` refuses an entry that did not declare the `Storage` role, so a
    /// compute-only format — TF32 is the one the chapter names — cannot become a state storage
    /// format here. A bare descriptor carries no role and could not be refused at all.
    ///
    /// Three further refusals happen here rather than at use: a code the schema does not admit, an
    /// algorithmic profile whose registry entry is not resolvable, and a lossy profile with no error
    /// contract. The last is chapter 17.3's rule — a lossy format that promises nothing cannot be
    /// planned — and catching it at construction means no policy can ever resolve to one.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        reference: StateEncodingProfileRef,
        schema: &StateEncodingSchema,
        storage_alias: RegisteredSemanticId,
        registry: &tenta_quant::NumericRegistry,
        algorithm: Option<RegisteredSemanticId>,
        parameters: ContentHash,
        stage: PositionalStage,
        residual_tail: Option<ResidualTail>,
        sidecars: Vec<OutlierSidecarKind>,
        calibration: StateCalibrationMode,
        error_contract: Option<StateErrorContract>,
        backing: StateBackingRule,
    ) -> StateResult<Self> {
        if schema.reference() != reference.schema() {
            return Err(StateRefusal::ProfileConflict {
                name: reference.name().to_owned(),
                field: ProfileField::SchemaHash,
            });
        }
        let storage = tenta_quant::StorageType::resolve(storage_alias.clone(), registry)?
            .descriptor(registry)?
            .clone();
        let kind = CodeKind::of(storage.code());
        if !schema.admits_code(kind) {
            return Err(StateRefusal::CodeNotAdmittedBySchema { code: kind });
        }
        if algorithm.is_some() && !schema.admits_code(CodeKind::Registered) {
            return Err(StateRefusal::CodeNotAdmittedBySchema {
                code: CodeKind::Registered,
            });
        }
        let mut sidecars = sidecars;
        sidecars.sort_unstable();
        sidecars.dedup();
        Ok(Self {
            reference,
            storage_alias,
            storage,
            algorithm,
            parameters,
            stage,
            residual_tail,
            sidecars,
            calibration,
            error_contract,
            backing,
        })
    }

    #[must_use]
    pub const fn reference(&self) -> &StateEncodingProfileRef {
        &self.reference
    }

    #[must_use]
    pub const fn storage(&self) -> &NumericStorageDescriptor {
        &self.storage
    }

    /// Refuses a profile the device does not declare, and a microscaled or algorithmic profile
    /// without a conformance profile behind it.
    ///
    /// Chapter 8: "NVFP4, MXFP4 and other microscaled state carry no default quality promise. They
    /// are legal for a specific component, workload, kernel and device only if
    /// `StateEncodingCapabilities` and conformance confirm the declared `StateErrorContract`."
    /// Legal-by-default is exactly the silent fallback the chapter forbids, so the three conditions
    /// are three refusals here:
    ///
    /// - the device declares this profile pattern at all;
    /// - a microscaled or registered-algorithmic code declares an error contract, because there is
    ///   no promise without one;
    /// - the contract names a quality conformance profile the device also declares, because a
    ///   promise nothing measures is not a promise.
    ///
    /// A plain, exact code — an IEEE float, an integer — needs none of the last two: it makes no
    /// claim that has to be measured.
    ///
    /// ## Why the registry is a parameter
    ///
    /// `StateEncodingCapabilities::supported_profiles` is a list of
    /// `tenta_device::state::StateEncodingProfilePattern`, and that type is `canonical_ref!` —
    /// a name and a `u32` version, nothing else. A device cannot name a body, so a pattern match
    /// is a match on an identifier, and this card's own invariant is that an identifier is never
    /// enough: *every* reference to a profile compares ID, version, body hash and schema
    /// ID/version/hash, and equality of digests alone does not do.
    ///
    /// The gap that left is concrete. A device declares `("kv-nvfp4", 1)` for one audited NVFP4
    /// body; an operator builds a *different* profile under the same name and version — other
    /// parameters, other sidecars, therefore another body hash — and the pattern still matches, so
    /// the device's allowlist admits a body it never audited.
    ///
    /// `tenta-device` is another card's crate and the pattern type cannot grow a body hash here.
    /// What can be closed here is the other end: the profile being admitted must be the profile
    /// this process registered under that exact reference. [`StateEncodingProfileRegistry::resolve`]
    /// compares the whole reference and recomputes the registered body's digest, registration
    /// refuses a second body under one name and version as a conflict, and the equality below
    /// pins the two to the same value. So the pattern still selects by name and version, and what
    /// it selects is a body that was checked.
    pub fn admit_on_device(
        &self,
        capabilities: &tenta_device::state::StateEncodingCapabilities,
        registry: &crate::encoding::registry::StateEncodingProfileRegistry,
    ) -> StateResult<()> {
        // The declared body hash is the hash of *this* body first: without it a profile could
        // carry the registered profile's reference over different contents and match it below.
        self.admit_body_hash()?;
        let registered = registry.resolve(&self.reference)?;
        if registered != self {
            return Err(StateRefusal::ProfileConflict {
                name: self.reference.name().to_owned(),
                field: ProfileField::Body,
            });
        }
        let pattern = tenta_device::state::StateEncodingProfilePattern::new(
            self.reference.name(),
            self.reference.version(),
        )?;
        if !capabilities.supported_profiles.contains(&pattern) {
            return Err(StateRefusal::ProfileNotDeclaredByDevice {
                profile: self.reference.name().to_owned(),
            });
        }
        let kind = CodeKind::of(self.storage.code());
        let needs_conformance = matches!(kind, CodeKind::Microscaled | CodeKind::Registered)
            || self.algorithm.is_some();
        if !needs_conformance {
            return Ok(());
        }
        let Some(contract) = &self.error_contract else {
            return Err(StateRefusal::MicroscaledWithoutErrorContract {
                profile: self.reference.name().to_owned(),
            });
        };
        let Some(quality) = contract.quality_profile() else {
            return Err(StateRefusal::LossyEdgeWithoutQualityProfile {
                contract: contract.id(),
            });
        };
        if !capabilities.numerical_profiles.contains(quality) {
            return Err(StateRefusal::ConformanceProfileNotDeclaredByDevice {
                profile: quality.to_string(),
            });
        }
        Ok(())
    }

    /// The registry alias the storage format was named by.
    #[must_use]
    pub const fn storage_alias(&self) -> &RegisteredSemanticId {
        &self.storage_alias
    }

    /// The registered algorithm, if this profile is an algorithmic one.
    ///
    /// A `RegisteredSemanticId` and never a name: KIVI, KVQuant and TurboQuant are entries in
    /// `tenta-quant`'s registry with a namespace, a name, a version and a schema hash, and an
    /// entry without all four does not resolve.
    #[must_use]
    pub const fn algorithm(&self) -> Option<&RegisteredSemanticId> {
        self.algorithm.as_ref()
    }

    #[must_use]
    pub const fn parameters(&self) -> &ContentHash {
        &self.parameters
    }

    #[must_use]
    pub const fn stage(&self) -> PositionalStage {
        self.stage
    }

    #[must_use]
    pub const fn residual_tail(&self) -> Option<ResidualTail> {
        self.residual_tail
    }

    #[must_use]
    pub fn sidecars(&self) -> &[OutlierSidecarKind] {
        &self.sidecars
    }

    #[must_use]
    pub const fn calibration(&self) -> &StateCalibrationMode {
        &self.calibration
    }

    /// The contract this profile's own step carries, if it is lossy.
    #[must_use]
    pub const fn error_contract(&self) -> Option<&StateErrorContract> {
        self.error_contract.as_ref()
    }

    #[must_use]
    pub const fn backing(&self) -> &StateBackingRule {
        &self.backing
    }

    /// Whether this profile's format is exact.
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        self.error_contract.is_none()
    }

    /// The canonical body of this profile, which is what its `body_hash` must be.
    pub fn body_digest(&self) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("state-encoding-profile-body");
        writer.text(self.reference.name());
        writer.u32(self.reference.version());
        writer.text(self.reference.schema().name());
        writer.u32(self.reference.schema().version());
        writer.digest(self.reference.schema().hash());
        writer.text(&self.storage_alias.to_string());
        writer.text(&format!("{:?}", self.storage));
        match &self.algorithm {
            Some(id) => {
                writer.text("algorithm");
                writer.text(id.namespace().as_str());
                writer.text(id.name().as_str());
                writer.u32(id.version().get());
                writer.digest(id.schema_hash());
            }
            None => writer.text("no-algorithm"),
        }
        writer.digest(&self.parameters);
        writer.text(self.stage.as_str());
        match self.residual_tail {
            Some(tail) => {
                writer.text("residual-tail");
                writer.u32(tail.positions());
            }
            None => writer.text("no-residual-tail"),
        }
        writer.u64(self.sidecars.len() as u64);
        for sidecar in &self.sidecars {
            writer.text(sidecar.as_str());
        }
        self.calibration.encode(&mut writer);
        match &self.error_contract {
            Some(contract) => contract.encode(&mut writer),
            None => writer.text("exact"),
        }
        writer.text(&format!("{:?}", self.backing));
        writer.hash(crate::canonical::schema("state-encoding-profile", 1)?)
    }

    /// Refuses a profile whose declared body hash is not the hash of its body.
    ///
    /// This is what makes a reference by hash mean anything: the registry checks it once, at
    /// registration, so every later comparison of a body hash is a comparison of something that was
    /// verified against the body it names.
    pub fn admit_body_hash(&self) -> StateResult<()> {
        let digest = self.body_digest()?;
        if &digest != self.reference.body_hash() {
            return Err(StateRefusal::ProfileConflict {
                name: self.reference.name().to_owned(),
                field: ProfileField::Body,
            });
        }
        Ok(())
    }
}
