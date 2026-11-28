// =============================================================================
// File: role.rs
// Description: The roles a bundle component can hold, and how many of each one bundle schema
//              version allows.
// Example: RoleRegistry::for_schema(BundleSchemaVersion::V1)?.rule(&role)?
// =============================================================================

//! Chapter 19 puts cardinality on the *schema version*, not on the manifest: "Cardinality is
//! defined per role and bundle schema version; for example there is exactly one target, and
//! multiple auxiliary roles are allowed only explicitly."
//!
//! Two things follow. The target is not in this table at all — it is a single field of the
//! manifest, so "exactly one" is the type rather than a check. And a role nobody wrote a rule for
//! is refused: `Custom(AuxiliaryRoleId)` is an extension point, and an extension point that
//! defaults to "one is fine" is a hole, not an extension point.

use crate::error::{BundleVariantSubject, ModelRuntimeRefusal, ModelRuntimeResult};
use std::collections::BTreeMap;
use std::fmt;
use tenta_quant::SemanticName;
use tenta_security::CanonicalWriter;

/// The identity of a role this build did not name itself.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AuxiliaryRoleId {
    name: SemanticName,
    version: u32,
}

impl AuxiliaryRoleId {
    #[must_use]
    pub const fn new(name: SemanticName, version: u32) -> Self {
        Self { name, version }
    }

    #[must_use]
    pub fn name(&self) -> &SemanticName {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }
}

impl fmt::Display for AuxiliaryRoleId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/v{}", self.name, self.version)
    }
}

/// What a component is to the target.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AuxiliaryModelRole {
    MultiTokenPrediction,
    DraftSpeculation,
    VerificationAssistant,
    VisionProjector,
    AudioEncoder,
    AudioCodec,
    Tokenizer,
    Processor,
    /// A role introduced outside this build. It carries no rule of its own — a registry must have
    /// one for it before a bundle naming it can load.
    Custom(AuxiliaryRoleId),
}

impl AuxiliaryModelRole {
    /// The roles this build names itself. `Custom` is not among them, by construction.
    pub const BUILT_IN: &'static [Self] = &[
        Self::MultiTokenPrediction,
        Self::DraftSpeculation,
        Self::VerificationAssistant,
        Self::VisionProjector,
        Self::AudioEncoder,
        Self::AudioCodec,
        Self::Tokenizer,
        Self::Processor,
    ];

    /// The role's canonical spelling.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::MultiTokenPrediction => "multi-token-prediction",
            Self::DraftSpeculation => "draft-speculation",
            Self::VerificationAssistant => "verification-assistant",
            Self::VisionProjector => "vision-projector",
            Self::AudioEncoder => "audio-encoder",
            Self::AudioCodec => "audio-codec",
            Self::Tokenizer => "tokenizer",
            Self::Processor => "processor",
            Self::Custom(id) => id.name().as_str(),
        }
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        // The tag separates a built-in from a custom role whose name happens to be spelled the
        // same, so `Custom("tokenizer")` and `Tokenizer` are not one value in the digest.
        match self {
            Self::MultiTokenPrediction => writer.u32(1),
            Self::DraftSpeculation => writer.u32(2),
            Self::VerificationAssistant => writer.u32(3),
            Self::VisionProjector => writer.u32(4),
            Self::AudioEncoder => writer.u32(5),
            Self::AudioCodec => writer.u32(6),
            Self::Tokenizer => writer.u32(7),
            Self::Processor => writer.u32(8),
            Self::Custom(id) => {
                writer.u32(9);
                writer.text(id.name().as_str());
                writer.u32(id.version());
            }
        }
    }
}

impl fmt::Display for AuxiliaryModelRole {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Custom(id) => write!(formatter, "custom:{id}"),
            other => formatter.write_str(other.as_str()),
        }
    }
}

/// How many components one role may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RoleCardinality {
    /// At most one. This is the answer for every role a bundle schema did not explicitly open up.
    ZeroOrOne,
    /// Any number, because the role is meaningfully plural — several MTP heads, several processors.
    ZeroOrMore,
}

impl RoleCardinality {
    /// Whether this many components in the role is allowed.
    #[must_use]
    pub const fn admits(self, found: usize) -> bool {
        match self {
            Self::ZeroOrOne => found <= 1,
            Self::ZeroOrMore => true,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZeroOrOne => "zero or one",
            Self::ZeroOrMore => "zero or more",
        }
    }
}

impl fmt::Display for RoleCardinality {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a schema version says about one role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoleRule {
    cardinality: RoleCardinality,
    requires_target: bool,
}

impl RoleRule {
    #[must_use]
    pub const fn new(cardinality: RoleCardinality, requires_target: bool) -> Self {
        Self {
            cardinality,
            requires_target,
        }
    }

    #[must_use]
    pub const fn cardinality(self) -> RoleCardinality {
        self.cardinality
    }

    /// Whether a component in this role is meaningless without the target it was fitted to.
    ///
    /// Chapter 19: a component "cannot be ... run on its own if its role requires a
    /// target".
    #[must_use]
    pub const fn requires_target(self) -> bool {
        self.requires_target
    }
}

/// The bundle schema version a manifest is canonicalised and validated under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BundleSchemaVersion {
    V1,
}

impl BundleSchemaVersion {
    /// The version this build writes.
    pub const CURRENT: Self = Self::V1;

    #[must_use]
    pub const fn number(self) -> u32 {
        match self {
            Self::V1 => 1,
        }
    }

    /// Reads a version number, refusing one this build does not implement.
    ///
    /// A newer schema is not "close enough" to an older one: the cardinality table and the
    /// canonical encoding both hang off this number.
    pub fn from_number(number: u32) -> ModelRuntimeResult<Self> {
        match number {
            1 => Ok(Self::V1),
            _ => Err(ModelRuntimeRefusal::UnknownVariant {
                subject: BundleVariantSubject::BundleSchemaVersion,
            }),
        }
    }
}

/// The roles one schema version admits, and the rule for each.
///
/// Built-in roles come from the version's own table. Custom roles have to be registered by the
/// caller before a bundle naming one can load — the loader consumes this, it does not build it from
/// what the manifest happened to declare, because a manifest that could introduce its own role
/// could also introduce its own cardinality.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoleRegistry {
    version: BundleSchemaVersion,
    custom: BTreeMap<AuxiliaryRoleId, RoleRule>,
}

impl RoleRegistry {
    /// The built-in table for a schema version.
    ///
    /// Plural roles are opened one at a time and for a stated reason. Multi-token prediction and
    /// draft speculation are plural because a bundle can carry several heads or several drafters
    /// and choose between them; processors are plural because a pipeline is a list. Everything else
    /// is at most one, which is the closed answer, not the convenient one.
    #[must_use]
    pub fn for_schema(version: BundleSchemaVersion) -> Self {
        Self {
            version,
            custom: BTreeMap::new(),
        }
    }

    /// Registers a rule for a role this build did not name.
    ///
    /// Returns the previous rule if the identity was already registered, so a caller cannot
    /// silently redefine a role's cardinality.
    pub fn register(&mut self, id: AuxiliaryRoleId, rule: RoleRule) -> Option<RoleRule> {
        self.custom.insert(id, rule)
    }

    #[must_use]
    pub const fn version(&self) -> BundleSchemaVersion {
        self.version
    }

    /// The rule for a role, refusing a custom role nobody registered.
    pub fn rule(&self, role: &AuxiliaryModelRole) -> ModelRuntimeResult<RoleRule> {
        match (self.version, role) {
            (BundleSchemaVersion::V1, AuxiliaryModelRole::MultiTokenPrediction) => {
                Ok(RoleRule::new(RoleCardinality::ZeroOrMore, true))
            }
            (BundleSchemaVersion::V1, AuxiliaryModelRole::DraftSpeculation) => {
                Ok(RoleRule::new(RoleCardinality::ZeroOrMore, true))
            }
            (BundleSchemaVersion::V1, AuxiliaryModelRole::VerificationAssistant) => {
                Ok(RoleRule::new(RoleCardinality::ZeroOrOne, true))
            }
            (BundleSchemaVersion::V1, AuxiliaryModelRole::VisionProjector) => {
                Ok(RoleRule::new(RoleCardinality::ZeroOrOne, true))
            }
            (BundleSchemaVersion::V1, AuxiliaryModelRole::AudioEncoder) => {
                Ok(RoleRule::new(RoleCardinality::ZeroOrOne, true))
            }
            (BundleSchemaVersion::V1, AuxiliaryModelRole::AudioCodec) => {
                Ok(RoleRule::new(RoleCardinality::ZeroOrOne, false))
            }
            (BundleSchemaVersion::V1, AuxiliaryModelRole::Tokenizer) => {
                Ok(RoleRule::new(RoleCardinality::ZeroOrOne, false))
            }
            (BundleSchemaVersion::V1, AuxiliaryModelRole::Processor) => {
                Ok(RoleRule::new(RoleCardinality::ZeroOrMore, false))
            }
            (BundleSchemaVersion::V1, AuxiliaryModelRole::Custom(id)) => self
                .custom
                .get(id)
                .copied()
                .ok_or(ModelRuntimeRefusal::UnknownVariant {
                    subject: BundleVariantSubject::AuxiliaryRole,
                }),
        }
    }
}
