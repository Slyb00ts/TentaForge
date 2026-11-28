// =============================================================================
// File: error.rs
// Description: Every way this crate refuses a bundle, a component, a checkpoint or a residency
//              decision, as data a caller can branch on.
// Example: Err(ModelRuntimeRefusal::ComponentCycle { component: id })
// =============================================================================

use crate::role::AuxiliaryModelRole;
use std::fmt;
use tenta_core_types::CoreError;
use tenta_graph::ConstructionPhase;
use tenta_security::SecurityRefusal;

use tenta_quant::NumericError;

pub type ModelRuntimeResult<T> = Result<T, ModelRuntimeRefusal>;

/// What kind of spelling was not recognised.
///
/// The spelling itself is never echoed back into the refusal: an unknown variant arrives from
/// outside the process, and a refusal that quotes it becomes a log-injection surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum BundleVariantSubject {
    /// An auxiliary role no schema version registered.
    AuxiliaryRole,
    /// A bundle schema version this build does not implement.
    BundleSchemaVersion,
    /// A weight artifact format with no registered reader.
    WeightArtifactFormat,
    /// A signature algorithm the policy does not name.
    SignatureAlgorithm,
    /// A serving mode this build does not know.
    ServingMode,
    /// A pickle opcode outside the data-only allowlist.
    PickleOpcode,
}

impl BundleVariantSubject {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AuxiliaryRole => "auxiliary role",
            Self::BundleSchemaVersion => "bundle schema version",
            Self::WeightArtifactFormat => "weight artifact format",
            Self::SignatureAlgorithm => "signature algorithm",
            Self::ServingMode => "serving mode",
            Self::PickleOpcode => "pickle opcode",
        }
    }
}

impl fmt::Display for BundleVariantSubject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which half of a component contract failed to line up with the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ComponentCheck {
    ArtifactHash,
    ArtifactVersion,
    ArtifactFormat,
    TargetFingerprint,
    VocabularySize,
    SpecialTokens,
    TokenizerNormalization,
    ChatTemplate,
    /// The store resolved the tokenizer's artifact without the facts read out of it, so the loader
    /// has nothing to compare the signed tokenizer contract against. Fail-closed: "we could not
    /// check" is a refusal, not a pass.
    TokenizerFactsUnread,
    InputDimensions,
    OutputDimensions,
    HiddenStateTapLayer,
    ProjectionShape,
    AcceptedOutputSemantics,
    SequenceAssembly,
    QuantizationCombination,
}

impl ComponentCheck {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ArtifactHash => "artifact hash",
            Self::ArtifactVersion => "artifact version",
            Self::ArtifactFormat => "artifact container format",
            Self::TargetFingerprint => "target compatibility fingerprint",
            Self::VocabularySize => "vocabulary size",
            Self::SpecialTokens => "special tokens",
            Self::TokenizerNormalization => "tokenizer normalization",
            Self::ChatTemplate => "chat template",
            Self::TokenizerFactsUnread => "tokenizer facts read from the artifact",
            Self::InputDimensions => "input dimensions",
            Self::OutputDimensions => "output dimensions",
            Self::HiddenStateTapLayer => "hidden-state tap layer",
            Self::ProjectionShape => "projection shape",
            Self::AcceptedOutputSemantics => "accepted-token semantics",
            Self::SequenceAssembly => "position and sequence assembly",
            Self::QuantizationCombination => "quantization combination",
        }
    }
}

impl fmt::Display for ComponentCheck {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Where an arithmetic step would have wrapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ModelArithmeticSite {
    TensorByteLength,
    TensorElementCount,
    ResidencyTotal,
    ColdStartTotal,
    CheckpointOffset,
}

/// Every refusal this crate can produce.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ModelRuntimeRefusal {
    /// An identity, counter or hash-domain refusal from `core-types`.
    Core(CoreError),
    /// A refusal from the canonical encoder or the authorization contract.
    Security(SecurityRefusal),
    /// A numerical declaration or registry association is invalid.
    Numeric(NumericError),
    /// The declared source payload is inconsistent with its finite storage geometry.
    SourceGeometryInvalid(&'static str),

    // ---- canonical bodies and envelopes -----------------------------------------------------
    /// The envelope's stored `body_hash` is not the hash of the body it carries.
    BodyHashMismatch,
    /// The envelope's schema version is not the one this build canonicalises under.
    BundleSchemaVersionMismatch { expected: u32, found: u32 },
    /// A lookup answered with a self-consistent body that is not the body that was asked for. The
    /// digest matched something; the fields did not match the request.
    SubstitutedBody { field: &'static str },
    /// The envelope carries no signature at all.
    UnsignedEnvelope,
    /// A signature did not verify over the body hash under the key it names.
    SignatureDoesNotVerify { key: String },
    /// The signature set does not satisfy the policy: too few signatures, or a key the policy does
    /// not admit, or an algorithm below the policy floor.
    SignaturePolicyUnsatisfied { reason: SignaturePolicyDefect },

    // ---- the component DAG ------------------------------------------------------------------
    /// An edge names a component the manifest never declared.
    UndeclaredComponent { component: String },
    /// The declared components contain a cycle; the named component is on it.
    ComponentCycle { component: String },
    /// A declared component is not reachable from the target.
    UnreachableComponent { component: String },
    /// Two components were declared under one identity.
    DuplicateComponent { component: String },
    /// A resolved artifact was offered for a component the signed body does not contain.
    ComponentOutsideSignature { component: String },
    /// A resolved artifact is missing for a component the signed body declares.
    ComponentArtifactMissing { component: String },
    /// The number of components in a role is not what the schema version allows.
    RoleCardinalityViolated {
        role: AuxiliaryModelRole,
        allowed: crate::role::RoleCardinality,
        found: usize,
    },
    /// A role the manifest's own declarations require is absent.
    MissingRequiredRole { role: AuxiliaryModelRole },
    /// A component failed one of the loader's field comparisons.
    ComponentContractViolated {
        component: String,
        check: ComponentCheck,
    },
    /// A role that only exists relative to a target was asked to run on its own.
    RoleRequiresTarget { role: AuxiliaryModelRole },

    // ---- activation policy --------------------------------------------------------------------
    /// A development-policy bundle was offered for multi-tenant serving.
    DevelopmentBundleInMultiTenantServing { bundle: String },

    // ---- weight artifacts ---------------------------------------------------------------------
    /// A format variant with no reader in this build. Never a guess at another reader.
    NoReaderForFormat {
        format: crate::weights::WeightArtifactFormat,
    },
    /// The source names a tensor the canonical mapping does not, or the other way round.
    TensorMappingMismatch { canonical_name: String },
    /// A naming scheme was asked to canonicalise a container tensor name it has no entry for.
    ///
    /// Never a passthrough and never a guess. A container spelling with no canonical name is a
    /// weight the graph builder could not bind, and chapter 19 forbids attaching a component
    /// heuristically; the table gains an entry, or the artifact is refused.
    UnknownContainerTensorName { scheme: &'static str, name: String },
    /// A source tensor's declared extent does not fit the artifact.
    TensorOutOfArtifact { name: String },
    /// Two source tensors were offered under one name.
    DuplicateSourceTensor { name: String },
    /// An arithmetic step would have wrapped.
    ArithmeticOverflow { site: ModelArithmeticSite },
    /// A bound this crate refuses to exceed was exceeded.
    LimitExceeded {
        name: &'static str,
        value: u64,
        limit: u64,
    },

    // ---- checkpoint conversion ------------------------------------------------------------------
    /// The format's deserializer runs code the file chose. Refused before a byte is parsed.
    ExecutableDeserializationRefused { format: &'static str },
    /// An opcode outside the data-only allowlist. The stream stops here; nothing is constructed.
    ForbiddenPickleOpcode { opcode: u8, offset: u64 },
    /// A well-formed opcode used in a way the data-only model does not have: a global reference, a
    /// reduce, an object construction.
    PickleStreamRefused { defect: PickleDefect, offset: u64 },
    /// A converted object's type is not on the allowlist.
    ConvertedTypeNotOnAllowlist { name: String },
    /// The converter process did not produce a verified report.
    ConverterProcessFailed { reason: String },

    // ---- residency, eviction and hot replacement ---------------------------------------------
    /// The residency budget for this device and tenant cannot hold the model. This is a refusal,
    /// not a trigger: an allocation never evicts.
    ResidencyBudgetExhausted {
        model: String,
        requested: u64,
        available: u64,
    },
    /// A request was offered for a model that is not resident and holds no reservation.
    ResidencyReservationMissing { model: String },
    /// The supplied reservation does not match the complete pending receipt.
    ResidencyReservationMismatch { model: String },
    /// A reservation was offered for a model that already holds one.
    ResidencyReservationAlreadyHeld { model: String },
    /// The policy was asked to evict and found no candidate it may take.
    NoEvictionCandidate { pinned: usize, resident: usize },
    /// A model was asked for and is not registered.
    UnknownModel { model: String },
    /// A model was published twice under one identity and version.
    DuplicateModelVersion { model: String, version: u64 },
    /// A cold start was reported without one of its three separately measured phases.
    ColdStartPhaseMissing { phase: &'static str },
    /// A thread panicked while holding the registry's lock, so what it was publishing is unknown.
    /// The registry refuses from then on rather than handing out a snapshot nobody can vouch for.
    RegistryPoisoned,
    /// The graph builder at the end of the common format path refused.
    ///
    /// The builder is a caller's type — an architecture builder for a family this crate knows
    /// nothing about — so its refusal arrives as its own text rather than as a variant here.
    GraphBuilderRefused { reason: String },
    /// A specification variant this build has no canonical encoding for.
    ///
    /// The upstream enums are `#[non_exhaustive]`, so a build linked against a newer `tenta-ir`
    /// can meet a variant this encoder was not written for. Refusing is the only safe answer: a
    /// wildcard that encoded it as "some other variant" would let two different specifications
    /// share a digest.
    UnencodableSpecification { subject: &'static str },
    /// A spelling this build does not know.
    UnknownVariant { subject: BundleVariantSubject },

    // ---- model-load lifecycle ---------------------------------------------------------------
    /// A model-load stage was called in a state that does not admit it: the wrong purpose, a
    /// source child that is not complete, out of order, a second time, or a builder that broke the
    /// build target contract (ADR-0012 amendment, original model-load stage ownership, rule R1 and
    /// R6 of the ONNX B1 charge contract). Deposited before any effect of the refused call.
    LoadProtocol {
        phase: ConstructionPhase,
        violation: LoadProtocolViolation,
    },
}

/// Which model-load lifecycle rule a call broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadProtocolViolation {
    /// The body's purpose does not include this stage.
    WrongPurpose,
    /// The source has no completed declaration and holds no cause of its own.
    SourceIncomplete,
    /// A stage was called before the stage it follows returned.
    StageMismatch,
    /// A stage that was already entered was called again.
    Reentry,
    /// A builder returned success without depositing its graph.
    BuildWithoutResult,
    /// A builder returned a marker whose cause it did not deposit.
    BuilderMarkerWithoutCause,
    /// The lender reported a budget stop without holding a cause.
    LenderContract,
}

/// Where and what kind of stop a model-load stage made. `Copy`, and owns nothing: the cause stays
/// with its owner and is selected by reference through `ModelLoadBody::cause`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelLoadInterrupted {
    /// The source child is incomplete and the source owner holds its own cause.
    Source,
    /// A typed `ModelRuntimeRefusal` is in the body's refusal slot (protocol refusals included).
    Refused { phase: ConstructionPhase },
    /// The body's lender holds a `ConstructionChargeRefusal`.
    Budget { phase: ConstructionPhase },
    /// A raw panic payload is in the body's panic slot.
    Panic { phase: ConstructionPhase },
    /// The builder deposited its own typed refusal in the build target.
    Builder { phase: ConstructionPhase },
}

impl fmt::Display for ModelLoadInterrupted {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ModelLoadInterrupted {}

/// Why a signature set did not satisfy the policy.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SignaturePolicyDefect {
    /// Fewer distinct admitted signatures than the policy requires.
    TooFewSignatures { required: usize, found: usize },
    /// A signature by a key the policy does not admit.
    KeyNotAdmitted { key: String },
    /// An algorithm below the policy's strength floor.
    AlgorithmTooWeak { floor_bits: u32, offered_bits: u32 },
    /// The certificate chain does not reach a root the policy names.
    ChainDoesNotReachRoot { key: String },
}

/// What a pickle stream did that the data-only model has no representation for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PickleDefect {
    /// A reference to a Python global. Resolving one is how a pickle names code to run.
    GlobalReference,
    /// A call. `REDUCE`, `NEWOBJ` and friends are the call opcodes.
    Call,
    /// A `__setstate__`-style build step over a constructed object.
    ObjectBuild,
    /// A persistent-id lookup, which hands control to the unpickler's environment.
    PersistentId,
    /// A protocol version this reader does not implement.
    UnsupportedProtocol,
    /// The stream ended before `STOP`.
    Truncated,
    /// A stack operation with nothing to operate on.
    StackUnderflow,
    /// A memo reference to a slot nothing wrote.
    UnknownMemoSlot,
    /// The stream declared a length that does not fit what remains.
    LengthOutOfStream,
    /// Bytes after `STOP`.
    TrailingBytes,
    /// The top-level object is not the allowlisted shape.
    NotADataOnlyDocument,
}

impl From<CoreError> for ModelRuntimeRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<SecurityRefusal> for ModelRuntimeRefusal {
    fn from(refusal: SecurityRefusal) -> Self {
        Self::Security(refusal)
    }
}

impl fmt::Display for ModelRuntimeRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ModelRuntimeRefusal {}
