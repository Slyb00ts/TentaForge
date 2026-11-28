// =============================================================================
// File: lib.rs
// Description: The deployment model: a signed bundle of a target, its auxiliaries, its tokenizer
//              and its processors, the fail-closed loader that admits one, and the residency and
//              hot-replacement rules a served model lives under.
// Example: let bundle = loader.activate(&envelope, &artifacts, &verifier, ServingMode::MultiTenant)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! Chapter 19 says the deployment model is not a file of weights:
//!
//! > A deployment model is a versioned bundle, not by default a single weights file. The bundle
//! > binds the target model to auxiliary models, the tokenizer and processors through explicit roles.
//!
//! Everything in this crate follows from taking that literally, plus one sentence about how it is
//! activated:
//!
//! > Activation of a production bundle accepts only a verified `SignedModelBundleEnvelope`.
//!
//! ## Four properties, each of them a type rather than a rule
//!
//! **A bundle is activated only from a verified envelope.** [`ActivatedBundle`] has no public
//! constructor. The only producers are [`BundleLoader::activate`] and
//! [`BundleLoader::activate_as`], and both begin by verifying a [`SignedModelBundleEnvelope`].
//! There is no entry point that takes a bare [`ModelBundleManifest`], and therefore no path that
//! loads a component "beside" a signed bundle.
//!
//! **There is one canonical-body rule and no list of exclusions.** [`CanonicalBody`] holds a body
//! and nothing else; the self-hash, the signatures and the certificates are fields of the envelope,
//! which was created after the body. Nothing is excluded by name, so nothing can be excluded by
//! mistake, and a field called `artifact_hash` is hashed like every other field.
//!
//! **A digest is a bucket, not evidence.** [`SignedModelBundleEnvelope::verify`] rehashes and
//! compares; [`SignedModelBundleEnvelope::verify_as`] compares the fields a caller asked for, which
//! is the only thing that catches a store answering with a different, perfectly self-consistent,
//! correctly signed bundle.
//!
//! **A pickle is read as data or not at all.** [`PickleScanner`] implements no opcode that names,
//! imports, calls or builds anything, and [`PickleValue`] has no arm that could hold the result.
//!
//! ## What this crate is not
//!
//! Named so nobody assumes otherwise. The trust store, key rotation and revocation are outside this
//! card — the loader consumes a [`BundleSignaturePolicy`] and a `SignatureVerifier`, and owns
//! neither. Remote fetching of weights and its egress policy is outside. The scheduler's decision
//! to group requests with different adapters is `TF-P02-020`'s; what is here is only the compatibility
//! predicate, in `tenta-adapters`. The order of output transformations and the processors themselves
//! are `TF-P02-022`'s; what is here binds them as components and invalidates the fingerprint when
//! they change. Choosing a speculation provider is `TF-P02-021`'s; what is here is the
//! `DraftSpeculation` role as a node of the signed DAG.
//!
//! Two identities this crate uses live in other crates on purpose, and both are noted where they
//! are used: [`tenta_plan::ModelBundleId`], whose own documentation says it lives there only
//! because nothing owned it yet, and the signature vocabulary of `tenta-kernels`.

/// Two compilations that must fail, so the rules above are the compiler's and not a reviewer's.
///
/// **A bundle cannot be taken apart into the thing it was activated from.** `ActivatedBundle`'s
/// fields are private and there is no constructor, so the only way to hold one is through
/// [`BundleLoader::activate`] or [`BundleLoader::activate_as`] — both of which start by verifying a
/// signed envelope. That is what makes "activation of a production bundle accepts only a
/// verified `SignedModelBundleEnvelope`" a property of the types.
///
/// ```compile_fail
/// use tenta_model_runtime::{ActivatedBundle, ModelBundleManifest};
///
/// fn forge(bundle: ActivatedBundle) -> ModelBundleManifest {
///     let ActivatedBundle { manifest, .. } = bundle;
///     manifest
/// }
/// ```
///
/// **And the token that says a body verified cannot be minted.** `VerifiedBundleBody` is returned
/// by verification and by nothing else.
///
/// ```compile_fail
/// use tenta_model_runtime::VerifiedBundleBody;
///
/// fn claim() -> VerifiedBundleBody {
///     VerifiedBundleBody::default()
/// }
/// ```
pub mod verification_is_not_optional {}

pub mod activation;
pub mod auxiliary;
pub mod canonical;
pub mod compatibility;
pub mod component;
pub mod components_meta;
pub mod converter;
pub mod envelope;
pub mod error;
#[cfg(any(test, feature = "fixture"))]
pub mod fixture;
mod irbind;
pub mod loader;
pub mod manifest;
pub mod residency;
pub mod role;
pub mod weights;

#[cfg(test)]
mod tests;

pub use activation::{ModelRegistry, ModelSnapshot};
pub use auxiliary::{
    AcceptedOutputSemantics, AuxiliaryModelContract, ComponentInputAbi, ComponentOutputAbi,
    ComponentOutputKind, HiddenStateTapContract, HiddenStateTapPoint,
    QuantizationCompatibilityRule, TargetCompatibilityFingerprint, TargetModelProfile,
};
pub use canonical::{Canonical, CanonicalBody, CanonicalWrite, canonical_hash};
pub use compatibility::{BundleCompatibilityContract, BundleFingerprint, WeightArtifactBinding};
pub use component::{
    ComponentArtifactSet, ComponentId, ComponentKind, ComponentRelation, ModelBundleComponentEdge,
    ModelComponentRef, ResolvedComponentArtifact,
};
pub use components_meta::{
    ArtifactProvenance, BundlePolicyClass, ProcessorComponentContract, ServingMode,
    TokenizerComponentContract, TokenizerNormalization,
};
pub use converter::{
    ConvertedCheckpoint, ConvertedTensor, DEFAULT_CONVERTED_DTYPES, IsolatedConverter,
    MAX_CHECKPOINT_BYTES, MAX_PICKLE_DEPTH, MAX_PICKLE_MEMO, MAX_PICKLE_OPCODES, MAX_PICKLE_STACK,
    PICKLE_PROTOCOL_RANGE, PickleScanner, PickleValue, allowlist_names,
    default_conversion_allowlist, report,
};
pub use envelope::{
    BundleSignature, BundleSignaturePolicy, BundleSignatureScope, SignedModelBundleEnvelope,
    SignerCertificateRef, VerifiedBundleBody,
};
pub use error::{
    BundleVariantSubject, ComponentCheck, LoadProtocolViolation, ModelArithmeticSite,
    ModelLoadInterrupted, ModelRuntimeRefusal, ModelRuntimeResult, PickleDefect,
    SignaturePolicyDefect,
};
pub use loader::{ActivatedBundle, BundleLoader};
pub use manifest::{ModelBundleManifest, ModelBundleVersion};
pub use residency::{
    ColdStartPhase, ColdStartReport, ColdStartTimer, ModelEvictionPolicy,
    ModelEvictionPolicy as ModelSwapPolicy, ModelReservation, ResidencyLedger, ResidentModel,
    ResidentModelKey,
};
pub use role::{
    AuxiliaryModelRole, AuxiliaryRoleId, BundleSchemaVersion, RoleCardinality, RoleRegistry,
    RoleRule,
};
pub use weights::{
    ArtifactMetadata, ArtifactStage, CanonicalMappingProgress, CanonicalNameScheme,
    CanonicalTensorMapping, CanonicalTensorName, GgufMetadataUsage, GgufWeightSource,
    MAX_ARTIFACT_TENSORS, ManifestStage, MappedStage, MetadataScalar, ModelGraphBuildInput,
    ModelGraphBuildTarget, ModelGraphBuilder, ModelGraphCauseView, ModelGraphConstruction,
    ModelGraphOutcome, ModelLoadBody, ModelLoadBudget, ModelLoadCauseView, ModelLoadOutcome,
    ModelLoadPhaseState, ModelLoadPurpose, ModelLoadSource, ModelLoadSourceCauseView,
    ModelLoadStep, ModelMappingInput, RegistryStage, ResolvedWeightMapping, RetainedModelGraph,
    RetainedModelLoad, SafetensorsWeightSource, SourceTensorDescriptor, TensorDimensionOrder,
    TensorRegistry, TensorRegistryProgress, WeightArtifactFormat, WeightArtifactSource,
    gguf_metadata_array_digest,
};

// The bundle identity and the signature vocabulary are other crates', and are re-exported here so a
// consumer of a bundle does not have to depend on `tenta-plan` and `tenta-kernels` to name the
// pieces of one. Re-exporting rather than redeclaring is the point.
pub use tenta_kernels::{ArtifactSignature, SignatureAlgorithm, SignatureVerifier, SignerKeyId};
// The element type a component ABI is declared in is `tenta-model-formats`', and appears in this
// crate's public signatures, so a caller can name it without adding that dependency.
pub use tenta_model_formats::{QuantizationType, SafetensorsDtype};
pub use tenta_plan::ModelBundleId;

pub use weights::{
    BitOrder, NpyWeightSource, PackedBoundary, PaddingPolicy, SidecarRole, SourceArtifactFact,
    SourceDerivation, SourceEncoding, SourceEndian, SourcePayload, SourceRange,
    SourceSidecarBinding, SourceStorageGeometry, SourceTransformIdentity, SourceTraversal,
    SourceUse, SourceValueIdentity, SparseIndexLayout, WireScalarEncoding, WireValueChunk,
    source_artifact_facts_digest,
};

pub use weights::NpzWeightSource;

pub use weights::SafetensorsSetWeightSource;

pub use weights::{
    OnnxAssociationBuilder, OnnxAssociationPartial, OnnxAssociationRefusal, OnnxConversionProgress,
    OnnxConversionStep, OnnxInputSlot, OnnxNodeAssociation, OnnxOutputAssociation, OnnxOutputSlot,
    OnnxProducer, OnnxSourceAssociations, OnnxSourceConstruction, OnnxTensorPart,
    OnnxTensorProgress, OnnxValueAssociation, OnnxValueRole, OnnxWeightSource,
};

pub use weights::{
    OnnxArtifactPartial, OnnxArtifactRefusal, OnnxGraphAllowance, OnnxGraphArtifact,
    OnnxGraphBuildPartial, OnnxGraphBuildRefusal, OnnxGraphBuilder, OnnxGraphConstruction,
    OnnxGraphPrepareRefusal, OnnxInferencePartial, OnnxInferenceRefusal, OnnxInferredNode,
    OnnxPortList, build_onnx_graph, onnx_graph_profile, onnx_graph_profile_for,
    onnx_materialization_bound, prepare_onnx_graph,
};

pub use weights::{
    OnnxNodeSchema, OnnxSchemaBuildPartial, OnnxSchemaBuildRefusal, OnnxSchemaBuilder,
    OnnxSchemaGraph, OnnxSchemaPartial, OnnxSchemaRefusal, OnnxSchemaRefusalKind,
    OnnxSchemaResolution,
};
