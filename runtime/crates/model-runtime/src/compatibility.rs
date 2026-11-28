// =============================================================================
// File: compatibility.rs
// Description: The split chapter 19 insists on — what a bundle *is* semantically, and which bytes
//              happen to carry it right now.
// Example: BundleFingerprint::of(&manifest)?
// =============================================================================

//! > `BundleCompatibilityContract` separates semantic compatibility from the physical weight
//! > format. Swapping GGUF, safetensors or a vendor artifact does not change the bundle if the
//! > canonical tensor mapping and fingerprint remain compatible. A change of tokenizer, position
//! > encoding, output transform ordering, state schema or hidden-state tap changes the bundle
//! > fingerprint and invalidates dependent caches/artifacts.
//!
//! Two digests come out of one manifest and they answer different questions.
//!
//! The **body hash** covers everything, artifact bytes included, and is what the signature is over.
//! Re-exporting the same model from GGUF to safetensors produces a different body, so it needs a
//! new signature — which is correct: the new bytes were signed by somebody, or they were not.
//!
//! The **bundle fingerprint** covers only the semantic half, and a format swap leaves it alone. It
//! is what a cache key or a compiled artifact hangs off, so re-exporting a model does not throw
//! away every plan compiled against it, while changing its tokenizer does.

use crate::canonical::CanonicalWrite;
use crate::component::ComponentId;
use crate::error::{ModelRuntimeRefusal, ModelRuntimeResult};
use crate::irbind::{encode_position_encodings, encode_state_schema};
use crate::weights::{CanonicalTensorMapping, WeightArtifactFormat};
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_ir::{LayeredPositionEncoding, StateSchemaRef};
use tenta_security::CanonicalWriter;

/// Which physical artifact currently carries one component's weights.
///
/// It carries two digests because there are two questions and one digest could only ever answer the
/// narrower one.
///
/// - `canonical_shape_digest` — [`crate::weights::ResolvedWeightMapping::canonical_shape_digest`],
///   invariant to the container's names, its dimension order and its element encoding. Two bindings
///   agree here exactly when the two artifacts carry the same canonical weights at the same shapes.
///   This is what "the canonical tensor mapping remains compatible" means, and it is the digest a format
///   swap is checked against.
/// - `physical_encoding_digest` — [`crate::weights::ResolvedWeightMapping::physical_encoding_digest`],
///   which moves when a model is re-quantized. It is in the body and out of the semantic
///   fingerprint, so a re-quantization is visible and signed without invalidating every plan
///   compiled against the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightArtifactBinding {
    component: ComponentId,
    format: WeightArtifactFormat,
    artifact_hash: ContentHash,
    canonical_shape_digest: ContentHash,
    physical_encoding_digest: ContentHash,
}

impl WeightArtifactBinding {
    #[must_use]
    pub const fn new(
        component: ComponentId,
        format: WeightArtifactFormat,
        artifact_hash: ContentHash,
        canonical_shape_digest: ContentHash,
        physical_encoding_digest: ContentHash,
    ) -> Self {
        Self {
            component,
            format,
            artifact_hash,
            canonical_shape_digest,
            physical_encoding_digest,
        }
    }

    #[must_use]
    pub const fn component(&self) -> &ComponentId {
        &self.component
    }

    #[must_use]
    pub const fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }

    #[must_use]
    pub const fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }

    #[must_use]
    pub const fn canonical_shape_digest(&self) -> &ContentHash {
        &self.canonical_shape_digest
    }

    #[must_use]
    pub const fn physical_encoding_digest(&self) -> &ContentHash {
        &self.physical_encoding_digest
    }

    /// Whether another binding carries the same canonical weights at the same shapes as this one.
    ///
    /// Refuses across hash domains rather than answering `false`, so a digest taken over something
    /// else — including one taken under the version-1 shape domain, which encoded the container's
    /// dimension order and quantization — is a finding instead of a quiet "not compatible".
    pub fn carries_the_same_weights(&self, other: &Self) -> ModelRuntimeResult<bool> {
        self.canonical_shape_digest
            .try_equals(&other.canonical_shape_digest)
            .map_err(ModelRuntimeRefusal::Core)
    }

    /// Whether another binding stores those weights in the same element formats.
    ///
    /// The separate question. A GGUF k-quant of a BF16 export answers `true` to
    /// [`Self::carries_the_same_weights`] and `false` here, and both answers are correct: it is one
    /// model's weights, and they are not the same numbers.
    pub fn carries_the_same_element_encodings(&self, other: &Self) -> ModelRuntimeResult<bool> {
        self.physical_encoding_digest
            .try_equals(&other.physical_encoding_digest)
            .map_err(ModelRuntimeRefusal::Core)
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        self.component.encode(writer);
        self.format.encode(writer);
        writer.digest(&self.artifact_hash);
        writer.digest(&self.canonical_shape_digest);
        writer.digest(&self.physical_encoding_digest);
    }
}

/// What a bundle promises about compatibility, split into its two halves.
#[derive(Clone, Debug, PartialEq)]
pub struct BundleCompatibilityContract {
    /// Canonical weight names to container names. The *names* are semantic; what the current
    /// container calls them is not.
    pub canonical_tensor_mapping: CanonicalTensorMapping,
    /// How the model encodes position. Changing it changes the bundle's identity.
    pub position_encoding: Vec<LayeredPositionEncoding>,
    /// The state schemas the model's layers keep. Changing one changes the bundle's identity.
    pub state_schema: Vec<StateSchemaRef>,
    /// Which artifact carries which component right now. Physical: swapping one leaves the bundle's
    /// identity alone and produces a new body that needs a new signature.
    pub weight_bindings: Vec<WeightArtifactBinding>,
}

impl BundleCompatibilityContract {
    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) -> ModelRuntimeResult<()> {
        self.canonical_tensor_mapping.encode(writer);
        encode_position_encodings(&self.position_encoding, writer)?;
        writer.sequence(&self.state_schema, |writer, schema| {
            encode_state_schema(schema, writer);
        });
        writer.sequence(&self.weight_bindings, |writer, binding| {
            binding.encode(writer);
        });
        Ok(())
    }

    pub(crate) fn encode_semantic(&self, writer: &mut CanonicalWriter) -> ModelRuntimeResult<()> {
        self.canonical_tensor_mapping.encode_semantic(writer);
        encode_position_encodings(&self.position_encoding, writer)?;
        writer.sequence(&self.state_schema, |writer, schema| {
            encode_state_schema(schema, writer);
        });
        // The weight bindings' *shape* digests are semantic — a re-export that changed a tensor's
        // shape is a different model — while their formats, artifact hashes and element encodings
        // are not. The encoding digest is in `encode` above, so a re-quantization changes the body
        // that has to be signed; it is absent here, so it does not throw away compiled artifacts.
        let mut digests: Vec<&ContentHash> = self
            .weight_bindings
            .iter()
            .map(WeightArtifactBinding::canonical_shape_digest)
            .collect();
        digests.sort();
        writer.sequence(&digests, |writer, digest| writer.digest(digest));
        Ok(())
    }
}

/// The semantic identity of a bundle.
///
/// Computed from the manifest, never declared beside it. Chapter 19 lists exactly what invalidates
/// it — the tokenizer, the position encoding, the order of the output transforms, the state schema
/// and the hidden-state taps — and every one of those reaches this digest through the manifest's
/// own `encode_semantic`, so there is no second list of "what counts".
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BundleFingerprint(ContentHash);

impl BundleFingerprint {
    pub(crate) const fn from_hash(hash: ContentHash) -> Self {
        Self(hash)
    }

    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }

    /// Whether a dependent cache entry taken under another fingerprint is still valid.
    ///
    /// The answer is "only if they are the same fingerprint". It is written as a method rather than
    /// left to `==` at the call site so the invalidation rule has one place.
    pub fn still_covers(&self, dependent: &Self) -> ModelRuntimeResult<bool> {
        self.0
            .try_equals(&dependent.0)
            .map_err(ModelRuntimeRefusal::Core)
    }
}

impl fmt::Display for BundleFingerprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// The domain the semantic fingerprint is taken in.
///
/// Version **2** as of `TF-P02-023`. The semantic encoding carries the canonical shape digests, and
/// those are taken under a different rule than they were — one that no longer folds in the
/// container's dimension order and element encoding. A fingerprint recorded before that change
/// describes the same bundle under a rule this build does not use, and `still_covers` refuses across
/// domains, so a stale cache key is a finding rather than a quiet "not covered".
///
/// Version **3** as of the ADR-0012 amendment of 2026-10-07 (TF-P02-077): the tokenizer component
/// writes its beginning-of-sequence token as an optional value, so the semantic encoding of every
/// bundle changed with it.
pub(crate) fn fingerprint_domain() -> ModelRuntimeResult<SchemaId> {
    SchemaId::new("model-bundle-fingerprint", 3).map_err(ModelRuntimeRefusal::Core)
}
