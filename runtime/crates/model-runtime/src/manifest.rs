// =============================================================================
// File: manifest.rs
// Description: The bundle manifest of chapter 19, and the two digests taken over it.
// Example: let hash = CanonicalBody::of(manifest).hash()?;
// =============================================================================

use crate::auxiliary::{AuxiliaryModelContract, TargetModelProfile};
use crate::canonical::{Canonical, CanonicalWrite};
use crate::compatibility::{BundleCompatibilityContract, BundleFingerprint, fingerprint_domain};
use crate::component::{ModelBundleComponentEdge, ModelComponentRef};
use crate::components_meta::{
    ArtifactProvenance, ProcessorComponentContract, TokenizerComponentContract,
};
use crate::error::{ModelRuntimeRefusal, ModelRuntimeResult};
use crate::irbind::{encode_output_pipeline, encode_sequence_assembly};
use crate::role::BundleSchemaVersion;
use std::fmt;
use tenta_core_types::AddressedBody;
use tenta_ir::{ModelOutputTransformPipeline, MultimodalSequenceAssemblySpec};
use tenta_plan::ModelBundleId;
use tenta_security::CanonicalWriter;

/// The version of one bundle identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelBundleVersion(u64);

impl ModelBundleVersion {
    /// Builds a version, refusing zero: zero is the value a struct that was never filled in has.
    pub fn new(version: u64) -> ModelRuntimeResult<Self> {
        if version == 0 {
            return Err(ModelRuntimeRefusal::Core(
                tenta_core_types::CoreError::ZeroIdentity {
                    kind: tenta_core_types::IdentityKind::Request,
                },
            ));
        }
        Ok(Self(version))
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for ModelBundleVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}", self.0)
    }
}

/// Everything a bundle says about itself.
///
/// The fields are public and there is no constructor. A manifest carries no invariant of its own:
/// every rule chapter 19 states about it — acyclicity, reachability, declaration, cardinality,
/// signature scope — is checked by [`crate::loader`] against the *whole* activation, including the
/// artifacts a store resolved, which a constructor cannot see. Making the fields private and
/// half-validating them here would put the same rules in two places, which is the shape this tree
/// has already been bitten by; and the negative fixtures the loader is tested with have to be
/// constructible.
///
/// Two fields go beyond the list in chapter 19, for stated reasons:
///
/// - `schema_version`, because which canonicalisation and which cardinality table apply must be
///   inside the signature. A schema version carried outside the body would be an unauthenticated
///   choice of how to read the body.
/// - `target_profile`, because the loader is required to check "input/output dimensions", "vocab" and
///   the context an auxiliary was fitted to, and those numbers have to be signed to be worth
///   checking against.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelBundleManifest {
    pub id: ModelBundleId,
    pub version: ModelBundleVersion,
    pub schema_version: BundleSchemaVersion,
    pub target: ModelComponentRef,
    pub target_profile: TargetModelProfile,
    pub auxiliaries: Vec<AuxiliaryModelContract>,
    pub tokenizer: TokenizerComponentContract,
    pub processors: Vec<ProcessorComponentContract>,
    pub sequence_assembly: Option<MultimodalSequenceAssemblySpec>,
    pub output_transforms: ModelOutputTransformPipeline,
    pub compatibility: BundleCompatibilityContract,
    pub provenance: ArtifactProvenance,
    pub component_dag: Vec<ModelBundleComponentEdge>,
}

impl AddressedBody for ModelBundleManifest {
    const DOMAIN: &'static str = "model-bundle-manifest";
    /// Version **2** as of `TF-P02-023`. The body gained
    /// [`crate::compatibility::WeightArtifactBinding::physical_encoding_digest`], and its
    /// `canonical_shape_digest` is taken under a different rule, so a body hash computed before that
    /// change is not a hash of this body under this rule. Bumping the domain makes an old digest
    /// refuse comparison rather than compare unequal and read as "a different bundle".
    ///
    /// Version **3** as of the ADR-0012 amendment of 2026-10-07 (TF-P02-077): the tokenizer
    /// component writes its beginning-of-sequence token as an optional value, so every body's
    /// bytes changed and a version-2 digest is not a digest of a version-3 body.
    const DOMAIN_VERSION: u32 = 3;
}

impl Canonical for ModelBundleManifest {
    /// Every field of the struct above, in declaration order.
    ///
    /// `canonical_body_hashes_all_semantic_fields` reads the struct declaration out of this file
    /// and fails if a declared field is not named here, so a field added above and forgotten here
    /// is a failing test rather than a body two different manifests can share a digest for. Note
    /// that nothing skips a field for being called `*_hash`: `provenance` carries a `source_hash`
    /// and every component carries an `artifact_hash`, and all of them are in.
    fn encode(&self, writer: &mut CanonicalWriter) -> ModelRuntimeResult<()> {
        writer.text(self.id.as_str());
        writer.u64(self.version.get());
        writer.u32(self.schema_version.number());
        self.target.encode(writer);
        self.target_profile.encode(writer);
        writer.sequence(&self.auxiliaries, |writer, auxiliary| {
            auxiliary.encode(writer);
        });
        self.tokenizer.encode(writer);
        writer.sequence(&self.processors, |writer, processor| {
            processor.encode(writer);
        });
        encode_sequence_assembly(self.sequence_assembly.as_ref(), writer);
        encode_output_pipeline(&self.output_transforms, writer);
        self.compatibility.encode(writer)?;
        self.provenance.encode(writer);
        writer.sequence(&self.component_dag, |writer, edge| edge.encode(writer));
        Ok(())
    }
}

/// The manifest fields the semantic fingerprint deliberately leaves out.
///
/// [`ModelBundleManifest::fingerprint`] is a second walk over the same struct, and a second
/// enumeration of a field list is exactly the pair-that-must-agree-from-memory this tree keeps
/// paying for. It is not removable — the body hash covers what carries the bundle and the
/// fingerprint covers what the bundle *is*, so the two walks genuinely differ — so it is bound
/// instead: `bundle_fingerprint_enumerates_every_manifest_field` reads the struct declaration and
/// the body of `fingerprint` out of this file and requires every declared field to be either named
/// in that body or listed here, and every name listed here to be a declared field that the body
/// does **not** name. A field added above and forgotten below is a failing test.
///
/// One entry, and the reason for it: `provenance` is who built the bundle and when. Chapter 19's
/// invalidation list — tokenizer, position encoding, output transform ordering, state schema,
/// hidden-state tap — does not contain it, and a rebuild of the same bundle by the same rules must
/// not invalidate the caches keyed on this digest.
/// Compiled under `cfg(test)`, because the only thing that reads it is the check that binds it to
/// the struct. It is a statement about the fingerprint that has to be *verified*, not a value the
/// fingerprint consults at run time — `fingerprint` names its fields directly, and a list it looked
/// up instead would be a third place to keep in step rather than a second.
#[cfg(test)]
pub(crate) const FINGERPRINT_EXCLUDED_FIELDS: &[&str] = &["provenance"];

impl ModelBundleManifest {
    /// The body hash: the same rule and the same implementation every other body in this crate
    /// goes through.
    pub fn canonical_hash(&self) -> ModelRuntimeResult<tenta_core_types::ContentHash> {
        crate::canonical::canonical_hash(self)
    }

    /// The semantic fingerprint: what the bundle *is*, without the bytes that carry it.
    ///
    /// Chapter 19's invalidation list, realised: the tokenizer, the position encoding, the ordered
    /// output transforms, the state schema and every auxiliary's hidden-state taps go in; the
    /// artifact hashes, the container formats and the provenance do not.
    ///
    /// Which fields this walk may leave out is `FINGERPRINT_EXCLUDED_FIELDS`, and the two are
    /// bound by `bundle_fingerprint_enumerates_every_manifest_field` rather than by memory. The
    /// distinction between "the field is out" and "the field is in, by its semantic half" is real
    /// and is not the exclusion list's business: `target` is named here and contributes only its
    /// identity, because [`ModelComponentRef::encode_semantic`] is what a format swap must survive.
    pub fn fingerprint(&self) -> ModelRuntimeResult<BundleFingerprint> {
        let mut writer = CanonicalWriter::new();
        writer.text(self.id.as_str());
        writer.u64(self.version.get());
        writer.u32(self.schema_version.number());
        self.target.encode_semantic(&mut writer);
        self.target_profile.encode(&mut writer);
        writer.sequence(&self.auxiliaries, |writer, auxiliary| {
            auxiliary.encode_semantic(writer);
        });
        self.tokenizer.encode_semantic(&mut writer);
        writer.sequence(&self.processors, |writer, processor| {
            processor.encode_semantic(writer);
        });
        encode_sequence_assembly(self.sequence_assembly.as_ref(), &mut writer);
        encode_output_pipeline(&self.output_transforms, &mut writer);
        self.compatibility.encode_semantic(&mut writer)?;
        writer.sequence(&self.component_dag, |writer, edge| edge.encode(writer));
        let hash = writer
            .hash(fingerprint_domain()?)
            .map_err(ModelRuntimeRefusal::Security)?;
        Ok(BundleFingerprint::from_hash(hash))
    }
}
