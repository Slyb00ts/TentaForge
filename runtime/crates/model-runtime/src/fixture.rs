// =============================================================================
// File: fixture.rs
// Description: A complete signed bundle, the keyed verifier that signs it, and the negative
//              variants the refusal tests are built from.
// Example: let fixture = BundleFixture::valid()?; fixture.activate(ServingMode::MultiTenant)?;
// =============================================================================

//! Everything a bundle test needs, in one place, so that `tenta-adapters` and this crate's own
//! tests build the same bundle rather than two bundles that drift.
//!
//! ## The verifier is a keyed digest, and it is `tenta-kernels`'
//!
//! The verifier this module signs with is [`tenta_kernels::fixture::KeyedDigestVerifier`], not a
//! second one written here. It is a *keyed digest*, not a public-key signature: the party that
//! verifies could also have signed. It exists in that form because this workspace has exactly two
//! external crates, `sha2` and `libc`, and an asymmetric scheme is neither of them.
//!
//! What it does prove is everything about the *contract*: that the scope is derived from the body,
//! that verification happens over that scope, that a tampered body does not verify, that a key the
//! policy does not admit is refused, and that the algorithm floor is applied. Swapping in an
//! asymmetric algorithm is a registry entry — `SignatureAlgorithm` is a name and a strength, not an
//! enum — and no type in `envelope.rs` changes.
//!
//! It is behind the `fixture` feature, off by default, so a shipped library carries no verifier
//! that could be mistaken for a public-key one. That is `tenta-kernels`' rule, and this module is
//! inside it rather than beside it.

use crate::auxiliary::{
    AcceptedOutputSemantics, AuxiliaryModelContract, ComponentInputAbi, ComponentOutputAbi,
    ComponentOutputKind, HiddenStateTapContract, HiddenStateTapPoint,
    QuantizationCompatibilityRule, TargetCompatibilityFingerprint, TargetModelProfile,
};
use crate::compatibility::{BundleCompatibilityContract, WeightArtifactBinding};
use crate::component::{
    ComponentArtifactSet, ComponentId, ComponentKind, ComponentRelation, ModelBundleComponentEdge,
    ModelComponentRef, ResolvedComponentArtifact,
};
use crate::components_meta::{
    ArtifactProvenance, BundlePolicyClass, ProcessorComponentContract, ServingMode,
    TokenizerComponentContract, TokenizerNormalization,
};
use crate::envelope::{
    BundleSignature, BundleSignaturePolicy, BundleSignatureScope, SignedModelBundleEnvelope,
    SignerCertificateRef,
};
use crate::error::{ModelRuntimeRefusal, ModelRuntimeResult};
use crate::loader::{ActivatedBundle, BundleLoader};
use crate::manifest::{ModelBundleManifest, ModelBundleVersion};
use crate::role::{BundleSchemaVersion, RoleRegistry};
use crate::weights::{
    ArtifactMetadata, CanonicalTensorMapping, CanonicalTensorName, MetadataScalar, SourceEncoding,
    SourceTensorDescriptor, TensorDimensionOrder, WeightArtifactFormat, WeightArtifactSource,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use tenta_core_types::{ContentHash, SchemaId, SecureTimestamp};
use tenta_ir::{
    LayerAssignment, LayeredPositionEncoding, ModelOutputTransformPipeline,
    OutputTransformOrderingVersion, OutputTransformStage, OutputTransformStageKind,
    PositionEncodingSpec, RelativePositionSpec, StateSchemaRef,
};
use tenta_kernels::fixture::KeyedDigestVerifier;
use tenta_kernels::{
    ArtifactSignature, ProducerIdentity, PublisherIdentity, SignatureAlgorithm, SignerKeyId,
};
use tenta_model_formats::QuantizationType;
use tenta_plan::ModelBundleId;
use tenta_quant::{RegisteredSemanticId, SemanticName, SemanticNamespace, SemanticVersion};
use tenta_tokenizer::{SpecialTokenIds, TokenizerKind};

/// The declared byte length of [`CountingWeightSource`]'s one artifact.
const COUNTING_ARTIFACT_LEN: u64 = 4_096;

/// A source that reports whether anything ever read it.
///
/// Used by `adapter_outside_signed_dag_is_refused` to show the refusal happens before a byte of a
/// component's weights is touched.
///
/// There is no `Default`: a source with no artifact hash is not a source, and deriving one would
/// put a `None` where the trait has to answer with a reference.
#[derive(Debug)]
pub struct CountingWeightSource {
    format: WeightArtifactFormat,
    artifacts: Vec<crate::weights::SourceArtifactFact>,
    artifact_hash: ContentHash,
    metadata: ArtifactMetadata,
    tensors: Vec<SourceTensorDescriptor>,
    reads: std::sync::atomic::AtomicUsize,
}

impl CountingWeightSource {
    /// A GGUF-shaped source holding one tensor.
    pub fn gguf(artifact_hash: ContentHash) -> ModelRuntimeResult<Self> {
        let mut metadata = ArtifactMetadata::new();
        metadata.declare("general.architecture", MetadataScalar::Text("llama".into()))?;
        let format = WeightArtifactFormat::Gguf;
        // The fact table is built once, here (decision D2), with the values the accessor built on
        // every call before.
        let artifacts = vec![crate::weights::SourceArtifactFact {
            ordinal: 0,
            role: 0,
            relative_locator: "primary".into(),
            archive_member: None,
            format: format.clone(),
            byte_length: COUNTING_ARTIFACT_LEN,
            declared_hash: Some(artifact_hash.clone()),
            derivation: None,
        }];
        Ok(Self {
            format,
            artifacts,
            artifact_hash,
            metadata,
            tensors: vec![{
                let name: String = String::from("token_embd.weight");
                let dimensions = vec![8, 16];
                let order = TensorDimensionOrder::InnermostFirst;
                let encoding = SourceEncoding::gguf(
                    QuantizationType::F32,
                    3,
                    tenta_model_formats::GgufByteOrder::Little,
                )?;
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: 0,
                    length: 512,
                };
                let payload = crate::weights::SourcePayload::contiguous(
                    &encoding,
                    &dimensions,
                    order,
                    range,
                )?;
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            }],
            reads: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// How many times the tensor table has been read.
    #[must_use]
    pub fn reads(&self) -> usize {
        self.reads.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl WeightArtifactSource for CountingWeightSource {
    fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }

    fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }

    fn artifact_len(&self) -> u64 {
        COUNTING_ARTIFACT_LEN
    }

    fn source_artifacts(&self) -> &[crate::weights::SourceArtifactFact] {
        &self.artifacts
    }

    fn metadata(&self) -> &ArtifactMetadata {
        &self.metadata
    }

    fn tensors(&self) -> &[SourceTensorDescriptor] {
        self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        &self.tensors
    }
}

/// Builds a digest in a named domain, for fixtures that need a hash and not a file.
pub fn fixture_hash(domain: &str, seed: &[u8]) -> ModelRuntimeResult<ContentHash> {
    let schema = SchemaId::new(domain, 1).map_err(ModelRuntimeRefusal::Core)?;
    let mut hasher = Sha256::new();
    hasher.update(schema.canonical_prefix());
    hasher.update(seed);
    let digest: [u8; 32] = hasher.finalize().into();
    Ok(ContentHash::new(schema, digest))
}

fn name(text: &str) -> ModelRuntimeResult<SemanticName> {
    SemanticName::new(text).map_err(|_| ModelRuntimeRefusal::UndeclaredComponent {
        component: String::from("<malformed fixture name>"),
    })
}

fn semantic(namespace: &str, text: &str) -> ModelRuntimeResult<RegisteredSemanticId> {
    Ok(RegisteredSemanticId::new(
        SemanticNamespace::new(namespace).map_err(|_| {
            ModelRuntimeRefusal::UndeclaredComponent {
                component: String::from("<malformed fixture namespace>"),
            }
        })?,
        name(text)?,
        SemanticVersion::new(1),
        fixture_hash("fixture-semantic-schema", text.as_bytes())?,
    ))
}

/// A complete, valid, signed bundle, and the parts every negative variant is built from.
#[derive(Debug)]
pub struct BundleFixture {
    /// The manifest. Public so a test can change one field and rebuild.
    pub manifest: ModelBundleManifest,
    /// The verifier that signs and checks. `tenta-kernels`' keyed digest, not a second one.
    pub verifier: KeyedDigestVerifier,
    /// The signing key.
    pub signer: SignerKeyId,
    /// The root the certificate chains to.
    pub root: SignerKeyId,
    /// The algorithm the signature declares.
    pub algorithm: SignatureAlgorithm,
    /// The policy the loader consumes.
    pub policy: BundleSignaturePolicy,
    /// The roles the schema version admits, plus whatever a test registered.
    pub roles: RoleRegistry,
}

impl BundleFixture {
    /// The valid bundle: a target, one draft-speculation auxiliary, a tokenizer and a processor.
    pub fn valid() -> ModelRuntimeResult<Self> {
        let signer = SignerKeyId::new(name("fixture-signer")?, 1);
        let root = SignerKeyId::new(name("fixture-root")?, 1);
        let algorithm = SignatureAlgorithm::new(name("keyed-digest")?, 1, 256).map_err(|_| {
            ModelRuntimeRefusal::UnknownVariant {
                subject: crate::error::BundleVariantSubject::SignatureAlgorithm,
            }
        })?;
        let verifier = KeyedDigestVerifier;

        let mut admitted = BTreeSet::new();
        admitted.insert(signer.clone());
        let mut roots = BTreeSet::new();
        roots.insert(root.clone());
        let policy = BundleSignaturePolicy::provisioned(
            1,
            admitted,
            roots,
            128,
            SecureTimestamp::from_seconds(1_000),
        )?;

        Ok(Self {
            manifest: Self::manifest()?,
            verifier,
            signer,
            root,
            algorithm,
            policy,
            roles: RoleRegistry::for_schema(BundleSchemaVersion::CURRENT),
        })
    }

    /// The identities the fixture uses, so a test names the same ones.
    pub fn target_id() -> ModelRuntimeResult<ComponentId> {
        Ok(ComponentId::new(name("fixture-target")?, 1))
    }

    pub fn draft_id() -> ModelRuntimeResult<ComponentId> {
        Ok(ComponentId::new(name("fixture-draft")?, 1))
    }

    pub fn tokenizer_id() -> ModelRuntimeResult<ComponentId> {
        Ok(ComponentId::new(name("fixture-tokenizer")?, 1))
    }

    pub fn processor_id() -> ModelRuntimeResult<ComponentId> {
        Ok(ComponentId::new(name("fixture-processor")?, 1))
    }

    /// The target profile every auxiliary in the fixture is fitted to.
    #[must_use]
    pub const fn profile() -> TargetModelProfile {
        TargetModelProfile::new(4_096, 32, 32_000, 8_192, QuantizationType::Q4K)
    }

    /// The position encoding of the fixture's model.
    #[must_use]
    pub fn position_encoding() -> Vec<LayeredPositionEncoding> {
        vec![LayeredPositionEncoding {
            encoding: PositionEncodingSpec::Relative(RelativePositionSpec {
                buckets: 32,
                max_distance: 128,
            }),
            layers: LayerAssignment::AllLayers,
        }]
    }

    /// The state schema of the fixture's model.
    pub fn state_schema() -> ModelRuntimeResult<Vec<StateSchemaRef>> {
        Ok(vec![StateSchemaRef {
            schema: semantic("state", "dense-kv")?,
            version: SemanticVersion::new(1),
        }])
    }

    fn manifest() -> ModelRuntimeResult<ModelBundleManifest> {
        let target = ModelComponentRef::new(
            Self::target_id()?,
            ComponentKind::Target,
            fixture_hash("fixture-artifact", b"target")?,
            1,
            WeightArtifactFormat::Gguf,
        );
        let profile = Self::profile();
        let position_encoding = Self::position_encoding();
        let state_schema = Self::state_schema()?;
        let compatibility_fingerprint = TargetCompatibilityFingerprint::of(
            &target,
            &profile,
            &position_encoding,
            &state_schema,
        )?;

        let draft = ModelComponentRef::new(
            Self::draft_id()?,
            ComponentKind::Auxiliary,
            fixture_hash("fixture-artifact", b"draft")?,
            1,
            WeightArtifactFormat::Gguf,
        );
        let auxiliary = AuxiliaryModelContract::new(
            crate::role::AuxiliaryModelRole::DraftSpeculation,
            draft,
            compatibility_fingerprint,
            ComponentInputAbi::new(4_096, 8_192, QuantizationType::Q4K),
            ComponentOutputAbi::new(ComponentOutputKind::Logits, 32_000, QuantizationType::F32),
            vec![HiddenStateTapContract::new(
                31,
                HiddenStateTapPoint::LayerOutput,
                4_096,
            )],
            AcceptedOutputSemantics::LosslessRejectionSampling,
            vec![QuantizationCompatibilityRule::new(
                QuantizationType::Q4K,
                QuantizationType::Q4K,
            )],
        );

        let tokenizer_component = ModelComponentRef::new(
            Self::tokenizer_id()?,
            ComponentKind::Tokenizer,
            fixture_hash("fixture-artifact", b"tokenizer")?,
            1,
            WeightArtifactFormat::Gguf,
        );
        let tokenizer =
            TokenizerComponentContract::of(tokenizer_component, &Self::tokenizer_contract())?;

        let processor = ProcessorComponentContract::new(
            ModelComponentRef::new(
                Self::processor_id()?,
                ComponentKind::Processor,
                fixture_hash("fixture-artifact", b"processor")?,
                1,
                WeightArtifactFormat::Gguf,
            ),
            semantic("processor", "text-normalizer")?,
            fixture_hash("fixture-processor-config", b"default")?,
        );

        let mut mapping = CanonicalTensorMapping::new();
        mapping.map(
            CanonicalTensorName::new("token_embd.weight")?,
            "token_embd.weight",
        )?;

        let compatibility = BundleCompatibilityContract {
            canonical_tensor_mapping: mapping,
            position_encoding,
            state_schema,
            weight_bindings: vec![WeightArtifactBinding::new(
                Self::target_id()?,
                WeightArtifactFormat::Gguf,
                fixture_hash("fixture-artifact", b"target")?,
                fixture_hash("fixture-canonical-shape", b"target-shapes")?,
                fixture_hash("fixture-physical-encoding", b"target-q4k")?,
            )],
        };

        let provenance = ArtifactProvenance::new(
            ProducerIdentity::new(name("fixture-producer")?, 1),
            PublisherIdentity::new(name("fixture-publisher")?, 1),
            BundlePolicyClass::Production,
            fixture_hash("fixture-source", b"local")?,
            SecureTimestamp::from_seconds(500),
        );

        let component_dag = vec![
            ModelBundleComponentEdge::new(
                Self::target_id()?,
                Self::draft_id()?,
                ComponentRelation::DependsOn,
            ),
            ModelBundleComponentEdge::new(
                Self::target_id()?,
                Self::tokenizer_id()?,
                ComponentRelation::DependsOn,
            ),
            ModelBundleComponentEdge::new(
                Self::target_id()?,
                Self::processor_id()?,
                ComponentRelation::TransformsOutput,
            ),
        ];

        Ok(ModelBundleManifest {
            id: ModelBundleId::new("fixture-bundle").map_err(|_| {
                ModelRuntimeRefusal::UndeclaredComponent {
                    component: String::from("<malformed fixture bundle id>"),
                }
            })?,
            version: ModelBundleVersion::new(1)?,
            schema_version: BundleSchemaVersion::CURRENT,
            target,
            target_profile: profile,
            auxiliaries: vec![auxiliary],
            tokenizer,
            processors: vec![processor],
            sequence_assembly: None,
            output_transforms: ModelOutputTransformPipeline {
                stages: vec![
                    OutputTransformStage {
                        kind: OutputTransformStageKind::LogitScale,
                        transform: semantic("output", "logit-scale")?,
                    },
                    OutputTransformStage {
                        kind: OutputTransformStageKind::Final,
                        transform: semantic("output", "final")?,
                    },
                ],
                ordering_version: Some(OutputTransformOrderingVersion::new(1)),
            },
            compatibility,
            provenance,
            component_dag,
        })
    }

    /// Signs whatever manifest the fixture currently holds.
    pub fn envelope(&self) -> ModelRuntimeResult<SignedModelBundleEnvelope> {
        self.envelope_of(&self.manifest)
    }

    /// Signs a manifest a test built by changing one field.
    pub fn envelope_of(
        &self,
        manifest: &ModelBundleManifest,
    ) -> ModelRuntimeResult<SignedModelBundleEnvelope> {
        let scope = BundleSignatureScope::of(manifest)?;
        let bytes = KeyedDigestVerifier::sign(&self.signer, scope.hash());
        let signature = ArtifactSignature::new(bytes).map_err(|_| {
            ModelRuntimeRefusal::SignatureDoesNotVerify {
                key: self.signer.to_string(),
            }
        })?;
        SignedModelBundleEnvelope::sealed(
            manifest.clone(),
            vec![BundleSignature::new(
                self.signer.clone(),
                self.algorithm.clone(),
                signature,
            )],
            vec![SignerCertificateRef::new(
                self.signer.clone(),
                self.root.clone(),
                self.algorithm.clone(),
                SecureTimestamp::from_seconds(10_000),
            )],
        )
    }

    /// The artifacts a store would resolve for a manifest, reading this fixture's tokenizer.
    pub fn artifacts_for(
        manifest: &ModelBundleManifest,
    ) -> ModelRuntimeResult<ComponentArtifactSet> {
        Self::artifacts_reading(manifest, &Self::tokenizer_contract())
    }

    /// The artifacts a store would resolve when the tokenizer artifact is a different one.
    ///
    /// A bundle version that really does carry a new tokenizer also carries a new tokenizer
    /// *artifact*, and a test that means that says so here. The default above is the world where
    /// the tokenizer on disk did not change — which is what makes a manifest that claims otherwise
    /// a disagreement the loader must refuse.
    pub fn artifacts_reading(
        manifest: &ModelBundleManifest,
        tokenizer_contract: &tenta_tokenizer::TokenizerContract,
    ) -> ModelRuntimeResult<ComponentArtifactSet> {
        fn offer(
            set: &mut ComponentArtifactSet,
            component: &ModelComponentRef,
        ) -> ModelRuntimeResult<()> {
            set.offer(ResolvedComponentArtifact::new(
                component.id().clone(),
                component.artifact_hash().clone(),
                component.artifact_version(),
                component.format().clone(),
            ))
        }
        let mut set = ComponentArtifactSet::new();
        offer(&mut set, &manifest.target)?;
        for auxiliary in &manifest.auxiliaries {
            offer(&mut set, auxiliary.component())?;
        }
        // The tokenizer's artifact carries what a store read out of it, and what it reads does not
        // change because a manifest claims otherwise.
        let tokenizer = manifest.tokenizer.component();
        set.offer(ResolvedComponentArtifact::for_tokenizer(
            tokenizer.id().clone(),
            tokenizer.artifact_hash().clone(),
            tokenizer.artifact_version(),
            tokenizer.format().clone(),
            tokenizer_contract.clone(),
        ))?;
        for processor in &manifest.processors {
            offer(&mut set, processor.component())?;
        }
        Ok(set)
    }

    /// The loader this fixture's policy and roles make.
    #[must_use]
    pub fn loader(&self) -> BundleLoader {
        BundleLoader::with_policy(self.roles.clone(), self.policy.clone())
    }

    /// Activates whatever manifest the fixture holds.
    pub fn activate(&self, mode: ServingMode) -> ModelRuntimeResult<ActivatedBundle> {
        self.activate_manifest(&self.manifest, mode)
    }

    /// Activates a manifest a test built, against this fixture's tokenizer artifact.
    pub fn activate_manifest(
        &self,
        manifest: &ModelBundleManifest,
        mode: ServingMode,
    ) -> ModelRuntimeResult<ActivatedBundle> {
        self.activate_manifest_reading(manifest, mode, &Self::tokenizer_contract())
    }

    /// Activates a manifest against a tokenizer artifact a test names.
    pub fn activate_manifest_reading(
        &self,
        manifest: &ModelBundleManifest,
        mode: ServingMode,
        tokenizer_contract: &tenta_tokenizer::TokenizerContract,
    ) -> ModelRuntimeResult<ActivatedBundle> {
        let envelope = self.envelope_of(manifest)?;
        let artifacts = Self::artifacts_reading(manifest, tokenizer_contract)?;
        self.loader()
            .activate(&envelope, &artifacts, &self.verifier, mode)
    }

    /// The tokenizer contract the fixture's manifest was built from, for the loader's field
    /// comparison.
    pub fn tokenizer_normalization() -> ModelRuntimeResult<TokenizerNormalization> {
        TokenizerNormalization::declared("llama", "default")
    }

    /// What the fixture's tokenizer artifact says about itself.
    ///
    /// This stands for the tokenizer crate's reading of a file. It is written once and used twice:
    /// [`BundleFixture::manifest`] builds the *signed claim* from it, and
    /// [`BundleFixture::artifacts_for`] hands it back as what the *store read*. A negative fixture
    /// that changes the manifest's tokenizer therefore disagrees with the artifact, which is the
    /// disagreement the loader has to refuse — and a fixture that reflected the change on both
    /// sides could never express one.
    #[must_use]
    pub fn tokenizer_contract() -> tenta_tokenizer::TokenizerContract {
        tenta_tokenizer::TokenizerContract {
            kind: TokenizerKind::SentencePiece,
            source_model_sha256: [3_u8; 32],
            model: String::from("llama"),
            pre_tokenizer: String::from("default"),
            vocabulary_size: 32_000,
            score_count: Some(32_000),
            token_type_count: 32_000,
            merge_count: None,
            special_tokens: SpecialTokenIds {
                bos: Some(1),
                eos: 2,
                unknown: Some(0),
                padding: None,
            },
            add_bos: true,
            add_eos: false,
            chat_template: "{{bos_token}}".to_owned(),
            chat_template_sha256: [7_u8; 32],
            chat_format: String::new(),
        }
    }
}
