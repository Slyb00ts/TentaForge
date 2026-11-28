// =============================================================================
// File: tests.rs
// Description: The refusals chapter 19 names, each exercised with the thing it defends against.
// Example: cargo test -p tenta-model-runtime
// =============================================================================

use crate::activation::ModelRegistry;
use crate::auxiliary::{
    AcceptedOutputSemantics, AuxiliaryModelContract, ComponentInputAbi, ComponentOutputAbi,
    ComponentOutputKind, HiddenStateTapContract, HiddenStateTapPoint,
    QuantizationCompatibilityRule, TargetCompatibilityFingerprint, TargetModelProfile,
};
use crate::canonical::{Canonical, CanonicalBody, CanonicalWrite, canonical_hash};
use crate::compatibility::WeightArtifactBinding;
use crate::component::{
    ComponentArtifactSet, ComponentId, ComponentKind, ComponentRelation, ModelBundleComponentEdge,
    ModelComponentRef, ResolvedComponentArtifact,
};
use crate::components_meta::{BundlePolicyClass, ServingMode};
use crate::converter::{
    IsolatedConverter, PickleScanner, PickleValue, default_conversion_allowlist,
};
use crate::error::{ComponentCheck, ModelRuntimeRefusal, PickleDefect, SignaturePolicyDefect};
use crate::fixture::{BundleFixture, CountingWeightSource, fixture_hash};
use crate::loader::BundleLoader;
use crate::manifest::{ModelBundleManifest, ModelBundleVersion};
use crate::residency::{
    ColdStartPhase, ColdStartTimer, ModelEvictionPolicy, ResidencyLedger, ResidentModelKey,
};
use crate::role::{AuxiliaryModelRole, AuxiliaryRoleId, RoleCardinality, RoleRegistry, RoleRule};
use crate::weights::{
    ArtifactStage, CanonicalNameScheme, CanonicalTensorMapping, CanonicalTensorName,
    MetadataScalar, ModelGraphBuilder, SourceEncoding, SourceTensorDescriptor,
    TensorDimensionOrder, WeightArtifactFormat, WeightArtifactSource,
};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;
use tenta_core_types::{AddressedBody, ContentHash, DeviceId, SchemaId, TenantId};
use tenta_ir::{
    LayerAssignment, LayeredPositionEncoding, ModalityInputContract,
    MultimodalSequenceAssemblySpec, OutputTransformStage, PatchLayoutSpec, PlaceholderContract,
    PositionAxisMapping, PositionEncodingSpec, RelativePositionSpec, StateSchemaRef,
};
use tenta_model_formats::QuantizationType;
use tenta_plan::ModelBundleId;
use tenta_quant::{SemanticName, SemanticVersion};
use tenta_security::CanonicalWriter;

fn component(text: &str) -> ComponentId {
    ComponentId::new(SemanticName::new(text).expect("canonical fixture name"), 1)
}

// ---- the canonical body rule -----------------------------------------------------------------

/// Two bodies whose encodings are byte-identical, in two domains.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LeftBody {
    value: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RightBody {
    value: u64,
}

impl AddressedBody for LeftBody {
    const DOMAIN: &'static str = "cross-type-left";
    const DOMAIN_VERSION: u32 = 1;
}

impl AddressedBody for RightBody {
    const DOMAIN: &'static str = "cross-type-right";
    const DOMAIN_VERSION: u32 = 1;
}

impl Canonical for LeftBody {
    fn encode(&self, writer: &mut CanonicalWriter) -> crate::error::ModelRuntimeResult<()> {
        writer.u64(self.value);
        Ok(())
    }
}

impl Canonical for RightBody {
    fn encode(&self, writer: &mut CanonicalWriter) -> crate::error::ModelRuntimeResult<()> {
        writer.u64(self.value);
        Ok(())
    }
}

/// A third body whose *bytes* are the same and whose domain version differs, so a schema bump is
/// tested as well as a type change.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LeftBodyBumped {
    value: u64,
}

impl AddressedBody for LeftBodyBumped {
    const DOMAIN: &'static str = "cross-type-left";
    const DOMAIN_VERSION: u32 = 2;
}

impl Canonical for LeftBodyBumped {
    fn encode(&self, writer: &mut CanonicalWriter) -> crate::error::ModelRuntimeResult<()> {
        writer.u64(self.value);
        Ok(())
    }
}

#[test]
fn canonical_body_rejects_cross_type_substitution() {
    let left = CanonicalBody::of(LeftBody { value: 0x0102_0304 });
    let right = CanonicalBody::of(RightBody { value: 0x0102_0304 });
    let bumped = CanonicalBody::of(LeftBodyBumped { value: 0x0102_0304 });

    let left_hash = left.hash().expect("the left body hashes");
    let right_hash = right.hash().expect("the right body hashes");
    let bumped_hash = bumped.hash().expect("the bumped body hashes");

    // Identical bytes fed to the encoder, three different digests: the domain separator is inside
    // the digest and not merely beside it.
    assert_ne!(left_hash.digest(), right_hash.digest());
    assert_ne!(left_hash.digest(), bumped_hash.digest());

    // And a caller who tries to check one body against the other's hash is refused rather than
    // told "not equal", because inequality across domains is not evidence about the content.
    assert!(matches!(
        left.is_addressed_by(&right_hash),
        Err(ModelRuntimeRefusal::Core(
            tenta_core_types::CoreError::HashDomainMismatch { .. }
        ))
    ));
    assert!(matches!(
        left.is_addressed_by(&bumped_hash),
        Err(ModelRuntimeRefusal::Core(
            tenta_core_types::CoreError::HashDomainMismatch { .. }
        ))
    ));
    assert_eq!(left.is_addressed_by(&left_hash), Ok(true));
}

/// Reads the field names out of `ModelBundleManifest`'s declaration.
fn declared_manifest_fields() -> Vec<String> {
    let source = include_str!("manifest.rs");
    let start = source
        .find("pub struct ModelBundleManifest {")
        .expect("the manifest declares itself in this file");
    let body = source
        .get(start..)
        .expect("the declaration starts inside the file");
    let end = body.find("\n}").expect("the declaration is closed");
    let mut fields = Vec::new();
    for line in body
        .get(..end)
        .expect("the declaration body is inside the file")
        .lines()
        .skip(1)
    {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("pub ") else {
            continue;
        };
        let Some((name, _)) = rest.split_once(':') else {
            continue;
        };
        fields.push(name.trim().to_owned());
    }
    fields
}

/// Reads the body of `ModelBundleManifest::fingerprint`.
fn manifest_fingerprint_body() -> String {
    let source = include_str!("manifest.rs");
    let start = source
        .find("pub fn fingerprint(&self) -> ModelRuntimeResult<BundleFingerprint> {")
        .expect("the manifest computes its fingerprint in this file");
    let body = source
        .get(start..)
        .expect("the function starts inside the file");
    let end = body.find("\n    }").expect("the function is closed");
    body.get(..end)
        .expect("the function body is inside the file")
        .to_owned()
}

/// Reads the body of `Canonical::encode` for the manifest.
fn manifest_encode_body() -> String {
    let source = include_str!("manifest.rs");
    let start = source
        .find("impl Canonical for ModelBundleManifest {")
        .expect("the manifest implements the rule in this file");
    let body = source
        .get(start..)
        .expect("the implementation starts inside the file");
    // The first closing brace in column zero: the `impl` block's own, since everything inside it
    // is indented. Anchoring on what follows the block would break every time something is written
    // between the two impls.
    let end = body.find("\n}\n").expect("the implementation is closed");
    body.get(..end)
        .expect("the implementation body is inside the file")
        .to_owned()
}

#[test]
fn canonical_body_hashes_all_semantic_fields() {
    // Half one: no field escapes the encoding by being forgotten. This is the structural check the
    // card asks for — "adding a field to the body changes the hash without having to remember to update
    // a second list". There is no second list; there is one `encode`, and a field added to the
    // struct and not named in it fails here.
    let fields = declared_manifest_fields();
    assert_eq!(
        fields.len(),
        13,
        "the manifest is expected to declare thirteen fields; it declares {fields:?}"
    );
    let encode = manifest_encode_body();
    for field in &fields {
        assert!(
            encode.contains(&format!("self.{field}")),
            "`{field}` is declared on ModelBundleManifest and is not named in its canonical \
             encoding, so two manifests differing only in it would share a digest"
        );
    }

    // Half two: every field actually moves the digest. Each variant below differs from the base in
    // exactly one field.
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let base = fixture.manifest.clone();
    let base_hash = base.canonical_hash().expect("the base manifest hashes");

    let mut variants: Vec<(&str, ModelBundleManifest)> = Vec::new();

    let mut changed = base.clone();
    changed.id = ModelBundleId::new("fixture-other").expect("canonical");
    variants.push(("id", changed));

    let mut changed = base.clone();
    changed.version = ModelBundleVersion::new(2).expect("two is not zero");
    variants.push(("version", changed));

    // `target.artifact_hash` — a field whose name ends in `hash`, and which is hashed like every
    // other field. Chapter 19: "A generic field name ending in `hash` is not grounds for
    // exclusion."
    let mut changed = base.clone();
    changed.target = changed.target.re_carried(
        fixture_hash("fixture-artifact", b"target-reexport").expect("hashes"),
        2,
        WeightArtifactFormat::Safetensors,
    );
    variants.push(("target", changed));

    let mut changed = base.clone();
    changed.target_profile =
        TargetModelProfile::new(2_048, 32, 32_000, 8_192, QuantizationType::Q4K);
    variants.push(("target_profile", changed));

    let mut changed = base.clone();
    changed.auxiliaries.clear();
    variants.push(("auxiliaries", changed));

    let mut changed = base.clone();
    changed.tokenizer = changed.tokenizer.with_vocabulary_size(48_000);
    variants.push(("tokenizer", changed));

    let mut changed = base.clone();
    changed.processors.clear();
    variants.push(("processors", changed));

    let mut changed = base.clone();
    changed.sequence_assembly = Some(sequence_assembly("vision"));
    variants.push(("sequence_assembly", changed));

    let mut changed = base.clone();
    changed.output_transforms.stages.reverse();
    variants.push(("output_transforms", changed));

    let mut changed = base.clone();
    changed.compatibility.state_schema = vec![StateSchemaRef {
        schema: changed
            .compatibility
            .state_schema
            .first()
            .expect("the fixture declares one schema")
            .schema
            .clone(),
        version: SemanticVersion::new(9),
    }];
    variants.push(("compatibility", changed));

    // `provenance.source_hash` is the second `*_hash` field, reached through `provenance`.
    let mut changed = base.clone();
    changed.provenance = changed
        .provenance
        .under_policy(BundlePolicyClass::Development);
    variants.push(("provenance", changed));

    let mut changed = base.clone();
    changed.component_dag.pop();
    variants.push(("component_dag", changed));

    let mut digests: BTreeMap<Vec<u8>, String> = BTreeMap::new();
    digests.insert(base_hash.digest().to_vec(), String::from("base"));
    for (field, variant) in &variants {
        let hash = variant.canonical_hash().expect("every variant hashes");
        let previous = digests.insert(hash.digest().to_vec(), (*field).to_owned());
        assert!(
            previous.is_none(),
            "changing `{field}` did not change the body hash; it collided with `{}`",
            previous.unwrap_or_default()
        );
    }

    // `schema_version` is the thirteenth field and has one variant in this build, so a mutation of
    // it is not expressible. What can be proved is that it is inside the digest at all: the domain
    // it is hashed under carries the same number, and `canonical_body_rejects_cross_type_substitution`
    // shows a domain-version bump changing the digest for identical bytes.
    assert!(
        encode.contains("self.schema_version"),
        "the schema version must be inside the signed body, not beside it"
    );
    assert_eq!(variants.len(), fields.len() - 1);
}

fn sequence_assembly(modality: &str) -> MultimodalSequenceAssemblySpec {
    let name = SemanticName::new(modality).expect("canonical modality name");
    let encoder = tenta_quant::RegisteredSemanticId::new(
        tenta_quant::SemanticNamespace::new("modality").expect("canonical"),
        name.clone(),
        SemanticVersion::new(1),
        fixture_hash("fixture-semantic-schema", modality.as_bytes()).expect("hashes"),
    );
    let mut axes = BTreeMap::new();
    axes.insert(
        tenta_tensor::AxisName::new("sequence").expect("canonical axis name"),
        SemanticName::new("time").expect("canonical"),
    );
    MultimodalSequenceAssemblySpec {
        modalities: vec![ModalityInputContract {
            modality: name.clone(),
            encoder,
        }],
        placeholders: vec![PlaceholderContract {
            modality: name,
            token: 32_001,
        }],
        patch_layout: PatchLayoutSpec::new(vec![14, 14]).expect("a non-empty patch layout"),
        spatial_merge: None,
        temporal_mapping: None,
        position_mapping: PositionAxisMapping::new(axes).expect("a non-empty axis mapping"),
    }
}

// ---- the envelope ----------------------------------------------------------------------------

#[test]
fn envelope_verification_does_not_trust_digest() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let genuine = fixture.envelope().expect("the fixture signs");
    assert!(
        genuine.verify(&fixture.policy, &fixture.verifier).is_ok(),
        "the fixture's own envelope must verify, or the negatives below prove nothing"
    );

    // Half one: a body swapped under a digest that belongs to another body. The stored `body_hash`
    // is the genuine one; the body is not.
    let mut substituted = fixture.manifest.clone();
    substituted.tokenizer = substituted.tokenizer.with_vocabulary_size(64_000);
    let forged = fixture
        .envelope_of(&substituted)
        .expect("a signed envelope for the other body")
        .with_body_hash(genuine.body_hash().clone());
    assert_eq!(
        forged.verify(&fixture.policy, &fixture.verifier),
        Err(ModelRuntimeRefusal::BodyHashMismatch),
        "an envelope quoting somebody else's digest must be refused on the rehash"
    );

    // Half two: the substitution a rehash cannot see. This envelope is entirely self-consistent —
    // its body hashes to its own `body_hash` and its signature is over its own scope — and it is
    // the wrong bundle for the identity that was asked for.
    let mut other_bundle = fixture.manifest.clone();
    other_bundle.id = ModelBundleId::new("fixture-other").expect("canonical");
    let self_consistent = fixture
        .envelope_of(&other_bundle)
        .expect("a signed envelope for the other bundle");
    assert!(
        self_consistent
            .verify(&fixture.policy, &fixture.verifier)
            .is_ok(),
        "the substituted envelope is self-consistent, which is exactly why the digest is not enough"
    );
    assert_eq!(
        self_consistent.verify_as(
            &fixture.manifest.id,
            fixture.manifest.version,
            &fixture.policy,
            &fixture.verifier,
        ),
        Err(ModelRuntimeRefusal::SubstitutedBody { field: "id" }),
        "the fields the caller asked for must be compared after the lookup"
    );

    // And the version half of the same comparison.
    let mut other_version = fixture.manifest.clone();
    other_version.version = ModelBundleVersion::new(7).expect("seven is not zero");
    let versioned = fixture
        .envelope_of(&other_version)
        .expect("a signed envelope for the other version");
    assert_eq!(
        versioned.verify_as(
            &fixture.manifest.id,
            fixture.manifest.version,
            &fixture.policy,
            &fixture.verifier,
        ),
        Err(ModelRuntimeRefusal::SubstitutedBody { field: "version" })
    );
}

#[test]
fn envelope_refuses_an_unsigned_body_and_an_unadmitted_key() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let unsigned = crate::envelope::SignedModelBundleEnvelope::sealed(
        fixture.manifest.clone(),
        Vec::new(),
        Vec::new(),
    )
    .expect("an envelope with no signature is constructible and must not verify");
    assert_eq!(
        unsigned.verify(&fixture.policy, &fixture.verifier),
        Err(ModelRuntimeRefusal::UnsignedEnvelope)
    );

    // A key the policy does not admit: the same signature, checked under a policy that names a
    // different key.
    let stranger = crate::SignerKeyId::new(SemanticName::new("stranger").expect("canonical"), 1);
    let mut admitted = BTreeSet::new();
    admitted.insert(stranger.clone());
    let mut roots = BTreeSet::new();
    roots.insert(fixture.root.clone());
    let narrow = crate::envelope::BundleSignaturePolicy::provisioned(
        1,
        admitted,
        roots,
        128,
        tenta_core_types::SecureTimestamp::from_seconds(1_000),
    )
    .expect("a policy naming one key");
    assert!(matches!(
        fixture
            .envelope()
            .expect("signs")
            .verify(&narrow, &fixture.verifier),
        Err(ModelRuntimeRefusal::SignaturePolicyUnsatisfied {
            reason: SignaturePolicyDefect::KeyNotAdmitted { .. }
        })
    ));

    // A strength floor above what the signature declares.
    let mut admitted = BTreeSet::new();
    admitted.insert(fixture.signer.clone());
    let mut roots = BTreeSet::new();
    roots.insert(fixture.root.clone());
    let strict = crate::envelope::BundleSignaturePolicy::provisioned(
        1,
        admitted,
        roots,
        512,
        tenta_core_types::SecureTimestamp::from_seconds(1_000),
    )
    .expect("a policy with a high floor");
    assert!(matches!(
        fixture
            .envelope()
            .expect("signs")
            .verify(&strict, &fixture.verifier),
        Err(ModelRuntimeRefusal::SignaturePolicyUnsatisfied {
            reason: SignaturePolicyDefect::AlgorithmTooWeak { .. }
        })
    ));
}

// ---- the component DAG -------------------------------------------------------------------------

#[test]
fn bundle_rejects_cycle_in_component_dag() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let mut cyclic = fixture.manifest.clone();
    // target -> draft is already there; adding draft -> target closes the loop, and the loop is
    // reachable from the target, so this is a cycle refusal and not a reachability one.
    cyclic.component_dag.push(ModelBundleComponentEdge::new(
        BundleFixture::draft_id().expect("fixture identity"),
        BundleFixture::target_id().expect("fixture identity"),
        ComponentRelation::DependsOn,
    ));
    assert!(matches!(
        fixture.activate_manifest(&cyclic, ServingMode::MultiTenant),
        Err(ModelRuntimeRefusal::ComponentCycle { .. })
    ));
}

#[test]
fn bundle_rejects_unreachable_component() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let mut orphaned = fixture.manifest.clone();
    // Drop the edge that reaches the processor. It is still declared, still signed, and now nothing
    // in the model uses it — which is a component nobody can account for.
    orphaned
        .component_dag
        .retain(|edge| edge.to() != &BundleFixture::processor_id().expect("fixture identity"));
    assert!(matches!(
        fixture.activate_manifest(&orphaned, ServingMode::MultiTenant),
        Err(ModelRuntimeRefusal::UnreachableComponent { .. })
    ));
}

#[test]
fn bundle_rejects_undeclared_component() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let mut dangling = fixture.manifest.clone();
    dangling.component_dag.push(ModelBundleComponentEdge::new(
        BundleFixture::target_id().expect("fixture identity"),
        component("never-declared"),
        ComponentRelation::DependsOn,
    ));
    assert_eq!(
        fixture.activate_manifest(&dangling, ServingMode::MultiTenant),
        Err(ModelRuntimeRefusal::UndeclaredComponent {
            component: component("never-declared").to_string()
        })
    );
}

#[test]
fn bundle_rejects_component_outside_signature() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let envelope = fixture.envelope().expect("the fixture signs");
    let mut artifacts =
        BundleFixture::artifacts_for(&fixture.manifest).expect("the fixture resolves");
    // An extra file on disk, resolved beside the bundle. It is not in the signed body, so it is
    // refused rather than ignored.
    artifacts
        .offer(ResolvedComponentArtifact::new(
            component("dropped-in-adapter"),
            fixture_hash("fixture-artifact", b"dropped-in").expect("hashes"),
            1,
            WeightArtifactFormat::Gguf,
        ))
        .expect("the set accepts a distinct identity");
    assert_eq!(
        fixture.loader().activate(
            &envelope,
            &artifacts,
            &fixture.verifier,
            ServingMode::MultiTenant,
        ),
        Err(ModelRuntimeRefusal::ComponentOutsideSignature {
            component: component("dropped-in-adapter").to_string()
        })
    );
}

#[test]
fn bundle_rejects_bad_role_cardinality() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let mut doubled = fixture.manifest.clone();
    let first = doubled
        .auxiliaries
        .first()
        .expect("the fixture declares one auxiliary")
        .clone();
    // `VerificationAssistant` is `ZeroOrOne` in schema v1. Two of them is the refusal.
    let second_component = ModelComponentRef::new(
        component("second-verifier"),
        ComponentKind::Auxiliary,
        fixture_hash("fixture-artifact", b"verifier-two").expect("hashes"),
        1,
        WeightArtifactFormat::Gguf,
    );
    let third_component = ModelComponentRef::new(
        component("third-verifier"),
        ComponentKind::Auxiliary,
        fixture_hash("fixture-artifact", b"verifier-three").expect("hashes"),
        1,
        WeightArtifactFormat::Gguf,
    );
    let make = |reference: ModelComponentRef| {
        AuxiliaryModelContract::new(
            AuxiliaryModelRole::VerificationAssistant,
            reference,
            first.target_compatibility().clone(),
            first.input_abi(),
            first.output_abi(),
            first.hidden_state_taps().to_vec(),
            first.accepted_output_semantics(),
            first.quantization_compatibility().to_vec(),
        )
    };
    doubled.auxiliaries.push(make(second_component));
    doubled.auxiliaries.push(make(third_component));
    for id in ["second-verifier", "third-verifier"] {
        doubled.component_dag.push(ModelBundleComponentEdge::new(
            BundleFixture::target_id().expect("fixture identity"),
            component(id),
            ComponentRelation::DependsOn,
        ));
    }
    assert_eq!(
        fixture.activate_manifest(&doubled, ServingMode::MultiTenant),
        Err(ModelRuntimeRefusal::RoleCardinalityViolated {
            role: AuxiliaryModelRole::VerificationAssistant,
            allowed: RoleCardinality::ZeroOrOne,
            found: 2,
        })
    );

    // And the plural role is genuinely plural, so the refusal is about the cardinality table and
    // not about "more than one auxiliary".
    let mut plural = fixture.manifest.clone();
    let extra = AuxiliaryModelContract::new(
        AuxiliaryModelRole::DraftSpeculation,
        ModelComponentRef::new(
            component("second-draft"),
            ComponentKind::Auxiliary,
            fixture_hash("fixture-artifact", b"draft-two").expect("hashes"),
            1,
            WeightArtifactFormat::Gguf,
        ),
        first.target_compatibility().clone(),
        first.input_abi(),
        first.output_abi(),
        first.hidden_state_taps().to_vec(),
        first.accepted_output_semantics(),
        first.quantization_compatibility().to_vec(),
    );
    plural.auxiliaries.push(extra);
    plural.component_dag.push(ModelBundleComponentEdge::new(
        BundleFixture::target_id().expect("fixture identity"),
        component("second-draft"),
        ComponentRelation::DependsOn,
    ));
    assert!(
        fixture
            .activate_manifest(&plural, ServingMode::MultiTenant)
            .is_ok(),
        "two draft-speculation auxiliaries are allowed, because schema v1 says that role is plural"
    );
}

#[test]
fn bundle_rejects_missing_required_role() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let mut multimodal = fixture.manifest.clone();
    // A vision input with nothing that turns it into embeddings.
    multimodal.sequence_assembly = Some(sequence_assembly("vision"));
    assert_eq!(
        fixture.activate_manifest(&multimodal, ServingMode::MultiTenant),
        Err(ModelRuntimeRefusal::MissingRequiredRole {
            role: AuxiliaryModelRole::VisionProjector
        })
    );

    // With the projector present, the same manifest activates — so the refusal is about the missing
    // role and not about declaring a sequence assembly at all.
    let first = multimodal
        .auxiliaries
        .first()
        .expect("the fixture declares one auxiliary")
        .clone();
    multimodal.auxiliaries.push(AuxiliaryModelContract::new(
        AuxiliaryModelRole::VisionProjector,
        ModelComponentRef::new(
            component("vision-projector"),
            ComponentKind::Auxiliary,
            fixture_hash("fixture-artifact", b"vision").expect("hashes"),
            1,
            WeightArtifactFormat::Gguf,
        ),
        first.target_compatibility().clone(),
        first.input_abi(),
        ComponentOutputAbi::new(
            ComponentOutputKind::Embeddings,
            4_096,
            QuantizationType::F32,
        ),
        Vec::new(),
        AcceptedOutputSemantics::NotAProposer,
        first.quantization_compatibility().to_vec(),
    ));
    multimodal.component_dag.push(ModelBundleComponentEdge::new(
        BundleFixture::target_id().expect("fixture identity"),
        component("vision-projector"),
        ComponentRelation::FeedsSequenceAssembly,
    ));
    assert!(
        fixture
            .activate_manifest(&multimodal, ServingMode::MultiTenant)
            .is_ok()
    );
}

#[test]
fn unregistered_custom_role_is_refused_rather_than_defaulted() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let id = AuxiliaryRoleId::new(SemanticName::new("mystery").expect("canonical"), 1);
    let role = AuxiliaryModelRole::Custom(id.clone());
    let mut manifest = fixture.manifest.clone();
    let first = manifest
        .auxiliaries
        .first()
        .expect("the fixture declares one auxiliary")
        .clone();
    manifest.auxiliaries.push(AuxiliaryModelContract::new(
        role.clone(),
        ModelComponentRef::new(
            component("mystery-component"),
            ComponentKind::Auxiliary,
            fixture_hash("fixture-artifact", b"mystery").expect("hashes"),
            1,
            WeightArtifactFormat::Gguf,
        ),
        first.target_compatibility().clone(),
        first.input_abi(),
        first.output_abi(),
        first.hidden_state_taps().to_vec(),
        first.accepted_output_semantics(),
        first.quantization_compatibility().to_vec(),
    ));
    manifest.component_dag.push(ModelBundleComponentEdge::new(
        BundleFixture::target_id().expect("fixture identity"),
        component("mystery-component"),
        ComponentRelation::DependsOn,
    ));
    assert_eq!(
        fixture.activate_manifest(&manifest, ServingMode::MultiTenant),
        Err(ModelRuntimeRefusal::UnknownVariant {
            subject: crate::error::BundleVariantSubject::AuxiliaryRole
        })
    );

    // Registered, it loads — so the refusal is about the registration and not about `Custom`.
    let mut roles = RoleRegistry::for_schema(crate::role::BundleSchemaVersion::CURRENT);
    roles.register(id, RoleRule::new(RoleCardinality::ZeroOrOne, true));
    let loader = BundleLoader::with_policy(roles, fixture.policy.clone());
    let envelope = fixture.envelope_of(&manifest).expect("signs");
    let artifacts = BundleFixture::artifacts_for(&manifest).expect("resolves");
    assert!(
        loader
            .activate(
                &envelope,
                &artifacts,
                &fixture.verifier,
                ServingMode::MultiTenant
            )
            .is_ok()
    );
}

#[test]
fn component_contracts_are_compared_field_by_field() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let base = fixture.manifest.clone();
    let first = base
        .auxiliaries
        .first()
        .expect("the fixture declares one auxiliary")
        .clone();

    let rebuild = |auxiliary: AuxiliaryModelContract| {
        let mut manifest = base.clone();
        manifest.auxiliaries = vec![auxiliary];
        manifest
    };
    let with = |input: ComponentInputAbi,
                output: ComponentOutputAbi,
                taps: Vec<HiddenStateTapContract>,
                semantics: AcceptedOutputSemantics,
                rules: Vec<QuantizationCompatibilityRule>| {
        AuxiliaryModelContract::new(
            first.role().clone(),
            first.component().clone(),
            first.target_compatibility().clone(),
            input,
            output,
            taps,
            semantics,
            rules,
        )
    };

    let cases: [(ComponentCheck, ModelBundleManifest); 6] = [
        (
            ComponentCheck::InputDimensions,
            rebuild(with(
                ComponentInputAbi::new(2_048, 8_192, QuantizationType::Q4K),
                first.output_abi(),
                first.hidden_state_taps().to_vec(),
                first.accepted_output_semantics(),
                first.quantization_compatibility().to_vec(),
            )),
        ),
        (
            ComponentCheck::OutputDimensions,
            rebuild(with(
                first.input_abi(),
                ComponentOutputAbi::new(ComponentOutputKind::Logits, 64_000, QuantizationType::F32),
                first.hidden_state_taps().to_vec(),
                first.accepted_output_semantics(),
                first.quantization_compatibility().to_vec(),
            )),
        ),
        (
            ComponentCheck::HiddenStateTapLayer,
            rebuild(with(
                first.input_abi(),
                first.output_abi(),
                vec![HiddenStateTapContract::new(
                    99,
                    HiddenStateTapPoint::LayerOutput,
                    4_096,
                )],
                first.accepted_output_semantics(),
                first.quantization_compatibility().to_vec(),
            )),
        ),
        (
            ComponentCheck::ProjectionShape,
            rebuild(with(
                first.input_abi(),
                first.output_abi(),
                vec![HiddenStateTapContract::new(
                    3,
                    HiddenStateTapPoint::AfterMlp,
                    777,
                )],
                first.accepted_output_semantics(),
                first.quantization_compatibility().to_vec(),
            )),
        ),
        (
            ComponentCheck::AcceptedOutputSemantics,
            rebuild(with(
                first.input_abi(),
                first.output_abi(),
                first.hidden_state_taps().to_vec(),
                AcceptedOutputSemantics::NotAProposer,
                first.quantization_compatibility().to_vec(),
            )),
        ),
        (
            ComponentCheck::QuantizationCombination,
            rebuild(with(
                first.input_abi(),
                first.output_abi(),
                first.hidden_state_taps().to_vec(),
                first.accepted_output_semantics(),
                vec![QuantizationCompatibilityRule::new(
                    QuantizationType::F32,
                    QuantizationType::F32,
                )],
            )),
        ),
    ];

    for (check, manifest) in cases {
        assert_eq!(
            fixture.activate_manifest(&manifest, ServingMode::MultiTenant),
            Err(ModelRuntimeRefusal::ComponentContractViolated {
                component: first.component().id().to_string(),
                check,
            }),
            "the loader must notice a component whose {check} does not match the target"
        );
    }

    // A target fingerprint the auxiliary declared for another target.
    let other_target = ModelComponentRef::new(
        component("some-other-target"),
        ComponentKind::Target,
        fixture_hash("fixture-artifact", b"other-target").expect("hashes"),
        1,
        WeightArtifactFormat::Gguf,
    );
    let wrong = TargetCompatibilityFingerprint::of(
        &other_target,
        &BundleFixture::profile(),
        &BundleFixture::position_encoding(),
        &BundleFixture::state_schema().expect("the fixture declares a schema"),
    )
    .expect("the fingerprint derives");
    let mut manifest = base.clone();
    manifest.auxiliaries = vec![AuxiliaryModelContract::new(
        first.role().clone(),
        first.component().clone(),
        wrong,
        first.input_abi(),
        first.output_abi(),
        first.hidden_state_taps().to_vec(),
        first.accepted_output_semantics(),
        first.quantization_compatibility().to_vec(),
    )];
    assert_eq!(
        fixture.activate_manifest(&manifest, ServingMode::MultiTenant),
        Err(ModelRuntimeRefusal::ComponentContractViolated {
            component: first.component().id().to_string(),
            check: ComponentCheck::TargetFingerprint,
        })
    );
}

#[test]
fn a_role_that_requires_a_target_cannot_run_standalone() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let bundle = fixture
        .activate(ServingMode::MultiTenant)
        .expect("the fixture activates");
    assert_eq!(
        bundle.admit_standalone(&BundleFixture::draft_id().expect("fixture identity")),
        Err(ModelRuntimeRefusal::RoleRequiresTarget {
            role: AuxiliaryModelRole::DraftSpeculation
        })
    );
    // The target itself, and a component with no role, may.
    assert_eq!(
        bundle.admit_standalone(&BundleFixture::target_id().expect("fixture identity")),
        Ok(())
    );
    assert_eq!(
        bundle.admit_standalone(&BundleFixture::processor_id().expect("fixture identity")),
        Ok(())
    );
    assert!(matches!(
        bundle.admit_standalone(&component("never-declared")),
        Err(ModelRuntimeRefusal::UndeclaredComponent { .. })
    ));
}

#[test]
fn development_bundle_refused_for_multi_tenant() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let mut development = fixture.manifest.clone();
    development.provenance = development
        .provenance
        .under_policy(BundlePolicyClass::Development);

    assert_eq!(
        fixture.activate_manifest(&development, ServingMode::MultiTenant),
        Err(ModelRuntimeRefusal::DevelopmentBundleInMultiTenantServing {
            bundle: development.id.as_str().to_owned()
        })
    );
    // The same bundle, signed the same way, is admitted for a single tenant — so the refusal is
    // about the serving mode and not about the bundle being unusable.
    assert!(
        fixture
            .activate_manifest(&development, ServingMode::SingleTenant)
            .is_ok()
    );
    // And a production bundle is admitted for both.
    assert!(
        fixture
            .activate_manifest(&fixture.manifest, ServingMode::MultiTenant)
            .is_ok()
    );
}

// ---- compatibility -----------------------------------------------------------------------------

#[test]
fn weight_format_swap_preserves_bundle() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let base = fixture.manifest.clone();
    let base_fingerprint = base.fingerprint().expect("the base fingerprints");
    let base_body = base.canonical_hash().expect("the base hashes");

    // The same model, re-exported: new container, new bytes, same canonical weights.
    let mut swapped = base.clone();
    let reexported = fixture_hash("fixture-artifact", b"target-safetensors").expect("hashes");
    swapped.target =
        swapped
            .target
            .re_carried(reexported.clone(), 2, WeightArtifactFormat::Safetensors);
    swapped.compatibility.weight_bindings = vec![WeightArtifactBinding::new(
        BundleFixture::target_id().expect("fixture identity"),
        WeightArtifactFormat::Safetensors,
        reexported,
        // The same canonical shape digest: this is what "the canonical tensor mapping remains
        // compatible" is, checked rather than asserted.
        fixture_hash("fixture-canonical-shape", b"target-shapes").expect("hashes"),
        // A re-export at the same element type, so the physical digest holds too. The two are
        // separate on purpose; `a_requantized_export_keeps_the_bundle_and_moves_the_encoding`
        // covers the case where only this one moves.
        fixture_hash("fixture-physical-encoding", b"target-q4k").expect("hashes"),
    )];

    assert_eq!(
        swapped.fingerprint().expect("the swap fingerprints"),
        base_fingerprint,
        "swapping the weight artifact must not change the bundle's identity"
    );
    assert_ne!(
        swapped.canonical_hash().expect("the swap hashes"),
        base_body,
        "the body must change, because the new bytes have to be signed by somebody"
    );
    // And it still activates: the swap produces a real bundle, not only an equal fingerprint.
    assert!(
        fixture
            .activate_manifest(&swapped, ServingMode::MultiTenant)
            .is_ok()
    );

    // The five changes chapter 19 says *do* invalidate the fingerprint.
    let mut tokenizer_changed = base.clone();
    tokenizer_changed.tokenizer = tokenizer_changed.tokenizer.with_vocabulary_size(48_000);

    let mut position_changed = base.clone();
    position_changed.compatibility.position_encoding = vec![LayeredPositionEncoding {
        encoding: PositionEncodingSpec::Relative(RelativePositionSpec {
            buckets: 64,
            max_distance: 256,
        }),
        layers: LayerAssignment::AllLayers,
    }];

    let mut order_changed = base.clone();
    let stages: Vec<OutputTransformStage> = order_changed
        .output_transforms
        .stages
        .iter()
        .rev()
        .cloned()
        .collect();
    order_changed.output_transforms.stages = stages;

    let mut schema_changed = base.clone();
    schema_changed.compatibility.state_schema = vec![StateSchemaRef {
        schema: base
            .compatibility
            .state_schema
            .first()
            .expect("the fixture declares one schema")
            .schema
            .clone(),
        version: SemanticVersion::new(4),
    }];

    let mut tap_changed = base.clone();
    let first = tap_changed
        .auxiliaries
        .first()
        .expect("the fixture declares one auxiliary")
        .clone();
    tap_changed.auxiliaries = vec![AuxiliaryModelContract::new(
        first.role().clone(),
        first.component().clone(),
        first.target_compatibility().clone(),
        first.input_abi(),
        first.output_abi(),
        vec![HiddenStateTapContract::new(
            15,
            HiddenStateTapPoint::AfterMixer,
            4_096,
        )],
        first.accepted_output_semantics(),
        first.quantization_compatibility().to_vec(),
    )];

    for (what, manifest) in [
        ("tokenizer", tokenizer_changed),
        ("position encoding", position_changed),
        ("output transform ordering", order_changed),
        ("state schema", schema_changed),
        ("hidden-state tap", tap_changed),
    ] {
        assert_ne!(
            manifest.fingerprint().expect("the variant fingerprints"),
            base_fingerprint,
            "changing the {what} must invalidate the bundle fingerprint and its dependent caches"
        );
    }
}

// ---- the common format path ---------------------------------------------------------------------

struct CountingBuilder;

impl ModelGraphBuilder for CountingBuilder {
    type Source = CountingWeightSource;
    type Partial = ();
    type Graph = usize;
    type Refusal = ();

    fn build(
        &mut self,
        input: crate::weights::ModelGraphBuildInput<'_, CountingWeightSource>,
        target: &mut crate::weights::ModelGraphBuildTarget<'_, (), usize, ()>,
    ) -> Result<(), crate::error::ModelLoadInterrupted> {
        // Every input is used: a builder that ignored the metadata or the schema would be a
        // builder the ordering of the path did not actually feed.
        target.deposit_result(
            input.resolved().len() + input.metadata().len() + input.state_schema().len(),
        );
        Ok(())
    }
}

#[test]
fn the_format_path_runs_in_order_and_is_total_in_both_directions() {
    use crate::weights::load::test_support::{mapping_body, refusal};
    use crate::weights::{
        ModelGraphConstruction, ModelGraphOutcome, ModelLoadBudget, ModelMappingInput,
    };
    let artifact = fixture_hash("fixture-artifact", b"target").expect("hashes");
    let source = CountingWeightSource::gguf(artifact.clone()).expect("the source builds");
    let target = ModelComponentRef::new(
        component("fixture-target"),
        ComponentKind::Target,
        artifact.clone(),
        1,
        WeightArtifactFormat::Gguf,
    );

    let mut mapping = CanonicalTensorMapping::new();
    mapping
        .map(
            CanonicalTensorName::new("token_embd.weight").expect("canonical"),
            "token_embd.weight",
        )
        .expect("the mapping accepts one pair");

    let mut construction = ModelGraphConstruction::prepare(
        source,
        target,
        ModelMappingInput::Explicit(mapping),
        BundleFixture::state_schema().expect("a schema"),
        CountingBuilder,
        (),
        ModelLoadBudget::new(tenta_graph::ConstructionBudget::DEFAULT_LIMITS),
    );
    ArtifactStage::of(construction.stage_body())
        .expect("stage one reads the metadata")
        .bind()
        .expect("stage two matches the manifest")
        .registry()
        .expect("stage three builds the registry")
        .map()
        .expect("stage four resolves the canonical names");
    crate::weights::MappedStage::build(&mut construction).expect("stage five reaches the builder");
    let ModelGraphOutcome::Complete(outcome) = construction.into_outcome() else {
        panic!("the build completes");
    };
    assert_eq!(outcome.construction().result(), Some(&(1 + 1 + 1)));

    // A canonical name with no source tensor.
    let mut hole = CanonicalTensorMapping::new();
    hole.map(
        CanonicalTensorName::new("output.weight").expect("canonical"),
        "output.weight",
    )
    .expect("the mapping accepts one pair");
    let body = mapping_body(
        CountingWeightSource::gguf(artifact.clone()).expect("the source builds"),
        ModelMappingInput::Explicit(hole),
    );
    assert!(body.registry().is_some(), "the registry builds");
    assert!(matches!(
        refusal(&body),
        Some(ModelRuntimeRefusal::TensorMappingMismatch { .. })
    ));

    // A source tensor no canonical name claims: the mapping is total in both directions, so a
    // weight that rode along in the container is a refusal rather than a silently ignored tensor.
    let body = mapping_body(
        CountingWeightSource::gguf(artifact).expect("the source builds"),
        ModelMappingInput::Explicit(CanonicalTensorMapping::new()),
    );
    assert!(matches!(
        refusal(&body),
        Some(ModelRuntimeRefusal::TensorMappingMismatch { .. })
    ));

    // safetensors has a reader as of TF-P02-023 — `SafetensorsWeightSource` over
    // `tenta-model-formats`' parser — so this is where the path stops refusing it. The two families
    // that still have none are checked below and in
    // `safetensors_has_a_reader_and_the_two_formats_without_one_still_refuse`.
    assert_eq!(WeightArtifactFormat::Safetensors.require_reader(), Ok(()));
    let vendor = WeightArtifactFormat::Vendor {
        vendor: SemanticName::new("acme").expect("canonical"),
        format: SemanticName::new("blob").expect("canonical"),
        version: 1,
    };
    assert!(matches!(
        vendor.require_reader(),
        Err(ModelRuntimeRefusal::NoReaderForFormat { .. })
    ));
}

/// A source whose tensors can be made to lie about their extents.
#[derive(Debug)]
struct RawSource {
    format: WeightArtifactFormat,
    artifacts: Vec<crate::weights::SourceArtifactFact>,
    hash: ContentHash,
    len: u64,
    metadata: crate::weights::ArtifactMetadata,
    tensors: Vec<SourceTensorDescriptor>,
}

impl WeightArtifactSource for RawSource {
    fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }

    fn artifact_hash(&self) -> &ContentHash {
        &self.hash
    }

    fn artifact_len(&self) -> u64 {
        self.len
    }

    fn source_artifacts(&self) -> &[crate::weights::SourceArtifactFact] {
        &self.artifacts
    }

    fn metadata(&self) -> &crate::weights::ArtifactMetadata {
        &self.metadata
    }

    fn tensors(&self) -> &[SourceTensorDescriptor] {
        &self.tensors
    }
}

/// The one-artifact fact table a test declaration stores once when it is built (decision D2), with
/// the values its accessor built on every call before.
fn primary_fact_table(
    format: &WeightArtifactFormat,
    byte_length: u64,
    hash: &ContentHash,
) -> Vec<crate::weights::SourceArtifactFact> {
    vec![crate::weights::SourceArtifactFact {
        ordinal: 0,
        role: 0,
        relative_locator: "primary".into(),
        archive_member: None,
        format: format.clone(),
        byte_length,
        declared_hash: Some(hash.clone()),
        derivation: None,
    }]
}

impl RawSource {
    /// Stores the fact table once the declaration is complete.
    fn sealed(mut self) -> Self {
        self.artifacts = primary_fact_table(&self.format, self.len, &self.hash);
        self
    }
}

impl PairSource {
    /// Stores the fact table once the declaration is complete.
    fn sealed(mut self) -> Self {
        self.artifacts = primary_fact_table(&self.format, self.len, &self.hash);
        self
    }
}

#[test]
fn tensor_registry_refuses_untrusted_extents() {
    let hash = fixture_hash("fixture-artifact", b"raw").expect("hashes");
    let mut metadata = crate::weights::ArtifactMetadata::new();
    metadata
        .declare("general.name", MetadataScalar::Text("raw".into()))
        .expect("one entry");

    // Past the end of the file.
    let past_end = RawSource {
        hash: hash.clone(),
        len: 128,
        metadata: metadata.clone(),
        tensors: vec![{
            let name: String = "a".into();
            let dimensions = vec![4];
            let order = TensorDimensionOrder::InnermostFirst;
            let encoding = SourceEncoding::gguf(
                QuantizationType::F32,
                3,
                tenta_model_formats::GgufByteOrder::Little,
            )
            .expect("declared GGUF source profile");
            let range = crate::weights::SourceRange {
                artifact: 0,
                offset: 120,
                length: 32,
            };
            let payload =
                crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                    .expect("declared byte or block geometry");
            SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
        }],
        format: WeightArtifactFormat::Gguf,
        artifacts: Vec::new(),
    }
    .sealed();
    assert!(matches!(
        crate::weights::load::test_support::refusal(
            &crate::weights::load::test_support::registry_body(past_end)
        ),
        Some(&ModelRuntimeRefusal::TensorOutOfArtifact { .. })
    ));

    // An offset plus a length that would wrap.
    let wrapping = RawSource {
        hash: hash.clone(),
        len: u64::MAX,
        metadata: metadata.clone(),
        tensors: vec![{
            let name: String = "a".into();
            let dimensions = vec![4];
            let order = TensorDimensionOrder::InnermostFirst;
            let encoding = SourceEncoding::gguf(
                QuantizationType::F32,
                3,
                tenta_model_formats::GgufByteOrder::Little,
            )
            .expect("declared GGUF source profile");
            let range = crate::weights::SourceRange {
                artifact: 0,
                offset: u64::MAX,
                length: 8,
            };
            let payload =
                crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                    .expect("declared byte or block geometry");
            SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
        }],
        format: WeightArtifactFormat::Gguf,
        artifacts: Vec::new(),
    }
    .sealed();
    assert!(matches!(
        crate::weights::load::test_support::refusal(
            &crate::weights::load::test_support::registry_body(wrapping)
        ),
        Some(&ModelRuntimeRefusal::ArithmeticOverflow { .. })
    ));

    // Dimensions whose product would wrap.
    let huge = RawSource {
        hash: hash.clone(),
        len: 1_024,
        metadata: metadata.clone(),
        tensors: vec![{
            let name: String = "a".into();
            let dimensions = vec![u64::MAX, 4];
            let order = TensorDimensionOrder::InnermostFirst;
            let encoding = SourceEncoding::gguf(
                QuantizationType::F32,
                3,
                tenta_model_formats::GgufByteOrder::Little,
            )
            .expect("declared GGUF source profile");
            let range = crate::weights::SourceRange {
                artifact: 0,
                offset: 0,
                length: 16,
            };
            let payload =
                crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                    .expect("declared byte or block geometry");
            SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
        }],
        format: WeightArtifactFormat::Gguf,
        artifacts: Vec::new(),
    }
    .sealed();
    assert!(matches!(
        crate::weights::load::test_support::refusal(
            &crate::weights::load::test_support::registry_body(huge)
        ),
        Some(&ModelRuntimeRefusal::ArithmeticOverflow { .. })
    ));

    // Two tensors under one name.
    let duplicated = RawSource {
        hash,
        len: 1_024,
        metadata,
        tensors: vec![
            {
                let name: String = "a".into();
                let dimensions = vec![4];
                let order = TensorDimensionOrder::InnermostFirst;
                let encoding = SourceEncoding::gguf(
                    QuantizationType::F32,
                    3,
                    tenta_model_formats::GgufByteOrder::Little,
                )
                .expect("declared GGUF source profile");
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: 0,
                    length: 16,
                };
                let payload =
                    crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                        .expect("declared byte or block geometry");
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            },
            {
                let name: String = "a".into();
                let dimensions = vec![4];
                let order = TensorDimensionOrder::InnermostFirst;
                let encoding = SourceEncoding::gguf(
                    QuantizationType::F32,
                    3,
                    tenta_model_formats::GgufByteOrder::Little,
                )
                .expect("declared GGUF source profile");
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: 16,
                    length: 16,
                };
                let payload =
                    crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                        .expect("declared byte or block geometry");
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            },
        ],
        format: WeightArtifactFormat::Gguf,
        artifacts: Vec::new(),
    }
    .sealed();
    assert!(matches!(
        crate::weights::load::test_support::refusal(
            &crate::weights::load::test_support::registry_body(duplicated)
        ),
        Some(&ModelRuntimeRefusal::DuplicateSourceTensor { .. })
    ));
}

// ---- checkpoint conversion -----------------------------------------------------------------------

/// A minimal data-only pickle: `{"tensors": {...}, "metadata": {...}}`.
fn data_only_checkpoint() -> Vec<u8> {
    let mut stream = vec![0x80, 0x04];
    stream.push(b'}'); // the document
    push_text(&mut stream, "tensors");
    stream.push(b'}'); // the tensor table
    push_text(&mut stream, "token_embd.weight");
    stream.push(b'}'); // one tensor
    push_text(&mut stream, "dtype");
    push_text(&mut stream, "float32");
    stream.push(b's');
    push_text(&mut stream, "shape");
    stream.push(b']');
    stream.push(b'(');
    stream.push(b'K');
    stream.push(8);
    stream.push(b'K');
    stream.push(16);
    stream.push(b'e'); // APPENDS
    stream.push(b's');
    push_text(&mut stream, "data_offset");
    stream.push(b'K');
    stream.push(0);
    stream.push(b's');
    push_text(&mut stream, "byte_len");
    stream.push(b'M');
    stream.extend_from_slice(&512_u16.to_le_bytes());
    stream.push(b's');
    stream.push(b's'); // tensor table["token_embd.weight"] = tensor
    stream.push(b's'); // document["tensors"] = table
    push_text(&mut stream, "metadata");
    stream.push(b'}');
    push_text(&mut stream, "producer");
    push_text(&mut stream, "trusted-exporter");
    stream.push(b's');
    stream.push(b's');
    stream.push(b'.');
    stream
}

fn push_text(stream: &mut Vec<u8>, text: &str) {
    stream.push(0x8c);
    stream.push(u8::try_from(text.len()).expect("fixture strings are short"));
    stream.extend_from_slice(text.as_bytes());
}

#[test]
fn pickle_data_only_document_converts() {
    // Without this, "the reader refuses everything" would pass every refusal test below.
    let converted = PickleScanner::bounded()
        .convert(&data_only_checkpoint(), &default_conversion_allowlist())
        .expect("a data-only document converts");
    assert_eq!(converted.tensors().len(), 1);
    let tensor = converted.tensors().first().expect("one tensor");
    assert_eq!(tensor.name(), "token_embd.weight");
    assert_eq!(tensor.dtype(), "float32");
    assert_eq!(tensor.shape(), &[8, 16]);
    assert_eq!(tensor.byte_len(), 512);
    assert_eq!(
        converted.metadata().get("producer"),
        Some(&PickleValue::Text(String::from("trusted-exporter")))
    );
    assert!(converted.opcodes() > 10);
}

#[test]
fn pickle_checkpoint_never_executes() {
    let scanner = PickleScanner::bounded();
    let allowlist = default_conversion_allowlist();

    // The four families, each fed as a real opcode stream and each refused by name.
    let cases: [(&str, u8, PickleDefect); 8] = [
        ("GLOBAL", b'c', PickleDefect::GlobalReference),
        ("STACK_GLOBAL", 0x93, PickleDefect::GlobalReference),
        ("REDUCE", b'R', PickleDefect::Call),
        ("NEWOBJ", 0x81, PickleDefect::Call),
        ("INST", b'i', PickleDefect::Call),
        ("OBJ", b'o', PickleDefect::Call),
        ("BUILD", b'b', PickleDefect::ObjectBuild),
        ("BINPERSID", b'Q', PickleDefect::PersistentId),
    ];
    for (name, opcode, defect) in cases {
        let mut stream = vec![0x80, 0x04, b'}'];
        stream.push(opcode);
        stream.push(b'.');
        assert_eq!(
            scanner.convert(&stream, &allowlist),
            Err(ModelRuntimeRefusal::PickleStreamRefused { defect, offset: 3 }),
            "{name} must be refused, and refused as {defect:?}"
        );
    }

    // The shape a real `torch.save` file has: a global naming `torch._utils._rebuild_tensor_v2`
    // followed by the call that would run it. Nothing resolves the name, because there is no table
    // to resolve it in.
    let mut torch_shaped = vec![0x80, 0x04];
    push_text(&mut torch_shaped, "torch._utils");
    push_text(&mut torch_shaped, "_rebuild_tensor_v2");
    torch_shaped.push(0x93); // STACK_GLOBAL
    torch_shaped.push(b')');
    torch_shaped.push(b'R'); // REDUCE
    torch_shaped.push(b'.');
    assert_eq!(
        scanner.convert(&torch_shaped, &allowlist),
        Err(ModelRuntimeRefusal::PickleStreamRefused {
            defect: PickleDefect::GlobalReference,
            offset: 36,
        }),
        "a stock pytorch checkpoint is refused at the global, before the call"
    );

    // An opcode outside the set entirely, refused by its byte.
    let unknown = vec![0x80, 0x04, 0xff, b'.'];
    assert_eq!(
        scanner.convert(&unknown, &allowlist),
        Err(ModelRuntimeRefusal::ForbiddenPickleOpcode {
            opcode: 0xff,
            offset: 2
        })
    );

    // A protocol this reader does not implement.
    assert_eq!(
        scanner.convert(&[0x80, 0x01, b'}', b'.'], &allowlist),
        Err(ModelRuntimeRefusal::PickleStreamRefused {
            defect: PickleDefect::UnsupportedProtocol,
            offset: 0
        })
    );

    // A dtype nobody allowlisted, refused through `tenta-security`'s list rather than a second one.
    let mut narrowed = data_only_checkpoint();
    let float32 = b"float32";
    let at = narrowed
        .windows(float32.len())
        .position(|window| window == float32)
        .expect("the fixture declares float32");
    narrowed
        .get_mut(at..at + float32.len())
        .expect("the window is inside the stream")
        .copy_from_slice(b"complx8");
    assert!(matches!(
        scanner.convert(&narrowed, &allowlist),
        Err(ModelRuntimeRefusal::ConvertedTypeNotOnAllowlist { .. })
    ));

    // Bytes after STOP, and a truncated stream.
    let mut trailing = data_only_checkpoint();
    trailing.push(0x00);
    assert!(matches!(
        scanner.scan(&trailing),
        Err(ModelRuntimeRefusal::PickleStreamRefused {
            defect: PickleDefect::TrailingBytes,
            ..
        })
    ));
    let truncated = &data_only_checkpoint()[..6];
    assert!(matches!(
        scanner.scan(truncated),
        Err(ModelRuntimeRefusal::PickleStreamRefused { .. })
    ));
}

#[test]
fn cold_start_refuses_a_report_with_a_phase_nobody_measured() {
    let mut timer = ColdStartTimer::new();
    timer.record(ColdStartPhase::WeightLoad, Duration::from_millis(120));
    timer.record(ColdStartPhase::PlanCompilation, Duration::from_millis(40));
    assert_eq!(
        timer.finish(),
        Err(ModelRuntimeRefusal::ColdStartPhaseMissing { phase: "warmup" })
    );
    timer.record(ColdStartPhase::Warmup, Duration::from_millis(7));
    let report = timer.finish().expect("all three phases are recorded");
    assert_eq!(
        report.phase(ColdStartPhase::WeightLoad),
        Duration::from_millis(120)
    );
    assert_eq!(report.total(), Ok(Duration::from_millis(167)));
}

// ---- residency ------------------------------------------------------------------------------------

fn resident_key(text: &str) -> ResidentModelKey {
    ResidentModelKey::new(
        ModelBundleId::new(text).expect("canonical"),
        ModelBundleVersion::new(1).expect("one is not zero"),
    )
}

fn complete_cold_start() -> crate::residency::ColdStartReport {
    let mut timer = ColdStartTimer::new();
    for phase in ColdStartPhase::ALL {
        timer.record(*phase, Duration::from_millis(1));
    }
    timer.finish().expect("all three phases are recorded")
}

#[test]
fn model_eviction_is_policy_not_allocation() {
    let device = DeviceId::new(1).expect("one is not zero");
    let tenant = TenantId::new(1).expect("one is not zero");
    let mut ledger = ResidencyLedger::new();
    ledger.declare_budget(device, tenant, 1_000);

    let first = resident_key("model-one");
    let reservation = ledger
        .reserve(first.clone(), device, tenant, 700)
        .expect("seven hundred fits in a thousand");
    ledger
        .materialize(reservation, 5, false, complete_cold_start())
        .expect("the reservation materialises");

    let before: Vec<ResidentModelKey> = ledger
        .residents()
        .map(|resident| resident.key().clone())
        .collect();

    // The allocation that does not fit. It refuses; it does not go looking for something to throw
    // out, and the resident set is byte-for-byte what it was.
    let second = resident_key("model-two");
    assert_eq!(
        ledger.reserve(second.clone(), device, tenant, 600),
        Err(ModelRuntimeRefusal::ResidencyBudgetExhausted {
            model: second.to_string(),
            requested: 600,
            available: 300,
        })
    );
    let after: Vec<ResidentModelKey> = ledger
        .residents()
        .map(|resident| resident.key().clone())
        .collect();
    assert_eq!(
        before, after,
        "a refused reservation must not have evicted anything"
    );
    assert!(ledger.is_resident(&first));

    // Room is made only by asking the policy for it.
    let evicted = ledger
        .evict(ModelEvictionPolicy::LeastRecentlyUsed, device, tenant)
        .expect("there is an unpinned candidate");
    assert_eq!(evicted, first);
    assert!(!ledger.is_resident(&first));
    let reservation = ledger
        .reserve(second.clone(), device, tenant, 600)
        .expect("six hundred fits once the policy made room");
    ledger
        .materialize(reservation, 5, true, complete_cold_start())
        .expect("the reservation materialises, pinned");

    // A pinned model is never a candidate, and a policy with nothing to take refuses.
    assert_eq!(
        ledger.evict(ModelEvictionPolicy::LowestPriority, device, tenant),
        Err(ModelRuntimeRefusal::NoEvictionCandidate {
            pinned: 1,
            resident: 1
        })
    );
    assert!(ledger.is_resident(&second));
}

#[test]
fn nonresident_model_requires_reservation() {
    let device = DeviceId::new(1).expect("one is not zero");
    let tenant = TenantId::new(1).expect("one is not zero");
    let mut ledger = ResidencyLedger::new();
    ledger.declare_budget(device, tenant, 1_000);
    let key = resident_key("model-one");

    assert_eq!(
        ledger.admit_request(&key),
        Err(ModelRuntimeRefusal::ResidencyReservationMissing {
            model: key.to_string()
        }),
        "a request for a model that is neither resident nor reserved must be refused"
    );

    let reservation = ledger
        .reserve(key.clone(), device, tenant, 400)
        .expect("four hundred fits");
    assert_eq!(
        ledger.admit_request(&key),
        Ok(()),
        "a reservation for the materialisation is what admission needs"
    );
    // The reservation is linear: it is consumed by the materialisation and cannot be spent twice.
    ledger
        .materialize(reservation.clone(), 1, false, complete_cold_start())
        .expect("the first materialisation succeeds");
    let after_materialization = ledger.clone();
    assert_eq!(
        ledger.materialize(reservation, 1, false, complete_cold_start()),
        Err(ModelRuntimeRefusal::ResidencyReservationMissing {
            model: key.to_string()
        })
    );
    assert_eq!(ledger, after_materialization);
    assert_eq!(ledger.admit_request(&key), Ok(()));
    assert_eq!(ledger.resident_count(), 1);
}

fn assert_foreign_receipt_mismatch(
    target_device: DeviceId,
    target_tenant: TenantId,
    target_bytes: u64,
    foreign_device: DeviceId,
    foreign_tenant: TenantId,
    foreign_bytes: u64,
) {
    let key = resident_key("foreign-receipt");
    let mut target = ResidencyLedger::new();
    target.declare_budget(target_device, target_tenant, 1_000);
    let mut foreign = ResidencyLedger::new();
    foreign.declare_budget(foreign_device, foreign_tenant, 1_000);
    let target_receipt = target
        .reserve(key.clone(), target_device, target_tenant, target_bytes)
        .expect("the target receipt fits");
    let foreign_receipt = foreign
        .reserve(key.clone(), foreign_device, foreign_tenant, foreign_bytes)
        .expect("the foreign receipt fits");
    let target_before = target.clone();
    let foreign_before = foreign.clone();

    assert_eq!(
        target.materialize(foreign_receipt, 1, false, complete_cold_start()),
        Err(ModelRuntimeRefusal::ResidencyReservationMismatch {
            model: key.to_string()
        })
    );
    assert_eq!(target, target_before);
    assert_eq!(foreign, foreign_before);
    assert_eq!(
        target.available(target_device, target_tenant),
        Ok(1_000 - target_bytes)
    );
    assert_eq!(
        foreign.available(foreign_device, foreign_tenant),
        Ok(1_000 - foreign_bytes)
    );
    assert_eq!(target_receipt.key(), &key);
    assert_eq!(target.admit_request(&key), Ok(()));
}

#[test]
fn foreign_receipt_with_same_key_is_refused_without_ledger_mutation() {
    let device_one = DeviceId::new(1).expect("one is not zero");
    let device_two = DeviceId::new(2).expect("two is not zero");
    let tenant_one = TenantId::new(1).expect("one is not zero");
    let tenant_two = TenantId::new(2).expect("two is not zero");

    assert_foreign_receipt_mismatch(device_one, tenant_one, 100, device_two, tenant_one, 100);
    assert_foreign_receipt_mismatch(device_one, tenant_one, 100, device_one, tenant_two, 100);
    assert_foreign_receipt_mismatch(device_one, tenant_one, 100, device_one, tenant_one, 200);
}

#[test]
fn duplicate_materialization_preserves_pending_receipt() {
    let device = DeviceId::new(1).expect("one is not zero");
    let tenant = TenantId::new(1).expect("one is not zero");
    let key = resident_key("duplicate-receipt");
    let mut ledger = ResidencyLedger::new();
    ledger.declare_budget(device, tenant, 1_000);
    let first = ledger
        .reserve(key.clone(), device, tenant, 400)
        .expect("the first receipt fits");
    ledger
        .materialize(first, 3, false, complete_cold_start())
        .expect("the first publication succeeds");
    let second = ledger
        .reserve(key.clone(), device, tenant, 200)
        .expect("the second receipt fits beside the resident");
    let before = ledger.clone();

    assert_eq!(
        ledger.materialize(second, 4, true, complete_cold_start()),
        Err(ModelRuntimeRefusal::DuplicateModelVersion {
            model: key.bundle().as_str().to_owned(),
            version: key.version().get(),
        })
    );
    assert_eq!(ledger, before);
    assert_eq!(ledger.available(device, tenant), Ok(400));
}

// ---- hot replacement ------------------------------------------------------------------------------

#[test]
fn hot_replacement_snapshot_isolation() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let first = fixture
        .activate(ServingMode::MultiTenant)
        .expect("version one activates");
    let mut second_manifest = fixture.manifest.clone();
    second_manifest.version = ModelBundleVersion::new(2).expect("two is not zero");
    second_manifest.tokenizer = second_manifest.tokenizer.with_vocabulary_size(48_000);
    // Version two really does carry a different tokenizer, so the store resolves a different
    // tokenizer artifact for it. The loader compares the two, so a test that means "new tokenizer"
    // has to say it on both sides.
    let mut second_tokenizer = BundleFixture::tokenizer_contract();
    second_tokenizer.vocabulary_size = 48_000;
    let second = fixture
        .activate_manifest_reading(
            &second_manifest,
            ServingMode::MultiTenant,
            &second_tokenizer,
        )
        .expect("version two activates");

    let registry = ModelRegistry::new();
    let id = fixture.manifest.id.clone();
    registry.publish(first).expect("version one publishes");

    // A request in flight: it pinned version one before the publication and must finish on it.
    let in_flight = registry.resolve(&id).expect("the model resolves");
    assert_eq!(
        in_flight.version(),
        ModelBundleVersion::new(1).expect("one is not zero")
    );

    // Readers loop while the publisher publishes. Each of them checks that the snapshot it got
    // agrees with itself — which a half-published model would not.
    let observed = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..2_000 {
                    let Ok(snapshot) = registry.resolve(&id) else {
                        continue;
                    };
                    assert_eq!(
                        snapshot.is_internally_consistent(),
                        Ok(true),
                        "a snapshot must never be assembled from two publications"
                    );
                    let version = snapshot.version().get();
                    assert!(
                        version == 1 || version == 2,
                        "a reader saw version {version}, which nobody published"
                    );
                    observed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
        scope.spawn(|| {
            registry.publish(second).expect("version two publishes");
        });
    });
    assert_eq!(observed.load(std::sync::atomic::Ordering::Relaxed), 8_000);

    // The in-flight request still holds version one, after the publication and after the entry was
    // replaced. Its bundle is unchanged, not merely its number.
    assert_eq!(
        in_flight.version(),
        ModelBundleVersion::new(1).expect("one is not zero")
    );
    assert_eq!(
        in_flight.bundle().manifest().tokenizer.vocabulary_size(),
        32_000
    );
    // And a new request gets the new version.
    let fresh = registry.resolve(&id).expect("the model resolves");
    assert_eq!(
        fresh.version(),
        ModelBundleVersion::new(2).expect("two is not zero")
    );
    assert_eq!(
        fresh.bundle().manifest().tokenizer.vocabulary_size(),
        48_000
    );
    assert!(fresh.publication() > in_flight.publication());

    // Retiring the model does not pull it out from under the request that pinned it.
    registry.retire(&id).expect("the model is published");
    assert_eq!(
        in_flight.version(),
        ModelBundleVersion::new(1).expect("one is not zero")
    );
    assert!(matches!(
        registry.resolve(&id),
        Err(ModelRuntimeRefusal::UnknownModel { .. })
    ));
}

#[test]
fn publishing_one_version_twice_is_refused() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let registry = ModelRegistry::new();
    registry
        .publish(
            fixture
                .activate(ServingMode::MultiTenant)
                .expect("activates"),
        )
        .expect("the first publication succeeds");
    assert!(matches!(
        registry.publish(
            fixture
                .activate(ServingMode::MultiTenant)
                .expect("activates")
        ),
        Err(ModelRuntimeRefusal::DuplicateModelVersion { version: 1, .. })
    ));
}

// ---- one model in two containers ----------------------------------------------------------------

/// A source built directly from descriptors, so a test can hand the path the exact pair of
/// containers it wants to compare without a file on disk.
#[derive(Debug)]
struct PairSource {
    format: WeightArtifactFormat,
    artifacts: Vec<crate::weights::SourceArtifactFact>,
    hash: ContentHash,
    len: u64,
    metadata: crate::weights::ArtifactMetadata,
    tensors: Vec<SourceTensorDescriptor>,
}

impl WeightArtifactSource for PairSource {
    fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }

    fn artifact_hash(&self) -> &ContentHash {
        &self.hash
    }

    fn artifact_len(&self) -> u64 {
        self.len
    }

    fn source_artifacts(&self) -> &[crate::weights::SourceArtifactFact] {
        &self.artifacts
    }

    fn metadata(&self) -> &crate::weights::ArtifactMetadata {
        &self.metadata
    }

    fn tensors(&self) -> &[SourceTensorDescriptor] {
        &self.tensors
    }
}

/// The same two weights, spelled and stored the way each container spells and stores them.
///
/// `blk.0.attn_q.weight` is `[6656, 4096]` innermost-first in GGUF and `[4096, 6656]`
/// outermost-first in the safetensors export — the exact pair of spellings measured on
/// `Muse-Glimmer-30B` (`evidence/TF-P02-023/canonical-mapping.md`).
fn container_pair() -> (PairSource, PairSource) {
    let gguf = PairSource {
        format: WeightArtifactFormat::Gguf,
        hash: fixture_hash("fixture-artifact", b"pair-gguf").expect("hashes"),
        len: 1 << 30,
        metadata: crate::weights::ArtifactMetadata::new(),
        tensors: vec![
            {
                let name: String = "blk.0.attn_q.weight".into();
                let dimensions = vec![6_656, 4_096];
                let order = TensorDimensionOrder::InnermostFirst;
                let encoding = SourceEncoding::gguf(
                    QuantizationType::Q4K,
                    3,
                    tenta_model_formats::GgufByteOrder::Little,
                )
                .expect("declared GGUF source profile");
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: 0,
                    length: 15_335_424,
                };
                let payload =
                    crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                        .expect("declared byte or block geometry");
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            },
            {
                let name: String = "output_norm.weight".into();
                let dimensions = vec![6_656];
                let order = TensorDimensionOrder::InnermostFirst;
                let encoding = SourceEncoding::gguf(
                    QuantizationType::F32,
                    3,
                    tenta_model_formats::GgufByteOrder::Little,
                )
                .expect("declared GGUF source profile");
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: 15_335_424,
                    length: 26_624,
                };
                let payload =
                    crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                        .expect("declared byte or block geometry");
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            },
        ],
        artifacts: Vec::new(),
    }
    .sealed();
    let safetensors = PairSource {
        format: WeightArtifactFormat::Safetensors,
        hash: fixture_hash("fixture-artifact", b"pair-safetensors").expect("hashes"),
        len: 1 << 30,
        metadata: crate::weights::ArtifactMetadata::new(),
        tensors: vec![
            {
                let name: String = "layers.0.self_attn.q_proj.weight".into();
                let dimensions = vec![4_096, 6_656];
                let order = TensorDimensionOrder::OutermostFirst;
                let encoding = SourceEncoding::safetensors(crate::SafetensorsDtype::Bf16);
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: 0,
                    length: 54_525_952,
                };
                let payload =
                    crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                        .expect("declared byte or block geometry");
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            },
            {
                let name: String = "norm.weight".into();
                let dimensions = vec![6_656];
                let order = TensorDimensionOrder::OutermostFirst;
                let encoding = SourceEncoding::safetensors(crate::SafetensorsDtype::Bf16);
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: 54_525_952,
                    length: 13_312,
                };
                let payload =
                    crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                        .expect("declared byte or block geometry");
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            },
        ],
        artifacts: Vec::new(),
    }
    .sealed();
    (gguf, safetensors)
}

#[test]
fn one_model_in_two_containers_agrees_on_canonical_mapping_and_shape_digest() {
    // This is the claim chapter 19 makes and the one `TF-P02-035` could not check: "swapping GGUF,
    // safetensors ... does not change the bundle if the canonical tensor mapping and fingerprint
    // remain compatible". Under the v1 digest it could not be true of any pair, because the digest wrote the
    // container's own dimension order and its quantization — the two things that always differ.
    let (gguf, safetensors) = container_pair();
    let gguf_body = crate::weights::load::test_support::mapping_body(
        gguf,
        crate::weights::ModelMappingInput::Derive(CanonicalNameScheme::GgufBlockNames),
    );
    let safetensors_body = crate::weights::load::test_support::mapping_body(
        safetensors,
        crate::weights::ModelMappingInput::Derive(CanonicalNameScheme::HuggingFaceModulePaths),
    );
    assert!(gguf_body.registry().is_some(), "the GGUF registry builds");
    assert!(
        safetensors_body.registry().is_some(),
        "the safetensors registry builds"
    );
    // Every GGUF name is already canonical, and every Hugging Face path in this pair has one.
    let gguf_registry = gguf_body.registry().expect("the GGUF registry builds");
    let safetensors_registry = safetensors_body
        .registry()
        .expect("the safetensors registry builds");
    let gguf_mapping = gguf_body.mapping_progress().derived();
    let safetensors_mapping = safetensors_body.mapping_progress().derived();

    // The canonical *names* agree even though the two containers share none of their own spellings.
    let gguf_names: Vec<String> = gguf_mapping
        .canonical_names()
        .map(|name| name.as_str().to_owned())
        .collect();
    let safetensors_names: Vec<String> = safetensors_mapping
        .canonical_names()
        .map(|name| name.as_str().to_owned())
        .collect();
    assert_eq!(gguf_names, safetensors_names);
    assert_eq!(
        gguf_names,
        vec![
            String::from("blk.0.attn_q.weight"),
            String::from("output_norm.weight")
        ]
    );
    for canonical in &gguf_names {
        let name = CanonicalTensorName::new(canonical).expect("canonical");
        assert_ne!(
            gguf_mapping.source_of(&name),
            safetensors_mapping.source_of(&name),
            "the two containers really do spell {canonical} differently"
        );
    }

    let gguf_resolved = gguf_body.resolved().expect("resolves");
    let safetensors_resolved = safetensors_body.resolved().expect("resolves");

    assert_eq!(
        gguf_resolved.canonical_shape_digest().expect("digests"),
        safetensors_resolved
            .canonical_shape_digest()
            .expect("digests"),
        "one model in two containers is one canonical shape digest"
    );

    // And the difference that is real is still visible, in the digest that exists to hold it.
    assert_ne!(
        gguf_resolved.physical_encoding_digest().expect("digests"),
        safetensors_resolved
            .physical_encoding_digest()
            .expect("digests"),
        "a Q4_K derivative of a BF16 export is not the same numbers, and the encoding digest says so"
    );

    // The physical registry digests differ too, which is what they are for.
    assert_ne!(
        gguf_registry.digest().expect("digests"),
        safetensors_registry.digest().expect("digests")
    );
}

/// A one-tensor safetensors container, spelled in bytes.
///
/// `TF-P02-035`'s reader is the only thing that turns these bytes into descriptors, so a test that
/// starts here is a test of the whole seam between the two crates rather than of hand-written
/// descriptors that happen to agree with it.
fn safetensors_container_bytes(header: &str, data_len: usize) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.resize(8 + header.len() + data_len, 0);
    bytes
}

#[test]
fn a_safetensors_container_read_from_bytes_carries_the_canonical_dimension_order() {
    // `TF-P02-035`'s verification found that nothing in this workspace built a
    // `SafetensorsWeightSource` under `#[cfg(test)]`, so flipping the one constant that declares
    // how safetensors spells a shape — `weights.rs`, `TensorDimensionOrder::OutermostFirst` —
    // survived the whole gate. Only the evidence procedure caught it. This is that mutation's
    // test, written against real container bytes.
    let header = r#"{"layers.0.self_attn.q_proj.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}"#;
    let bytes = safetensors_container_bytes(header, 12);
    let len = bytes.len() as u64;
    let document = tenta_model_formats::SafetensorsBudget::single_file(
        tenta_model_formats::SafetensorsLimits::default(),
    )
    .and_then(|mut budget| {
        tenta_model_formats::SafetensorsDocument::read(
            std::io::Cursor::new(bytes),
            len,
            &mut budget,
        )
    })
    .expect("the container is well formed");
    let source =
        crate::weights::SafetensorsWeightSource::of(&document).expect("the source translates");

    // safetensors writes the outermost extent first, so the declared extents already are the
    // canonical ones. Both halves are asserted: the declaration and what it produces.
    let descriptor = &source.tensors()[0];
    assert_eq!(
        descriptor.dimension_order(),
        TensorDimensionOrder::OutermostFirst
    );
    assert_eq!(descriptor.dimensions(), [2, 3]);
    assert_eq!(descriptor.canonical_dimensions(), vec![2, 3]);

    // And the consequence that matters: the same weight written the GGUF way, innermost-first,
    // has to reach the same canonical shape digest. Reverse the safetensors declaration and this
    // stops holding, which is what makes the assertion above load-bearing rather than decorative.
    let gguf = PairSource {
        format: WeightArtifactFormat::Gguf,
        hash: fixture_hash("fixture-artifact", b"bytes-gguf").expect("hashes"),
        len: 1 << 20,
        metadata: crate::weights::ArtifactMetadata::new(),
        tensors: vec![{
            let name: String = "blk.0.attn_q.weight".into();
            let dimensions = vec![3, 2];
            let order = TensorDimensionOrder::InnermostFirst;
            let encoding = SourceEncoding::gguf(
                QuantizationType::F32,
                3,
                tenta_model_formats::GgufByteOrder::Little,
            )
            .expect("declared GGUF source profile");
            let range = crate::weights::SourceRange {
                artifact: 0,
                offset: 0,
                length: 24,
            };
            let payload =
                crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                    .expect("declared byte or block geometry");
            SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
        }],
        artifacts: Vec::new(),
    }
    .sealed();

    let safetensors_body = crate::weights::load::test_support::mapping_body(
        source,
        crate::weights::ModelMappingInput::Derive(CanonicalNameScheme::HuggingFaceModulePaths),
    );
    let gguf_body = crate::weights::load::test_support::mapping_body(
        gguf,
        crate::weights::ModelMappingInput::Derive(CanonicalNameScheme::GgufBlockNames),
    );
    // The Hugging Face path has a canonical name and the GGUF name already is one.
    let safetensors_digest = safetensors_body
        .resolved()
        .expect("resolves")
        .canonical_shape_digest()
        .expect("digests");
    let gguf_digest = gguf_body
        .resolved()
        .expect("resolves")
        .canonical_shape_digest()
        .expect("digests");
    assert_eq!(
        safetensors_digest, gguf_digest,
        "one weight in two containers is one canonical shape digest, and the safetensors side of \
         that equality is read out of real container bytes"
    );
}

#[test]
fn the_canonical_shape_digest_is_invariant_to_container_order_and_encoding_only() {
    // Invariance is only useful if it is bounded. These four probes fix exactly what moves the
    // digest and what does not.
    let base = |dimensions: Vec<u64>,
                order: TensorDimensionOrder,
                encoding: SourceEncoding,
                name: &str| {
        let source = PairSource {
            format: WeightArtifactFormat::Gguf,
            hash: fixture_hash("fixture-artifact", b"probe").expect("hashes"),
            len: 1 << 30,
            metadata: crate::weights::ArtifactMetadata::new(),
            tensors: vec![{
                let name: String = name.into();
                let elements = dimensions.iter().product::<u64>();
                let length = match encoding.geometry() {
                    crate::weights::SourceStorageGeometry::Bits(bits) => {
                        elements * u64::from(bits) / 8
                    }
                    crate::weights::SourceStorageGeometry::Blocks {
                        elements: block,
                        bytes,
                    } => elements / block * bytes,
                    crate::weights::SourceStorageGeometry::ByteStrings => {
                        panic!("fixed-width fixture")
                    }
                };
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: 0,
                    length,
                };
                let payload =
                    crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                        .expect("declared byte or block geometry");
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            }],
            artifacts: Vec::new(),
        }
        .sealed();
        let mut mapping = CanonicalTensorMapping::new();
        mapping
            .map(
                CanonicalTensorName::new("blk.0.attn_q.weight").expect("canonical"),
                name,
            )
            .expect("one pair");
        crate::weights::load::test_support::mapping_body(
            source,
            crate::weights::ModelMappingInput::Explicit(mapping),
        )
        .resolved()
        .expect("resolves")
        .canonical_shape_digest()
        .expect("digests")
    };

    let reference = base(
        vec![512, 256],
        TensorDimensionOrder::InnermostFirst,
        SourceEncoding::gguf(
            QuantizationType::Q4K,
            3,
            tenta_model_formats::GgufByteOrder::Little,
        )
        .expect("declared GGUF source profile"),
        "blk.0.attn_q.weight",
    );

    // Invariant: the container's dimension order, given the same canonical shape.
    assert_eq!(
        reference,
        base(
            vec![256, 512],
            TensorDimensionOrder::OutermostFirst,
            SourceEncoding::gguf(
                QuantizationType::Q4K,
                3,
                tenta_model_formats::GgufByteOrder::Little
            )
            .expect("declared GGUF source profile"),
            "blk.0.attn_q.weight",
        )
    );
    // Invariant: the element encoding, across vocabularies as well as within one.
    assert_eq!(
        reference,
        base(
            vec![512, 256],
            TensorDimensionOrder::InnermostFirst,
            SourceEncoding::safetensors(crate::SafetensorsDtype::Bf16),
            "blk.0.attn_q.weight",
        )
    );
    // Invariant: what the container calls the tensor.
    assert_eq!(
        reference,
        base(
            vec![512, 256],
            TensorDimensionOrder::InnermostFirst,
            SourceEncoding::gguf(
                QuantizationType::Q4K,
                3,
                tenta_model_formats::GgufByteOrder::Little
            )
            .expect("declared GGUF source profile"),
            "layers.0.self_attn.q_proj.weight",
        )
    );
    // NOT invariant: the canonical shape itself. A transpose is a different model.
    assert_ne!(
        reference,
        base(
            vec![512, 256],
            TensorDimensionOrder::OutermostFirst,
            SourceEncoding::gguf(
                QuantizationType::Q4K,
                3,
                tenta_model_formats::GgufByteOrder::Little
            )
            .expect("declared GGUF source profile"),
            "blk.0.attn_q.weight",
        ),
        "reversing the *canonical* shape is a real change and must move the digest"
    );
}

#[test]
fn a_hugging_face_path_with_no_canonical_name_is_refused_rather_than_passed_through() {
    let scheme = CanonicalNameScheme::HuggingFaceModulePaths;
    assert_eq!(
        scheme
            .canonicalize("layers.3.mlp.down_proj.weight")
            .expect("known module")
            .as_str(),
        "blk.3.ffn_down.weight"
    );
    assert_eq!(
        scheme
            .canonicalize("model.layers.3.mlp.down_proj.weight")
            .expect("the `model.` prefix denotes the same weight")
            .as_str(),
        "blk.3.ffn_down.weight"
    );
    for unknown in [
        "layers.3.mlp.experts.0.w1.weight",
        "layers.3.self_attn.rotary_emb.inv_freq",
        "layers.x.mlp.down_proj.weight",
        "layers.03.mlp.down_proj.weight",
        "vision_tower.encoder.layers.0.attn.qkv.weight",
        "",
    ] {
        assert!(
            matches!(
                scheme.canonicalize(unknown),
                Err(ModelRuntimeRefusal::UnknownContainerTensorName { .. })
            ),
            "{unknown} has no canonical name in this build and must refuse, not pass through"
        );
    }
}

#[test]
fn two_container_names_that_canonicalise_alike_refuse_the_whole_mapping() {
    // `layers.0.mlp.down_proj.weight` and `model.layers.0.mlp.down_proj.weight` are one weight
    // spelled twice. A mapping that accepted both would bind one canonical name to two tensors.
    let source = PairSource {
        format: WeightArtifactFormat::Safetensors,
        hash: fixture_hash("fixture-artifact", b"collide").expect("hashes"),
        len: 1 << 30,
        metadata: crate::weights::ArtifactMetadata::new(),
        tensors: vec![
            {
                let name: String = "layers.0.mlp.down_proj.weight".into();
                let dimensions = vec![8];
                let order = TensorDimensionOrder::OutermostFirst;
                let encoding = SourceEncoding::safetensors(crate::SafetensorsDtype::Bf16);
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: 0,
                    length: 16,
                };
                let payload =
                    crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                        .expect("declared byte or block geometry");
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            },
            {
                let name: String = "model.layers.0.mlp.down_proj.weight".into();
                let dimensions = vec![8];
                let order = TensorDimensionOrder::OutermostFirst;
                let encoding = SourceEncoding::safetensors(crate::SafetensorsDtype::Bf16);
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: 16,
                    length: 16,
                };
                let payload =
                    crate::weights::SourcePayload::contiguous(&encoding, &dimensions, order, range)
                        .expect("declared byte or block geometry");
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            },
        ],
        artifacts: Vec::new(),
    }
    .sealed();
    let body = crate::weights::load::test_support::mapping_body(
        source,
        crate::weights::ModelMappingInput::Derive(CanonicalNameScheme::HuggingFaceModulePaths),
    );
    assert!(body.registry().is_some(), "builds");
    assert_eq!(
        body.step(crate::weights::ModelLoadStep::Derive),
        crate::weights::ModelLoadPhaseState::Entered
    );
    assert!(matches!(
        crate::weights::load::test_support::refusal(&body),
        Some(ModelRuntimeRefusal::TensorMappingMismatch { .. })
    ));
}

#[test]
fn safetensors_has_a_reader_and_the_two_formats_without_one_still_refuse() {
    assert!(WeightArtifactFormat::Gguf.has_reader());
    assert!(WeightArtifactFormat::Safetensors.has_reader());

    let sharded = WeightArtifactFormat::Sharded {
        format: tenta_quant::SemanticName::new("safetensors").expect("a legal name"),
        shards: 46,
    };
    assert!(!sharded.has_reader());
    assert!(matches!(
        sharded.require_reader(),
        Err(ModelRuntimeRefusal::NoReaderForFormat { .. })
    ));

    let vendor = WeightArtifactFormat::Vendor {
        vendor: tenta_quant::SemanticName::new("acme").expect("a legal name"),
        format: tenta_quant::SemanticName::new("blob").expect("a legal name"),
        version: 1,
    };
    assert!(!vendor.has_reader());
    assert!(matches!(
        vendor.require_reader(),
        Err(ModelRuntimeRefusal::NoReaderForFormat { .. })
    ));
}

#[test]
fn a_metadata_array_digest_follows_its_contents_and_not_only_its_length() {
    use tenta_model_formats::MetadataArray;

    let tokens = |pieces: &[&[u8]]| {
        MetadataArray::String(pieces.iter().map(|piece| (*piece).into()).collect())
    };
    let first = crate::weights::gguf_metadata_array_digest(
        &tokens(&[b"ab", b"cd"]),
        &mut crate::weights::GgufMetadataUsage::new(),
    )
    .expect("digests");
    let same = crate::weights::gguf_metadata_array_digest(
        &tokens(&[b"ab", b"cd"]),
        &mut crate::weights::GgufMetadataUsage::new(),
    )
    .expect("digests");
    let changed = crate::weights::gguf_metadata_array_digest(
        &tokens(&[b"ab", b"ce"]),
        &mut crate::weights::GgufMetadataUsage::new(),
    )
    .expect("digests");
    let regrouped = crate::weights::gguf_metadata_array_digest(
        &tokens(&[b"a", b"bcd"]),
        &mut crate::weights::GgufMetadataUsage::new(),
    )
    .expect("digests");
    let reordered = crate::weights::gguf_metadata_array_digest(
        &tokens(&[b"cd", b"ab"]),
        &mut crate::weights::GgufMetadataUsage::new(),
    )
    .expect("digests");

    assert_eq!(first, same);
    assert_ne!(
        first, changed,
        "two vocabularies of one length and different contents are two vocabularies"
    );
    assert_ne!(
        first, regrouped,
        "the piece boundaries are part of the vocabulary, not a formatting detail"
    );
    assert_ne!(first, reordered, "a token's index is its identity");

    // An empty array of one type is not an empty array of another.
    let empty_strings = crate::weights::gguf_metadata_array_digest(
        &MetadataArray::String(vec![]),
        &mut crate::weights::GgufMetadataUsage::new(),
    )
    .expect("digests");
    let empty_ints = crate::weights::gguf_metadata_array_digest(
        &MetadataArray::Int32(vec![]),
        &mut crate::weights::GgufMetadataUsage::new(),
    )
    .expect("digests");
    assert_ne!(empty_strings, empty_ints);
}

#[test]
fn a_digest_taken_under_the_old_rule_refuses_rather_than_compares_unequal() {
    // Three digest rules changed in TF-P02-023: the canonical weight shape, the artifact registry,
    // and the bundle body and fingerprint that derive from them. Each moved its domain version with
    // it, so a value recorded before the change cannot be mistaken for a value of the same kind.
    // The alternative — same domain, different pre-image — would have answered `false`, which reads
    // as "a different model" and is a lie about what happened.
    let (gguf, _) = container_pair();
    let body = crate::weights::load::test_support::mapping_body(
        gguf,
        crate::weights::ModelMappingInput::Derive(CanonicalNameScheme::GgufBlockNames),
    );
    let registry = body.registry().expect("builds");
    let resolved = body.resolved().expect("derives and resolves");

    let current = resolved.canonical_shape_digest().expect("digests");
    assert_eq!(current.domain().name(), "model-canonical-weight-shape");
    assert_eq!(current.domain().version(), 2);

    // A value someone recorded under the v1 rule, with whatever bytes it had.
    let recorded = ContentHash::new(
        SchemaId::new("model-canonical-weight-shape", 1).expect("canonical"),
        *current.digest(),
    );
    assert!(
        current.try_equals(&recorded).is_err(),
        "a v1 shape digest asked a different question and must refuse, not answer"
    );

    assert_eq!(registry.digest().expect("digests").domain().version(), 4);
    // The bundle body and fingerprint moved again, to version 3, with the ADR-0012 amendment of
    // 2026-10-07: the tokenizer component writes its BOS as an optional value.
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let fingerprint = fixture.manifest.fingerprint().expect("fingerprints");
    assert_eq!(fingerprint.hash().domain().version(), 3);
    let body = canonical_hash(&fixture.manifest).expect("hashes");
    assert_eq!(body.domain().name(), "model-bundle-manifest");
    assert_eq!(body.domain().version(), 3);
    let recorded = ContentHash::new(
        SchemaId::new("model-bundle-manifest", 2).expect("canonical"),
        *body.digest(),
    );
    assert!(
        body.try_equals(&recorded).is_err(),
        "a version-2 bundle digest was taken over other bytes and must refuse, not answer"
    );
}

/// **A tokenizer that declares no BOS carries none into the bundle** (the ADR-0012 amendment of
/// 2026-10-07): the component reads `None`, and its bundle differs from one that declares a BOS —
/// including one that declares the end token as its BOS, which the alias this replaced wrote.
///
/// **Mutation.** Encode an absent BOS as the end token, or drop it from the encoding: two of the
/// three bundles hash alike.
#[test]
fn a_tokenizer_without_a_bos_carries_none_into_the_bundle() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let component = fixture.manifest.tokenizer.component().clone();
    let mut declared = BundleFixture::tokenizer_contract();
    declared.add_bos = false;
    declared.chat_template = "{{ messages }}".to_owned();
    let mut none = declared.clone();
    none.special_tokens.bos = None;
    let mut aliased = declared.clone();
    aliased.special_tokens.bos = Some(aliased.special_tokens.eos);
    let body_of = |contract: &tenta_tokenizer::TokenizerContract| {
        let mut manifest = fixture.manifest.clone();
        manifest.tokenizer =
            crate::components_meta::TokenizerComponentContract::of(component.clone(), contract)
                .expect("a component");
        assert_eq!(
            manifest.tokenizer.special_tokens().bos,
            contract.special_tokens.bos
        );
        *canonical_hash(&manifest).expect("hashes").digest()
    };
    let (declared, none, aliased) = (body_of(&declared), body_of(&none), body_of(&aliased));
    assert_ne!(none, declared, "no BOS and BOS 1");
    assert_ne!(none, aliased, "no BOS and the end token as BOS");
    assert_ne!(declared, aliased);
}

/// **An envelope carrying a body hash of the old bundle rule is refused by name before it is
/// rehashed** (ADR-0012 amendment of 2026-10-07; TF-P02-077 second review, LOW 4): the envelope a
/// bundle was signed with before the optional BOS carries a `model-bundle-manifest/2` hash, and
/// `verify` answers `BundleSchemaVersionMismatch { expected: 3, found: 2 }` — the version check's
/// own refusal, not the rehash's domain mismatch that would refuse it as well. A version-3
/// envelope of the same body verifies, and so does one whose tokenizer declares no BOS, which reads
/// back `None`.
///
/// **Mutation.** Drop the envelope's domain-version check: the refusal becomes the rehash's
/// `HashDomainMismatch` and this fails.
#[test]
fn an_envelope_of_the_old_bundle_rule_is_refused_by_its_version() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let genuine = fixture.envelope().expect("the fixture signs");
    assert_eq!(genuine.body_hash().domain().version(), 3);
    genuine
        .verify(&fixture.policy, &fixture.verifier)
        .expect("a version-3 envelope verifies");
    let old = genuine.with_body_hash(ContentHash::new(
        SchemaId::new("model-bundle-manifest", 2).expect("canonical"),
        *genuine.body_hash().digest(),
    ));
    assert_eq!(
        old.verify(&fixture.policy, &fixture.verifier).err(),
        Some(ModelRuntimeRefusal::BundleSchemaVersionMismatch {
            expected: 3,
            found: 2
        })
    );
    let mut manifest = fixture.manifest.clone();
    let mut contract = BundleFixture::tokenizer_contract();
    contract.add_bos = false;
    contract.chat_template = "{{ messages }}".to_owned();
    contract.special_tokens.bos = None;
    manifest.tokenizer = crate::components_meta::TokenizerComponentContract::of(
        fixture.manifest.tokenizer.component().clone(),
        &contract,
    )
    .expect("a component");
    let no_bos = fixture.envelope_of(&manifest).expect("signed");
    no_bos
        .verify(&fixture.policy, &fixture.verifier)
        .expect("a bundle without a BOS verifies");
    assert_eq!(no_bos.manifest().tokenizer.special_tokens().bos, None);
}

// ---- the artifact set and the counting source ------------------------------------------------------

#[test]
fn the_registry_digest_moves_with_the_container_and_the_shape_digest_does_not() {
    let mapping = {
        let mut mapping = CanonicalTensorMapping::new();
        mapping
            .map(
                CanonicalTensorName::new("token_embd.weight").expect("canonical"),
                "token_embd.weight",
            )
            .expect("one pair");
        mapping
    };
    let first =
        CountingWeightSource::gguf(fixture_hash("fixture-artifact", b"one").expect("hashes"))
            .expect("the source builds");
    let second =
        CountingWeightSource::gguf(fixture_hash("fixture-artifact", b"two").expect("hashes"))
            .expect("the source builds");

    let first = crate::weights::load::test_support::mapping_body(
        first,
        crate::weights::ModelMappingInput::Explicit(mapping.clone()),
    );
    let second = crate::weights::load::test_support::mapping_body(
        second,
        crate::weights::ModelMappingInput::Explicit(mapping),
    );
    assert_ne!(
        first.registry().expect("builds").digest().expect("digests"),
        second
            .registry()
            .expect("builds")
            .digest()
            .expect("digests"),
        "two artifacts with different bytes are different artifacts"
    );
    assert_eq!(
        first
            .resolved()
            .expect("resolves")
            .canonical_shape_digest()
            .expect("digests"),
        second
            .resolved()
            .expect("resolves")
            .canonical_shape_digest()
            .expect("digests"),
        "and they carry the same canonical weights, which is what a bundle's identity is about"
    );
    assert!(first.source().reads() > 0, "the source was actually read");
}

#[test]
fn an_artifact_set_refuses_two_artifacts_for_one_component() {
    let mut set = ComponentArtifactSet::new();
    let artifact = ResolvedComponentArtifact::new(
        component("only-once"),
        fixture_hash("fixture-artifact", b"once").expect("hashes"),
        1,
        WeightArtifactFormat::Gguf,
    );
    set.offer(artifact.clone()).expect("the first is accepted");
    assert!(matches!(
        set.offer(artifact),
        Err(ModelRuntimeRefusal::DuplicateComponent { .. })
    ));
}

#[test]
fn the_isolated_converter_names_its_program_and_refuses_a_missing_one() {
    // The program is named by the caller, so there is no search path a dropped binary could win.
    let converter = IsolatedConverter::at(std::path::PathBuf::from(
        "/nonexistent/tenta-checkpoint-converter",
    ));
    assert_eq!(
        converter.program(),
        std::path::Path::new("/nonexistent/tenta-checkpoint-converter")
    );
    assert!(matches!(
        converter.convert(
            std::path::Path::new("/nonexistent/model.pkl"),
            &default_conversion_allowlist(),
        ),
        Err(ModelRuntimeRefusal::ConverterProcessFailed { .. })
    ));
}

#[test]
fn the_canonical_writer_represents_optionals_and_order_explicitly() {
    let domain = SchemaId::new("optionality-probe", 1).expect("canonical");
    let hash_of = |apply: &dyn Fn(&mut CanonicalWriter)| {
        let mut writer = CanonicalWriter::new();
        apply(&mut writer);
        writer.hash(domain.clone()).expect("hashes")
    };

    // `None` and a zero-valued `Some` are different values.
    let none = hash_of(&|writer| writer.optional(None::<&u32>, |writer, value| writer.u32(*value)));
    let some_zero = hash_of(&|writer| writer.optional(Some(&0_u32), |w, v| w.u32(*v)));
    assert_ne!(none.digest(), some_zero.digest());

    // A sequence keeps its order; a text set does not, and deduplicates.
    let forward = hash_of(&|writer| writer.sequence(&[1_u32, 2], |w, v| w.u32(*v)));
    let backward = hash_of(&|writer| writer.sequence(&[2_u32, 1], |w, v| w.u32(*v)));
    assert_ne!(forward.digest(), backward.digest());

    let sorted = hash_of(&|writer| {
        writer.sorted_texts(&[String::from("b"), String::from("a"), String::from("b")]);
    });
    let other_order = hash_of(&|writer| {
        writer.sorted_texts(&[String::from("a"), String::from("b")]);
    });
    assert_eq!(sorted.digest(), other_order.digest());

    // Floats hash by their bits, so two numbers that print alike and are not alike differ.
    let positive = hash_of(&|writer| writer.float(0.0));
    let negative = hash_of(&|writer| writer.float(-0.0));
    assert_ne!(positive.digest(), negative.digest());

    // And a boolean is a value rather than a presence.
    let yes = hash_of(&|writer| writer.flag(true));
    let no = hash_of(&|writer| writer.flag(false));
    assert_ne!(yes.digest(), no.digest());
}

#[test]
fn a_canonical_hash_is_the_same_through_both_entry_points() {
    let body = LeftBody { value: 42 };
    assert_eq!(
        canonical_hash(&body).expect("hashes"),
        CanonicalBody::of(body.clone()).hash().expect("hashes"),
        "one rule, one implementation, two entry points"
    );
}

#[test]
fn every_built_in_role_has_a_rule_in_every_schema_version() {
    // The cardinality table and the role list are two places that have to agree. This walks the
    // list rather than remembering it: a role added to `AuxiliaryModelRole` without a rule in
    // `RoleRegistry::rule` fails here rather than at the first bundle that names it.
    for version in [crate::role::BundleSchemaVersion::V1] {
        let registry = RoleRegistry::for_schema(version);
        for role in AuxiliaryModelRole::BUILT_IN {
            assert!(
                registry.rule(role).is_ok(),
                "schema {version:?} has no rule for the built-in role {role}"
            );
        }
        // And `Custom` is the one arm with no built-in rule, which is what makes it an extension
        // point rather than a hole.
        assert!(
            registry
                .rule(&AuxiliaryModelRole::Custom(AuxiliaryRoleId::new(
                    SemanticName::new("unregistered").expect("canonical"),
                    1
                )))
                .is_err()
        );
    }
    assert_eq!(AuxiliaryModelRole::BUILT_IN.len(), 8);
    // The spellings are distinct, so two roles cannot be one value in a digest.
    let spellings: BTreeSet<&str> = AuxiliaryModelRole::BUILT_IN
        .iter()
        .map(AuxiliaryModelRole::as_str)
        .collect();
    assert_eq!(spellings.len(), AuxiliaryModelRole::BUILT_IN.len());
}

#[test]
fn a_new_fingerprint_does_not_cover_a_cache_taken_under_the_old_one() {
    // "A change ... invalidates dependent caches/artifacts" is this: an artifact compiled against one
    // fingerprint is not covered by the next one, and the question is asked of the fingerprint
    // rather than answered by `==` at each call site.
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let before = fixture.manifest.fingerprint().expect("fingerprints");
    let mut after_manifest = fixture.manifest.clone();
    after_manifest.tokenizer = after_manifest.tokenizer.with_vocabulary_size(48_000);
    let after = after_manifest.fingerprint().expect("fingerprints");

    assert_eq!(before.still_covers(&before), Ok(true));
    assert_eq!(
        before.still_covers(&after),
        Ok(false),
        "a cache entry taken under the old fingerprint must not be reused under the new one"
    );

    // A weight-format swap is the case where the entry stays valid, and the bindings say so by
    // carrying the same canonical weights.
    let gguf = fixture
        .manifest
        .compatibility
        .weight_bindings
        .first()
        .expect("the fixture declares one binding")
        .clone();
    let safetensors = WeightArtifactBinding::new(
        BundleFixture::target_id().expect("fixture identity"),
        WeightArtifactFormat::Safetensors,
        fixture_hash("fixture-artifact", b"target-safetensors").expect("hashes"),
        gguf.canonical_shape_digest().clone(),
        gguf.physical_encoding_digest().clone(),
    );
    assert_eq!(gguf.carries_the_same_weights(&safetensors), Ok(true));
    assert_eq!(
        gguf.carries_the_same_element_encodings(&safetensors),
        Ok(true)
    );

    let reshaped = WeightArtifactBinding::new(
        BundleFixture::target_id().expect("fixture identity"),
        WeightArtifactFormat::Safetensors,
        fixture_hash("fixture-artifact", b"target-safetensors").expect("hashes"),
        fixture_hash("fixture-canonical-shape", b"different-shapes").expect("hashes"),
        gguf.physical_encoding_digest().clone(),
    );
    assert_eq!(gguf.carries_the_same_weights(&reshaped), Ok(false));

    // And the other axis on its own: one model, re-quantized. The weights are the same weights at
    // the same shapes, and they are not the same numbers, and the binding says both.
    let requantized = WeightArtifactBinding::new(
        BundleFixture::target_id().expect("fixture identity"),
        WeightArtifactFormat::Gguf,
        fixture_hash("fixture-artifact", b"target-q8").expect("hashes"),
        gguf.canonical_shape_digest().clone(),
        fixture_hash("fixture-physical-encoding", b"target-q8-0").expect("hashes"),
    );
    assert_eq!(gguf.carries_the_same_weights(&requantized), Ok(true));
    assert_eq!(
        gguf.carries_the_same_element_encodings(&requantized),
        Ok(false),
        "a re-quantization is not invisible; it moves the encoding digest and only that one"
    );
}

#[test]
fn a_resident_model_carries_the_cold_start_it_was_materialised_with() {
    let device = DeviceId::new(1).expect("one is not zero");
    let tenant = TenantId::new(1).expect("one is not zero");
    let mut ledger = ResidencyLedger::new();
    ledger.declare_budget(device, tenant, 1_000);
    let key = resident_key("model-one");
    let reservation = ledger
        .reserve(key.clone(), device, tenant, 100)
        .expect("a hundred fits");

    let mut timer = ColdStartTimer::new();
    timer.record(ColdStartPhase::WeightLoad, Duration::from_millis(300));
    timer.record(ColdStartPhase::PlanCompilation, Duration::from_millis(80));
    timer.record(ColdStartPhase::Warmup, Duration::from_millis(20));
    let report = timer.finish().expect("all three phases are recorded");
    ledger
        .materialize(reservation, 3, false, report)
        .expect("materialises");

    let resident = ledger
        .residents()
        .find(|resident| resident.key() == &key)
        .expect("the model is resident");
    // The three phases are readable separately, which is the point of reporting them separately.
    assert_eq!(
        resident.cold_start().phase(ColdStartPhase::WeightLoad),
        Duration::from_millis(300)
    );
    assert_eq!(
        resident.cold_start().phase(ColdStartPhase::PlanCompilation),
        Duration::from_millis(80)
    );
    assert_eq!(
        resident.cold_start().phase(ColdStartPhase::Warmup),
        Duration::from_millis(20)
    );
    assert_eq!(
        resident.cold_start().total(),
        Ok(Duration::from_millis(400))
    );
    assert_eq!(resident.priority(), 3);
    assert!(!resident.is_pinned());
    assert_eq!(resident.bytes(), 100);
    assert!(resident.last_used() > 0);
}

/// The fingerprint is a *second* enumeration of the manifest's fields, and the finding it answers
/// is that nothing bound the two: `self.component_dag` could be deleted from `fingerprint` and the
/// whole suite stayed green, which means two bundles wired differently would have shared one
/// fingerprint and one cache key.
///
/// It cannot be generated from the body encoding, because the two walks genuinely differ — the body
/// hash covers the bytes that carry the bundle and the fingerprint covers what the bundle is. So it
/// is bound instead, in both directions, by reading this crate's own source:
///
/// - every field declared on the struct is either named in `fingerprint` or listed in
///   [`FINGERPRINT_EXCLUDED_FIELDS`];
/// - every name on that list is a field that exists and that `fingerprint` really does not name, so
///   the list cannot silently grow to cover a field that is in fact hashed, or name a field that
///   was renamed away.
#[test]
fn bundle_fingerprint_enumerates_every_manifest_field() {
    let fields = declared_manifest_fields();
    let fingerprint = manifest_fingerprint_body();
    for field in &fields {
        let named = fingerprint.contains(&format!("self.{field}"));
        let excluded = crate::manifest::FINGERPRINT_EXCLUDED_FIELDS.contains(&field.as_str());
        assert!(
            named != excluded,
            "`{field}` is declared on ModelBundleManifest and is {} in its semantic fingerprint \
             and {} in FINGERPRINT_EXCLUDED_FIELDS; a field is one or the other, and a field that \
             is neither is a field two different bundles can share a fingerprint for",
            if named { "named" } else { "not named" },
            if excluded { "listed" } else { "not listed" }
        );
    }
    for excluded in crate::manifest::FINGERPRINT_EXCLUDED_FIELDS {
        assert!(
            fields.iter().any(|field| field == excluded),
            "`{excluded}` is excluded from the fingerprint and is not a field of the manifest"
        );
    }
}

// ---- the tokenizer the bundle was signed over, against the tokenizer on disk ------------------

/// Chapter 19: the loader "verifies the target hash and version, **vocab and special tokens,
/// tokenizer normalization**, input/output dimensions ...". Before this test the method that does it,
/// `TokenizerComponentContract::agrees_with`, had no caller anywhere, so a bundle whose signed
/// tokenizer contract disagreed with its own artifact activated cleanly.
///
/// Each half is exercised separately and each answers with its own `ComponentCheck`, because a
/// refusal that only said "the tokenizer is wrong" would not tell a deployment which fact moved.
#[test]
fn bundle_refuses_a_tokenizer_that_disagrees_with_its_artifact() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let tokenizer = BundleFixture::tokenizer_id().expect("fixture identity");

    // One: the vocabulary. The signed body claims 48_000 tokens over an artifact that has 32_000,
    // which is the shape that silently mistranslates every id past the end of the smaller table.
    let mut manifest = fixture.manifest.clone();
    manifest.tokenizer = manifest.tokenizer.with_vocabulary_size(48_000);
    assert_eq!(
        fixture.activate_manifest(&manifest, ServingMode::SingleTenant),
        Err(ModelRuntimeRefusal::ComponentContractViolated {
            component: tokenizer.to_string(),
            check: ComponentCheck::VocabularySize,
        })
    );

    // Two: the special tokens. Same artifact, a body that claims a different end-of-sequence id —
    // a generation that never stops, or stops on a byte of ordinary text.
    let mut read = BundleFixture::tokenizer_contract();
    read.special_tokens.eos = 11;
    assert_eq!(
        fixture.activate_manifest_reading(&fixture.manifest, ServingMode::SingleTenant, &read),
        Err(ModelRuntimeRefusal::ComponentContractViolated {
            component: tokenizer.to_string(),
            check: ComponentCheck::SpecialTokens,
        })
    );

    // Three: the normalization. The pre-tokenizer on disk is not the one the body was signed over,
    // so the same prompt segments differently.
    let mut read = BundleFixture::tokenizer_contract();
    read.pre_tokenizer = String::from("llama3");
    assert_eq!(
        fixture.activate_manifest_reading(&fixture.manifest, ServingMode::SingleTenant, &read),
        Err(ModelRuntimeRefusal::ComponentContractViolated {
            component: tokenizer.to_string(),
            check: ComponentCheck::TokenizerNormalization,
        })
    );

    // Four: the chat template, which is part of the tokenizer's identity and therefore of the
    // bundle's — chapter 19 puts bundle version, tokenizer, processor and prompt in one identity.
    let mut read = BundleFixture::tokenizer_contract();
    read.chat_template_sha256 = [9_u8; 32];
    assert_eq!(
        fixture.activate_manifest_reading(&fixture.manifest, ServingMode::SingleTenant, &read),
        Err(ModelRuntimeRefusal::ComponentContractViolated {
            component: tokenizer.to_string(),
            check: ComponentCheck::ChatTemplate,
        })
    );

    // And the control: the same manifest against the artifact it was signed over activates, so the
    // four refusals are about the disagreement and not about the check being unsatisfiable.
    assert!(
        fixture.activate(ServingMode::SingleTenant).is_ok(),
        "the tokenizer that the body was built from must still activate"
    );
}

/// Fail-closed, and in the direction that matters: a store that resolved the tokenizer's artifact
/// without reading the tokenizer out of it leaves the loader nothing to compare against. "Could not
/// check" is a refusal, not a pass — otherwise every caller that forgot to read the file would get
/// exactly the behaviour this card had before.
#[test]
fn bundle_refuses_a_tokenizer_artifact_whose_facts_were_never_read() {
    let fixture = BundleFixture::valid().expect("the fixture builds");
    let manifest = &fixture.manifest;
    let envelope = fixture.envelope_of(manifest).expect("the fixture signs");

    let mut artifacts = ComponentArtifactSet::new();
    for component in [
        &manifest.target,
        manifest.auxiliaries[0].component(),
        manifest.tokenizer.component(),
        manifest.processors[0].component(),
    ] {
        // Every artifact offered through the plain constructor: hash, version, format and nothing
        // read out of the file.
        artifacts
            .offer(ResolvedComponentArtifact::new(
                component.id().clone(),
                component.artifact_hash().clone(),
                component.artifact_version(),
                component.format().clone(),
            ))
            .expect("each identity is offered once");
    }

    assert_eq!(
        fixture.loader().activate(
            &envelope,
            &artifacts,
            &fixture.verifier,
            ServingMode::SingleTenant
        ),
        Err(ModelRuntimeRefusal::ComponentContractViolated {
            component: BundleFixture::tokenizer_id()
                .expect("fixture identity")
                .to_string(),
            check: ComponentCheck::TokenizerFactsUnread,
        })
    );
}

#[test]
fn signed_normalization_represents_gemma_absence_without_relaxing_other_models() {
    let gemma = crate::components_meta::TokenizerNormalization::declared("gemma4", "").unwrap();
    assert_eq!(gemma.model(), "gemma4");
    assert_eq!(gemma.pre_tokenizer(), "");
    for model in ["", "gemma", "gemma4 ", "llama", "gpt2"] {
        assert!(crate::components_meta::TokenizerNormalization::declared(model, "").is_err());
    }
    let explicit =
        crate::components_meta::TokenizerNormalization::declared("gemma4", "other").unwrap();
    let mut absent_writer = tenta_security::CanonicalWriter::new();
    gemma.encode(&mut absent_writer);
    let mut declared_writer = tenta_security::CanonicalWriter::new();
    explicit.encode(&mut declared_writer);
    let domain = SchemaId::new("gemma-normalization", 1).unwrap();
    assert_ne!(
        absent_writer.hash(domain.clone()).unwrap(),
        declared_writer.hash(domain).unwrap()
    );
}
