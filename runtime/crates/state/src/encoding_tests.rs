// =============================================================================
// File: encoding_tests.rs
// Description: TF-P02-013's acceptance criteria as tests, plus the structural checks that read this
//              crate's own source.
// Example: cargo test -p tenta-state --features fixture encoding
// =============================================================================

use crate::canonical::CanonicalWriter;
use crate::encoding::error_contract::{
    ErrorBudget, ErrorUnit, StateErrorContract, StateErrorContractId,
};
use crate::encoding::instance::{
    DerivableCalibrationResult, StateCalibrationMode, StateEncodingInstance,
    StateEncodingInstanceId,
};
use crate::encoding::lineage::NumericalLineage;
use crate::encoding::manifest::{
    EncodedObjectRef, StateBlockObjectSet, StateEncodingInstanceManifest, StateObjectDependency,
    StateObjectKind,
};
use crate::encoding::map::{EncodingSpan, EncodingSpanKey, ResolvedStateEncodingMap};
use crate::encoding::policy::{
    PolicyRule, PolicyTarget, StateEncodingPolicy, StateEncodingPolicyId, StateEncodingSelector,
    StateSelectorContext, TieBreak,
};
use crate::encoding::profile::{
    OutlierSidecarKind, PositionalStage, ProfileField, StateEncodingProfile,
    StateEncodingProfileRef,
};
use crate::encoding::registry::StateEncodingProfileRegistry;
use crate::encoding::resident;
use crate::encoding::schema::{
    CodeKind, SelectorKind, StateEncodingSchema, StateEncodingSchemaRef,
};
use crate::encoding::transition::{
    AdmissionToken, ExactBackingEvidence, NumericalRepresentationTransition,
    NumericalRepresentationTransitionId, ProvisionalStateRefSet, StateRepresentationRequirement,
};
use crate::error::StateRefusal;
use crate::identity::{SecurityScopeId, StateId, StateRange};
use crate::kind::StateKind;
use crate::representation::StateLayout;
use crate::runtime::{StateCreation, StateRuntime};
use crate::tests::code_only;
use crate::transcode::{
    ResolvedTranscodeExactness, StateEncodingNode, StateTranscodeEdge, StateTranscodeGraph,
    TranscodeEdgeKind,
};
use crate::window::{ContextWindowPolicy, LayerWindowPolicies};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use tenta_core_types::{ContentHash, MemorySpaceId, RequestId, SchemaId, StateVersion, TenantId};
use tenta_core_types::{StepCommitAnchor, StepDurabilityClass};
use tenta_device::state::{
    KernelCapabilityId, QualityConformanceProfileId, StateEncodingPhase,
    StateEncodingProfilePattern, StateLayoutClass, StateTierKind,
};
use tenta_quant::{
    NumericRegistry, QuantSpecDraft, RegisteredSemanticId, RoundingMode, SaturationMode,
    SemanticName, SemanticNamespace, SemanticVersion, ZeroPointMode,
};

// ---- fixtures ------------------------------------------------------------------------------------

fn hash(label: &str) -> ContentHash {
    let mut writer = CanonicalWriter::new();
    writer.text(label);
    match writer.hash(SchemaId::new("state-encoding-test", 1).expect("a schema")) {
        Ok(hash) => hash,
        Err(_) => panic!("the test's own schema name stopped being one"),
    }
}

fn schema_ref(name: &str, version: u32, body: &str) -> StateEncodingSchemaRef {
    StateEncodingSchemaRef::new(name, version, hash(body)).expect("a schema reference")
}

fn schema() -> StateEncodingSchema {
    StateEncodingSchema::new(
        schema_ref("kv-block", 1, "kv-block-body"),
        vec![
            CodeKind::IeeeFloat,
            CodeKind::Integer,
            CodeKind::Microscaled,
            CodeKind::Registered,
        ],
        SelectorKind::ALL.to_vec(),
        hash("parameter-schema"),
        hash("instance-manifest-schema"),
    )
    .expect("a schema")
}

/// The registry every profile in these tests resolves its storage alias through.
fn numeric_registry() -> NumericRegistry {
    NumericRegistry::with_standard_formats().expect("a registry")
}

/// The alias a profile names its storage format by. Aliases, not loose descriptors: the registry is
/// where a format declares which roles it has, and a descriptor carries no role at all.
fn storage_alias(registry: &NumericRegistry, name: &str) -> RegisteredSemanticId {
    tenta_quant::standard_alias(registry, name).expect("a standard alias")
}

fn quality() -> QualityConformanceProfileId {
    QualityConformanceProfileId::new("tentaforge-correctness", 1).expect("a quality profile")
}

fn contract(id: u64, step: u64, limit: u64, quality_profile: bool) -> StateErrorContract {
    StateErrorContract::opening(
        StateErrorContractId::new(id).expect("an id"),
        ErrorBudget::new(ErrorUnit::RelativeError, step),
        ErrorBudget::new(ErrorUnit::RelativeError, limit),
        if quality_profile {
            Some(quality())
        } else {
            None
        },
    )
    .expect("a contract")
}

/// A profile whose declared body hash is the hash of its body.
fn profile(
    name: &str,
    version: u32,
    schema: &StateEncodingSchema,
    algorithm: Option<RegisteredSemanticId>,
    error_contract: Option<StateErrorContract>,
) -> StateEncodingProfile {
    // The body hash cannot be known before the body exists, so the profile is built once with a
    // placeholder, its body digested, and built again with the real hash. That is what a producer
    // does too — and `admit_body_hash` is what catches one that does not.
    let placeholder = StateEncodingProfileRef::new(
        name,
        version,
        hash("placeholder"),
        schema.reference().clone(),
    )
    .expect("a reference");
    let registry = numeric_registry();
    let draft = StateEncodingProfile::new(
        placeholder,
        schema,
        storage_alias(&registry, "int8"),
        &registry,
        algorithm.clone(),
        hash("parameters"),
        PositionalStage::AfterPositional,
        None,
        vec![OutlierSidecarKind::Scales],
        StateCalibrationMode::Static,
        error_contract.clone(),
        tenta_memory::StateBackingRule::Recompute {
            descriptor: hash("recompute"),
            deterministic: true,
        },
    )
    .expect("a draft");
    let body = draft.body_digest().expect("a body digest");
    let reference = StateEncodingProfileRef::new(name, version, body, schema.reference().clone())
        .expect("a reference");
    StateEncodingProfile::new(
        reference,
        schema,
        storage_alias(&registry, "int8"),
        &registry,
        algorithm,
        hash("parameters"),
        PositionalStage::AfterPositional,
        None,
        vec![OutlierSidecarKind::Scales],
        StateCalibrationMode::Static,
        error_contract,
        tenta_memory::StateBackingRule::Recompute {
            descriptor: hash("recompute"),
            deterministic: true,
        },
    )
    .expect("a profile")
}

fn instance(profile: &StateEncodingProfile, parameters: &str) -> StateEncodingInstance {
    StateEncodingInstance::resolve(
        profile.reference().clone(),
        hash(parameters),
        StateCalibrationMode::Derivable(DerivableCalibrationResult::new(
            hash("committed-input"),
            profile.reference().version(),
            hash("algorithm"),
        )),
        profile.error_contract().cloned(),
    )
    .expect("an instance")
}

fn layout() -> StateLayout {
    StateLayout::new(StateLayoutClass::Paged, 16).expect("a layout")
}

fn node(name: &str, version: u32, phase: StateEncodingPhase) -> StateEncodingNode {
    StateEncodingNode::new(
        StateEncodingProfilePattern::new(name, version).expect("a pattern"),
        phase,
        layout(),
    )
}

fn kernel() -> KernelCapabilityId {
    KernelCapabilityId::new("state-transcode", 1).expect("a kernel capability")
}

fn runtime() -> Arc<StateRuntime> {
    Arc::new(StateRuntime::new(Arc::new(
        crate::publisher::InMemoryVersionStore::new(),
    )))
}

fn creation() -> StateCreation {
    StateCreation {
        tenant: TenantId::new(7).expect("a tenant"),
        security_scope: SecurityScopeId::new(11).expect("a scope"),
        model: crate::identity::ModelVersionId::new(5).expect("a model"),
        request: RequestId::new(3).expect("a request"),
        kind: StateKind::KvCache,
        window: LayerWindowPolicies::uniform(ContextWindowPolicy::Full, 2).expect("a window"),
    }
}

/// A file with its comments removed.
///
/// The structural checks below are about what the *code* says. A doc comment that explains why a
/// name is absent would otherwise fail the test that checks the name is absent, which would make
/// the rule unexplainable in the file that keeps it.

#[test]
fn tf32_is_not_a_state_storage_format() {
    // Chapter 8: "TF32 is exclusively a `ComputeType`/multiply-accumulate mode; it is not a legal
    // state storage format." The rule lives in the registry as a declared role, and it only reaches
    // the state path because a profile names its storage by alias and resolves it — a loose
    // descriptor carries no role and could not be refused by anything.
    let registry = numeric_registry();
    let schema = schema();
    let reference = StateEncodingProfileRef::new(
        "kv-tf32",
        1,
        hash("placeholder"),
        schema.reference().clone(),
    )
    .expect("a reference");
    let tf32 = storage_alias(&registry, "tf32");

    let refusal = StateEncodingProfile::new(
        reference,
        &schema,
        tf32.clone(),
        &registry,
        None,
        hash("parameters"),
        PositionalStage::AfterPositional,
        None,
        Vec::new(),
        StateCalibrationMode::Static,
        None,
        tenta_memory::StateBackingRule::Recompute {
            descriptor: hash("recompute"),
            deterministic: true,
        },
    )
    .expect_err("tf32 was admitted as state storage");
    match refusal {
        StateRefusal::Numeric(error) => assert_eq!(
            *error,
            tenta_quant::NumericError::RoleNotDeclared {
                id: Box::new(tf32),
                role: tenta_quant::NumericRole::Storage
            }
        ),
        other => panic!("tf32 was refused for the wrong reason: {other:?}"),
    }

    // And a format that does declare the storage role is admitted, so the refusal is about the
    // role rather than about resolving an alias at all.
    let admitted = profile("kv-int8", 1, &schema, None, None);
    assert_eq!(admitted.storage_alias(), &storage_alias(&registry, "int8"));
}

#[test]
fn a_microscaled_profile_is_not_legal_by_default() {
    // Chapter 8: microscaled state carries no default quality promise. It is legal for a specific
    // component, workload, kernel and device only if the device's `StateEncodingCapabilities` and a
    // conformance profile confirm the declared error contract. A profile that was legal the moment
    // its schema admitted the code was the silent fallback the chapter forbids.
    let registry = numeric_registry();
    let schema = schema();
    let build = |name: &str, alias: &str, contract: Option<StateErrorContract>| {
        let placeholder =
            StateEncodingProfileRef::new(name, 1, hash("placeholder"), schema.reference().clone())
                .expect("a reference");
        let make = |reference: StateEncodingProfileRef| {
            StateEncodingProfile::new(
                reference,
                &schema,
                storage_alias(&registry, alias),
                &registry,
                None,
                hash("parameters"),
                PositionalStage::AfterPositional,
                None,
                Vec::new(),
                StateCalibrationMode::Static,
                contract.clone(),
                tenta_memory::StateBackingRule::Recompute {
                    descriptor: hash("recompute"),
                    deterministic: true,
                },
            )
            .expect("a profile")
        };
        let draft = make(placeholder);
        let body = draft.body_digest().expect("a body digest");
        make(
            StateEncodingProfileRef::new(name, 1, body, schema.reference().clone())
                .expect("a reference"),
        )
    };

    let pattern = |name: &str| {
        tenta_device::state::StateEncodingProfilePattern::new(name, 1).expect("a pattern")
    };
    let declaring = |profiles: Vec<&str>, conformance: Vec<QualityConformanceProfileId>| {
        tenta_device::state::StateEncodingCapabilities {
            supported_profiles: profiles.into_iter().map(pattern).collect(),
            numerical_profiles: conformance,
            ..tenta_device::state::StateEncodingCapabilities::none()
        }
    };

    // The profiles a device may admit are the ones this process registered. The device's allowlist
    // is a list of `(name, version)` patterns and cannot name a body, so the registry is the other
    // half of the comparison the card's invariant requires.
    let nvfp4 = build("kv-nvfp4", "nvfp4", Some(contract(11, 100, 1_000, true)));
    let promiseless = build("kv-mxfp4", "mxfp4", None);
    let unmeasured = build("kv-nvfp4", "nvfp4", Some(contract(12, 100, 1_000, false)));
    let exact = build("kv-fp16", "fp16", None);
    let mut profiles = StateEncodingProfileRegistry::new();
    profiles
        .register_schema(schema.clone())
        .expect("registered");
    for profile in [&nvfp4, &promiseless, &exact] {
        profiles
            .register_profile(profile.clone(), &registry)
            .expect("registered");
    }

    // A device that does not declare the profile at all.
    assert!(matches!(
        nvfp4.admit_on_device(&declaring(Vec::new(), vec![quality()]), &profiles),
        Err(StateRefusal::ProfileNotDeclaredByDevice { .. })
    ));

    // Declared, but the profile promises nothing.
    assert!(matches!(
        promiseless.admit_on_device(&declaring(vec!["kv-mxfp4"], vec![quality()]), &profiles),
        Err(StateRefusal::MicroscaledWithoutErrorContract { .. })
    ));

    // Declared and promising, but the contract names no conformance profile to measure it. It is
    // its own registered profile, because `kv-nvfp4` v1 is already taken by `nvfp4`: two bodies
    // under one name and version is the conflict the case below is about.
    let mut unmeasured_registry = StateEncodingProfileRegistry::new();
    unmeasured_registry
        .register_schema(schema.clone())
        .expect("registered");
    unmeasured_registry
        .register_profile(unmeasured.clone(), &registry)
        .expect("registered");
    assert!(matches!(
        unmeasured.admit_on_device(
            &declaring(vec!["kv-nvfp4"], vec![quality()]),
            &unmeasured_registry
        ),
        Err(StateRefusal::LossyEdgeWithoutQualityProfile { .. })
    ));

    // Declared and promising and measured — but by a conformance profile this device does not run.
    assert!(matches!(
        nvfp4.admit_on_device(&declaring(vec!["kv-nvfp4"], Vec::new()), &profiles),
        Err(StateRefusal::ConformanceProfileNotDeclaredByDevice { .. })
    ));

    // All three conditions met.
    assert_eq!(
        nvfp4.admit_on_device(&declaring(vec!["kv-nvfp4"], vec![quality()]), &profiles),
        Ok(())
    );

    // An exact code needs neither a contract nor a conformance profile: it makes no claim that has
    // to be measured.
    assert_eq!(
        exact.admit_on_device(&declaring(vec!["kv-fp16"], Vec::new()), &profiles),
        Ok(())
    );

    // The hole the pattern match left open, and the reason the registry is a parameter. The device
    // declares `("kv-nvfp4", 1)` for the body it audited — `nvfp4`. A second, *different* body
    // under the same name and the same version — `unmeasured`, other parameters, other contract,
    // therefore another body hash — matches the same pattern exactly. Before the registry was
    // consulted this was `Ok(())` and the device had admitted a body nobody declared.
    assert_ne!(
        nvfp4.reference().body_hash(),
        unmeasured.reference().body_hash(),
        "the two bodies must differ, or this case tests nothing"
    );
    assert_eq!(nvfp4.reference().name(), unmeasured.reference().name());
    assert_eq!(
        nvfp4.reference().version(),
        unmeasured.reference().version()
    );
    match unmeasured.admit_on_device(&declaring(vec!["kv-nvfp4"], vec![quality()]), &profiles) {
        Err(StateRefusal::ProfileConflict { name, field }) => {
            assert_eq!(name, "kv-nvfp4");
            assert_eq!(field, ProfileField::BodyHash);
        }
        other => panic!("a body the device never declared was admitted: {other:?}"),
    }

    // And a profile no registry holds is refused rather than admitted on the strength of a name a
    // device happens to list.
    assert!(matches!(
        unmeasured.admit_on_device(
            &declaring(vec!["kv-nvfp4"], vec![quality()]),
            &StateEncodingProfileRegistry::new()
        ),
        Err(StateRefusal::ProfileNotFound { .. })
    ));
}

// ---- the separation ------------------------------------------------------------------------------

#[test]
fn quant_spec_does_not_constrain_state_encoding() {
    // Structural first: no public constructor of a state encoding type takes a `QuantSpec`, and no
    // function translates one into the other. This is the half that cannot be shown by a value.
    // The sweep walks the crate's whole source tree rather than six file names. The list was the
    // failure it was written to prevent: `encoding/` alone has eleven modules and the list named
    // six of them, so a `QuantSpec` in `manifest.rs`, in `transition.rs` or anywhere outside
    // `encoding/` left this green. Comments are stripped first, because the two modules that
    // *document* the separation say the name while not taking one.
    for (name, source) in crate::tests::library_sources() {
        assert!(
            !code_only(&source).contains("QuantSpec"),
            "{name} names QuantSpec in code; the two contracts are supposed to be separate"
        );
    }

    // And by value. The half that used to stand here could not fail: it built two `QuantSpec`s,
    // compared them to each other, threw them away, and then asserted that `policy.resolve` called
    // twice with the same receiver and the same argument returned the same answer. There is no
    // parameter through which a weight quantization reaches `resolve`, so that shape can never be
    // the experiment.
    //
    // What the two contracts *do* share is `tenta-quant`'s generative layer — a profile names its
    // storage by alias and resolves it through a `NumericRegistry`. So the question that can fail
    // is whether the weight side of that registry reaches a state encoding identity. Two
    // registries, differing only by which weight quantization has been registered into them, must
    // produce the same profile body digest and the same resolution.
    let base = NumericRegistry::with_standard_formats().expect("a registry");
    let fp16 = tenta_quant::standard_alias(&base, "fp16").expect("an alias");
    let int8 = tenta_quant::standard_alias(&base, "int8").expect("an alias");
    let draft = QuantSpecDraft {
        storage: int8.clone(),
        compute: fp16.clone(),
        accumulator: tenta_quant::standard_alias(&base, "fp32").expect("an alias"),
        group_size: None,
        scale_layout: tenta_quant::ScaleLayout::PerTensor,
        zero_point: ZeroPointMode::Absent,
        block_shape: None,
        rounding: RoundingMode::NearestTiesToEven,
        saturation: SaturationMode::Saturate,
    };
    let widened = QuantSpecDraft {
        storage: fp16.clone(),
        ..draft.clone()
    };
    let first = tenta_quant::QuantSpec::validate(draft, &base).expect("a quant spec");
    let second = tenta_quant::QuantSpec::validate(widened, &base).expect("a quant spec");
    assert_ne!(first, second, "the two weight quantizations are different");

    let schema = schema();
    let body_under = |spec: tenta_quant::QuantSpec| {
        let mut registry = NumericRegistry::with_standard_formats().expect("a registry");
        registry.register_quant_spec(spec).expect("registered");
        let placeholder = StateEncodingProfileRef::new(
            "kv-int8",
            1,
            hash("placeholder"),
            schema.reference().clone(),
        )
        .expect("a reference");
        StateEncodingProfile::new(
            placeholder,
            &schema,
            storage_alias(&registry, "int8"),
            &registry,
            None,
            hash("parameters"),
            PositionalStage::AfterPositional,
            None,
            vec![OutlierSidecarKind::Scales],
            StateCalibrationMode::Static,
            None,
            tenta_memory::StateBackingRule::Recompute {
                descriptor: hash("recompute"),
                deterministic: true,
            },
        )
        .expect("a draft")
        .body_digest()
        .expect("a body digest")
    };
    assert_eq!(
        body_under(first),
        body_under(second),
        "a weight quantization reached a state encoding identity"
    );

    let kv = profile("kv-int8", 1, &schema, None, None);
    let policy = StateEncodingPolicy::new(
        StateEncodingPolicyId::new("kv").expect("a policy id"),
        1,
        vec![PolicyRule::new(
            StateEncodingSelector::everything().with_layer(3),
            PolicyTarget::Profile(kv.reference().clone()),
            10,
        )],
        TieBreak::Refuse,
        &schema,
    )
    .expect("a policy");
    let context = StateSelectorContext {
        component: "kv".to_owned(),
        layer: 3,
        head: 0,
        position: 0,
        block: 0,
        age: 0,
    };
    let resolved = policy.resolve(&context).expect("a target");
    assert_eq!(resolved, &PolicyTarget::Profile(kv.reference().clone()));
}

// ---- the registry --------------------------------------------------------------------------------

#[test]
fn profile_registry_rejects_hash_conflict() {
    let schema = schema();
    let numerics = NumericRegistry::with_standard_formats().expect("a registry");
    let mut registry = StateEncodingProfileRegistry::new();
    registry
        .register_schema(schema.clone())
        .expect("registered");
    let original = profile("kv-int8", 1, &schema, None, None);
    registry
        .register_profile(original.clone(), &numerics)
        .expect("registered");

    // The same name and version with another body. The body hash differs because the body does, so
    // the refusal names the body hash.
    let numeric = numeric_registry();
    let other_body = StateEncodingProfile::new(
        original.reference().clone(),
        &schema,
        storage_alias(&numeric, "int4"),
        &numeric,
        None,
        hash("other-parameters"),
        PositionalStage::BeforePositional,
        None,
        Vec::new(),
        StateCalibrationMode::Static,
        None,
        tenta_memory::StateBackingRule::Recompute {
            descriptor: hash("recompute"),
            deterministic: true,
        },
    )
    .expect("a profile");
    match registry.register_profile(other_body, &numerics) {
        Err(StateRefusal::ProfileConflict { name, field }) => {
            assert_eq!(name, "kv-int8");
            // The declared hash is checked against the body first, so the mismatch surfaces there.
            assert_eq!(field, ProfileField::Body);
        }
        other => panic!("a second body was admitted under one name: {other:?}"),
    }

    // A second version is a different entry and is admitted: versions are how a profile changes.
    let next = profile("kv-int8", 2, &schema, None, None);
    registry
        .register_profile(next, &numerics)
        .expect("a new version is a new entry");
    assert!(registry.contains("kv-int8", 1));
    assert!(registry.contains("kv-int8", 2));

    // And registering the identical entry twice is not a conflict — it is the same thing.
    registry
        .register_profile(original, &numerics)
        .expect("the same entry is idempotent");
    assert_eq!(registry.len(), 2);
}

#[test]
fn profile_lookup_compares_full_body() {
    let schema = schema();
    let numerics = NumericRegistry::with_standard_formats().expect("a registry");
    let mut registry = StateEncodingProfileRegistry::new();
    registry
        .register_schema(schema.clone())
        .expect("registered");
    let entry = profile("kv-int8", 1, &schema, None, None);
    registry
        .register_profile(entry.clone(), &numerics)
        .expect("registered");

    // The real reference resolves.
    assert!(registry.resolve(entry.reference()).is_ok());

    // A reference with the right name and version and a *hash somebody else computed* does not.
    // This is the case the card names: a hit on the digest alone is not a match.
    let forged = StateEncodingProfileRef::new(
        "kv-int8",
        1,
        hash("some-other-body"),
        schema.reference().clone(),
    )
    .expect("a reference");
    match registry.resolve(&forged) {
        Err(StateRefusal::ProfileConflict { field, .. }) => {
            assert_eq!(field, ProfileField::BodyHash);
        }
        other => panic!("a forged body hash resolved: {other:?}"),
    }

    // And a reference whose schema hash differs, with everything else right.
    let other_schema = StateEncodingProfileRef::new(
        "kv-int8",
        1,
        entry.reference().body_hash().clone(),
        schema_ref("kv-block", 1, "another-schema-body"),
    )
    .expect("a reference");
    match registry.resolve(&other_schema) {
        Err(StateRefusal::ProfileConflict { field, .. }) => {
            assert_eq!(field, ProfileField::SchemaHash);
        }
        other => panic!("a foreign schema hash resolved: {other:?}"),
    }
}

#[test]
fn algorithmic_profiles_live_in_registry() {
    // No enum arm anywhere in this crate names an algorithm. That is the first half and it is
    // structural: a grep of the encoding module for the three names chapter 8 gives as examples.
    // The sweep walks the crate's source tree rather than four `include_str!`s. The list was the
    // same defect its neighbour twelve lines up had already paid for: `encoding/` has eleven
    // modules and this named four of them, so `Kivi` in `map.rs`, in `policy.rs` or anywhere
    // outside `encoding/` left this green.
    for (file, source) in crate::tests::library_sources() {
        for name in ["Kivi", "KvQuant", "TurboQuant"] {
            assert!(
                !code_only(&source).contains(name),
                "{name} appears as an identifier in {file}; algorithms live in the registry"
            );
        }
    }

    let schema = schema();
    let mut numerics = NumericRegistry::with_standard_formats().expect("a registry");
    let mut registry = StateEncodingProfileRegistry::new();
    registry
        .register_schema(schema.clone())
        .expect("registered");

    let id = RegisteredSemanticId::new(
        SemanticNamespace::new("vendor").expect("a namespace"),
        SemanticName::new("kivi").expect("a name"),
        SemanticVersion::new(2),
        hash("kivi-schema"),
    );

    // Unregistered: refused before anything is planned.
    let unregistered = profile("kv-kivi", 1, &schema, Some(id.clone()), None);
    match registry.register_profile(unregistered.clone(), &numerics) {
        Err(StateRefusal::UnregisteredAlgorithm { name, version }) => {
            assert_eq!(name, "kivi");
            assert_eq!(version, 2);
        }
        other => panic!("an unregistered algorithm was admitted: {other:?}"),
    }

    // Registered as an algorithmic semantic: admitted.
    numerics
        .register(tenta_quant::RegisteredSemantic::new(
            id.clone(),
            tenta_quant::SemanticBody::Algorithmic(tenta_quant::AlgorithmicSemantics::new(
                hash("parameter-schema"),
                hash("reference"),
            )),
        ))
        .expect("registered");
    registry
        .register_profile(unregistered, &numerics)
        .expect("a registered algorithm is admitted");

    // Another version of the same name is another semantic, and it is not registered.
    let other_version = RegisteredSemanticId::new(
        SemanticNamespace::new("vendor").expect("a namespace"),
        SemanticName::new("kivi").expect("a name"),
        SemanticVersion::new(3),
        hash("kivi-schema"),
    );
    let mismatched = profile("kv-kivi-3", 1, &schema, Some(other_version), None);
    assert!(matches!(
        registry.register_profile(mismatched, &numerics),
        Err(StateRefusal::UnregisteredAlgorithm { .. })
    ));
}

// ---- the map -------------------------------------------------------------------------------------

#[test]
fn resolved_map_rejects_gap_overlap_and_disorder() {
    let schema = schema();
    let kv = profile("kv-int8", 1, &schema, None, None);
    let first = instance(&kv, "first");
    let second = instance(&kv, "second");
    let mut instances = BTreeMap::new();
    instances.insert(first.id().clone(), first.clone());
    instances.insert(second.id().clone(), second.clone());
    let range = StateRange::of(0, 32).expect("a range");

    let key = EncodingSpanKey::new("k", 0, 0).expect("a key");
    let span = |start, end, id: &StateEncodingInstanceId| {
        EncodingSpan::new(
            key.clone(),
            StateRange::of(start, end).expect("a range"),
            id.clone(),
        )
        .expect("a span")
    };

    // Complete and ordered: admitted, and it has a root.
    let good = ResolvedStateEncodingMap::of(
        range,
        vec![span(0, 16, first.id()), span(16, 32, second.id())],
        &instances,
    )
    .expect("a map");
    assert_eq!(good.spans().len(), 2);
    assert_eq!(good.instance_at(&key, 20), Ok(second.id()));
    // A key this map does not carry is a refusal, not the other key's answer.
    let absent = EncodingSpanKey::new("v", 0, 0).expect("a key");
    assert_eq!(
        good.instance_at(&absent, 20),
        Err(StateRefusal::OutsideRange { position: 20 })
    );

    // A gap.
    match ResolvedStateEncodingMap::of(
        range,
        vec![span(0, 8, first.id()), span(16, 32, second.id())],
        &instances,
    ) {
        Err(StateRefusal::EncodingMapGap { at }) => assert_eq!(at, 8),
        other => panic!("a map with a gap was admitted: {other:?}"),
    }

    // An overlap.
    match ResolvedStateEncodingMap::of(
        range,
        vec![span(0, 20, first.id()), span(16, 32, second.id())],
        &instances,
    ) {
        Err(StateRefusal::EncodingMapOverlap { at }) => assert_eq!(at, 16),
        other => panic!("a map with an overlap was admitted: {other:?}"),
    }

    // Disorder: the same two spans, the other way round. It tiles the range and it is not
    // canonical, and it has to be refused *as disorder*. Accepting a gap here as a pass was what
    // hid the fact that the disorder branch was unreachable — the walk refuses out-of-order spans
    // as a gap, so the order is checked before the walk and this input reaches its own refusal.
    assert_eq!(
        ResolvedStateEncodingMap::of(
            range,
            vec![span(16, 32, second.id()), span(0, 16, first.id())],
            &instances,
        )
        .map(|map| map.root().clone()),
        Err(StateRefusal::EncodingMapDisordered)
    );

    // A span naming an instance nobody resolved.
    let orphan = instance(&kv, "orphan");
    assert!(matches!(
        ResolvedStateEncodingMap::of(
            range,
            vec![span(0, 16, first.id()), span(16, 32, orphan.id())],
            &instances,
        ),
        Err(StateRefusal::EncodingSpanInstanceMissing)
    ));

    // And the order is part of the root: the same coverage under different instances is a different
    // map with a different root.
    let swapped = ResolvedStateEncodingMap::of(
        range,
        vec![span(0, 16, second.id()), span(16, 32, first.id())],
        &instances,
    )
    .expect("a map");
    assert_ne!(good.root(), swapped.root());
}

#[test]
fn a_policy_resolves_to_a_map_with_k_and_v_encoded_differently() {
    // The card's premise: K and V over the same tokens under different encodings. It is
    // unrepresentable in a map keyed on positions alone, and it is what the policy's component
    // selector exists for — so this drives the whole path, policy rules to resolved map.
    let schema = schema();
    let profile = profile("kv-int8", 1, &schema, None, None);
    let for_k = instance(&profile, "k");
    let for_v = instance(&profile, "v");
    let for_old = instance(&profile, "old");
    let mut instances = BTreeMap::new();
    for instance in [&for_k, &for_v, &for_old] {
        instances.insert(instance.id().clone(), instance.clone());
    }

    let policy = StateEncodingPolicy::new(
        StateEncodingPolicyId::new("kv").expect("a policy id"),
        1,
        vec![
            PolicyRule::new(
                StateEncodingSelector::everything().with_component("k"),
                PolicyTarget::Instance(for_k.id().clone()),
                10,
            ),
            PolicyRule::new(
                StateEncodingSelector::everything().with_component("v"),
                PolicyTarget::Instance(for_v.id().clone()),
                10,
            ),
            // And age: the oldest positions of V get the cheaper encoding, which is the reason a
            // state's encoding differs from a weight's at all.
            PolicyRule::new(
                StateEncodingSelector::everything()
                    .with_component("v")
                    .with_minimum_age(8),
                PolicyTarget::Instance(for_old.id().clone()),
                20,
            ),
        ],
        TieBreak::Refuse,
        &schema,
    )
    .expect("a policy");

    let range = StateRange::of(0, 16).expect("a range");
    let keys = [
        EncodingSpanKey::new("k", 0, 0).expect("a key"),
        EncodingSpanKey::new("v", 0, 0).expect("a key"),
    ];
    let map = policy
        .resolve_map(range, &keys, 8, &instances)
        .expect("a map");

    // K is one span over the whole range; V is two, split where the age rule takes over.
    assert_eq!(map.keys().len(), 2);
    assert_eq!(map.instance_at(&keys[0], 0), Ok(for_k.id()));
    assert_eq!(map.instance_at(&keys[0], 15), Ok(for_k.id()));
    assert_eq!(
        map.instance_at(&keys[1], 0),
        Ok(for_old.id()),
        "the oldest positions of V take the age rule"
    );
    assert_eq!(map.instance_at(&keys[1], 15), Ok(for_v.id()));
    assert_ne!(
        map.instance_at(&keys[0], 0),
        map.instance_at(&keys[1], 0),
        "K and V resolved to one encoding over the same position"
    );
    assert_eq!(map.spans().len(), 3);

    // A rule that resolves to a profile cannot become a span: instantiating a profile means naming
    // calibration, sidecars and a decoder, and a policy holds none of them.
    let by_profile = StateEncodingPolicy::new(
        StateEncodingPolicyId::new("kv").expect("a policy id"),
        1,
        vec![PolicyRule::new(
            StateEncodingSelector::everything(),
            PolicyTarget::Profile(profile.reference().clone()),
            1,
        )],
        TieBreak::Refuse,
        &schema,
    )
    .expect("a policy");
    assert!(matches!(
        by_profile.resolve_map(range, &keys, 8, &instances),
        Err(StateRefusal::PolicyTargetIsNotAnInstance { .. })
    ));

    // A component the policy has no rule for is a refusal, not a default.
    let unknown = [EncodingSpanKey::new("attention-index", 0, 0).expect("a key")];
    assert!(matches!(
        policy.resolve_map(range, &unknown, 8, &instances),
        Err(StateRefusal::NoPolicyRuleMatches)
    ));
}

#[test]
fn a_map_is_refused_under_the_wrong_policy_version() {
    // "Versioned" with nothing that compares versions is a word. A map cites the policy that
    // produced it — identity, version and the canonical hash of the body — and a consumer that
    // requires a particular policy gets a refusal rather than an answer from the old rules.
    let schema = schema();
    let profile = profile("kv-int8", 1, &schema, None, None);
    let first = instance(&profile, "first");
    let second = instance(&profile, "second");
    let mut instances = BTreeMap::new();
    for value in [&first, &second] {
        instances.insert(value.id().clone(), value.clone());
    }
    let range = StateRange::of(0, 8).expect("a range");
    let keys = [EncodingSpanKey::new("k", 0, 0).expect("a key")];

    let build = |version: u32, target: &StateEncodingInstanceId| {
        StateEncodingPolicy::new(
            StateEncodingPolicyId::new("kv").expect("a policy id"),
            version,
            vec![PolicyRule::new(
                StateEncodingSelector::everything().with_component("k"),
                PolicyTarget::Instance(target.clone()),
                10,
            )],
            TieBreak::Refuse,
            &schema,
        )
        .expect("a policy")
    };

    let old = build(1, first.id());
    let new = build(2, second.id());
    assert_ne!(
        old.canonical_hash().expect("a hash"),
        new.canonical_hash().expect("a hash"),
        "two policies with different rules hashed the same"
    );

    let map = old.resolve_map(range, &keys, 8, &instances).expect("a map");
    assert_eq!(map.policy(), Some(&old.reference().expect("a reference")));
    assert_eq!(
        map.produced_under(&old.reference().expect("a reference")),
        Ok(())
    );
    assert!(matches!(
        map.produced_under(&new.reference().expect("a reference")),
        Err(StateRefusal::EncodingMapPolicyMismatch { .. })
    ));

    // A version that moved without the body changing is caught too, and so is the reverse: all
    // three of identity, version and hash are compared.
    let renumbered = build(2, first.id());
    assert!(matches!(
        map.produced_under(&renumbered.reference().expect("a reference")),
        Err(StateRefusal::EncodingMapPolicyMismatch { .. })
    ));

    // The policy is part of the map's Merkle root, so the same spans under two policies are two
    // maps rather than one.
    let same_spans = build(3, first.id());
    let other = same_spans
        .resolve_map(range, &keys, 8, &instances)
        .expect("a map");
    assert_eq!(map.spans(), other.spans());
    assert_ne!(map.root(), other.root(), "the policy is not in the root");

    // A hand-built map cites no policy, and "no policy" is a refusal where one is required rather
    // than a pass.
    let hand_built = ResolvedStateEncodingMap::of(
        range,
        vec![EncodingSpan::new(keys[0].clone(), range, first.id().clone()).expect("a span")],
        &instances,
    )
    .expect("a map");
    assert_eq!(hand_built.policy(), None);
    assert!(matches!(
        hand_built.produced_under(&old.reference().expect("a reference")),
        Err(StateRefusal::EncodingMapPolicyMismatch { .. })
    ));
}

// ---- error and lineage ----------------------------------------------------------------------------

#[test]
fn lossy_edge_requires_error_contract_and_quality_profile() {
    let mut graph = StateTranscodeGraph::versioned(1);
    let from = node("kv-fp16", 1, StateEncodingPhase::InUse);
    let to = node("kv-int8", 1, StateEncodingPhase::AtRest);
    let id = StateErrorContractId::new(9).expect("an id");
    graph
        .declare(StateTranscodeEdge::new(
            from.clone(),
            to.clone(),
            TranscodeEdgeKind::Quantize,
            ResolvedTranscodeExactness::Lossy(id),
            kernel(),
            4_096,
            10,
            true,
        ))
        .expect("declared");

    // Nothing pinned the contract: no plan, and the refusal names the contract.
    match graph.plan(&from, &to, &BTreeMap::new()) {
        Err(StateRefusal::LossyEdgeWithoutContract { contract }) => assert_eq!(contract, id),
        other => panic!("a lossy edge planned without its contract: {other:?}"),
    }

    // The contract exists and names no quality profile: still no plan, and the refusal says which
    // of the two is missing.
    let mut contracts = BTreeMap::new();
    contracts.insert(id, contract(9, 100, 1_000, false));
    match graph.plan(&from, &to, &contracts) {
        Err(StateRefusal::LossyEdgeWithoutQualityProfile { contract }) => {
            assert_eq!(contract, id);
        }
        other => panic!("a lossy edge planned without a quality profile: {other:?}"),
    }

    // With both, it plans — and the plan carries what it costs.
    contracts.insert(id, contract(9, 100, 1_000, true));
    let plan = graph.plan(&from, &to, &contracts).expect("a plan");
    assert!(!plan.is_exact());
    assert_eq!(
        plan.accumulated_error()
            .map(|contract| contract.accumulated().parts_per_million()),
        Some(100),
        "taking the step spends the step's budget"
    );
    assert_eq!(plan.peak_temporary_bytes(), 4_096);
}

#[test]
fn error_budget_accumulates_across_lossy_edges() {
    let mut graph = StateTranscodeGraph::versioned(1);
    let a = node("kv-fp16", 1, StateEncodingPhase::InUse);
    let b = node("kv-int8", 1, StateEncodingPhase::InFlight);
    let c = node("kv-int4", 1, StateEncodingPhase::AtRest);
    let first = StateErrorContractId::new(1).expect("an id");
    let second = StateErrorContractId::new(2).expect("an id");
    graph
        .declare(StateTranscodeEdge::new(
            a.clone(),
            b.clone(),
            TranscodeEdgeKind::Quantize,
            ResolvedTranscodeExactness::Lossy(first),
            kernel(),
            1_024,
            5,
            true,
        ))
        .expect("declared");
    graph
        .declare(StateTranscodeEdge::new(
            b.clone(),
            c.clone(),
            TranscodeEdgeKind::Quantize,
            ResolvedTranscodeExactness::Lossy(second),
            kernel(),
            2_048,
            5,
            true,
        ))
        .expect("declared");

    let mut contracts = BTreeMap::new();
    contracts.insert(first, contract(1, 100, 1_000, true));
    contracts.insert(second, contract(2, 250, 1_000, true));
    let plan = graph.plan(&a, &c, &contracts).expect("a plan");
    let accumulated = plan.accumulated_error().expect("a cost");
    // The second edge's step is added to the first's: 100 spent, then 250 more.
    assert_eq!(accumulated.accumulated().parts_per_million(), 350);

    // The lineage moves at every step, and the roots differ.
    let span = StateRange::of(0, 16).expect("a range");
    let exact = NumericalLineage::exact();
    let after_first = exact
        .with_lossy_step(span, &contract(1, 100, 1_000, true))
        .expect("a step");
    let after_second = after_first
        .with_lossy_step(span, &contract(2, 250, 1_000, true))
        .expect("a step");
    let roots = [
        exact.root().expect("a root"),
        after_first.root().expect("a root"),
        after_second.root().expect("a root"),
    ];
    assert_ne!(roots[0], roots[1]);
    assert_ne!(roots[1], roots[2]);
    assert_eq!(
        after_second
            .accumulated()
            .map(|contract| contract.accumulated().parts_per_million()),
        Some(350)
    );

    // And a step past the limit is a refusal, which is what makes a plan illegal rather than
    // expensive.
    match after_second.with_lossy_step(span, &contract(3, 900, 1_000, true)) {
        Err(StateRefusal::ErrorBudgetExceeded { accumulated, limit }) => {
            assert_eq!(accumulated.parts_per_million(), 1_250);
            assert_eq!(limit.parts_per_million(), 1_000);
        }
        other => panic!("a step past the limit was admitted: {other:?}"),
    }

    // Two units do not add.
    assert!(matches!(
        ErrorBudget::new(ErrorUnit::RelativeError, 1)
            .add(ErrorBudget::new(ErrorUnit::DistributionDivergence, 1)),
        Err(StateRefusal::ErrorUnitsDiffer { .. })
    ));
}

#[test]
fn widening_does_not_reset_lineage() {
    let span = StateRange::of(0, 16).expect("a range");
    let lossy = NumericalLineage::exact()
        .with_lossy_step(span, &contract(1, 400, 1_000, true))
        .expect("a step");
    let before = lossy.root().expect("a root");
    let fingerprint = lossy.fingerprint().expect("a fingerprint");

    // Widening the format: the lineage and the accumulated error do not move.
    let widened = lossy.with_widening_step();
    assert_eq!(widened.root().expect("a root"), before);
    assert_eq!(widened.fingerprint().expect("a fingerprint"), fingerprint);
    assert_eq!(
        widened
            .accumulated()
            .map(|contract| contract.accumulated().parts_per_million()),
        Some(400)
    );
    assert!(!crate::encoding::error_contract::StateErrorContract::widening_reduces_error());

    // An exact step likewise.
    assert_eq!(lossy.with_exact_step().root().expect("a root"), before);

    // Exact backing evidence for the whole range is the only way back, and it has to be for this
    // state, this version and a range that covers.
    let state = StateId::new(1).expect("a state");
    let version = StateVersion::from_raw(4);
    //
    // The manifest and the content hash are the caller's, read off the backing copy it holds. They
    // used to be fields the evidence carried and nobody read, so an upgrade was granted on a
    // struct literal: `hash("manifest")` and `hash("content")` compared with nothing.
    let held_manifest = hash("manifest");
    let held_content = hash("content");
    let evidence = ExactBackingEvidence::new(
        held_manifest.clone(),
        state,
        version,
        NumericalLineage::exact().root().expect("a root"),
        StateRange::of(0, 16).expect("a range"),
        held_content.clone(),
    );
    let restored = lossy
        .restored_from_exact_backing(
            &evidence,
            state,
            version,
            span,
            &held_manifest,
            &held_content,
        )
        .expect("restored");
    assert!(restored.is_exact());
    assert_eq!(restored.accumulated(), None);

    // Evidence for another state, another version, or a range that does not cover: refused.
    let other_state = StateId::new(2).expect("a state");
    assert!(matches!(
        lossy.restored_from_exact_backing(
            &evidence,
            other_state,
            version,
            span,
            &held_manifest,
            &held_content
        ),
        Err(StateRefusal::ExactBackingForAnotherState)
    ));
    assert!(matches!(
        lossy.restored_from_exact_backing(
            &evidence,
            state,
            StateVersion::from_raw(5),
            span,
            &held_manifest,
            &held_content
        ),
        Err(StateRefusal::ExactBackingForAnotherVersion { .. })
    ));
    let wider = StateRange::of(0, 64).expect("a range");
    assert!(matches!(
        lossy.restored_from_exact_backing(
            &evidence,
            state,
            version,
            wider,
            &held_manifest,
            &held_content
        ),
        Err(StateRefusal::ExactBackingDoesNotCover { .. })
    ));

    // The three fields that used to be decorative, one refusal each.
    //
    // A manifest the caller does not hold. The evidence names a copy; naming is not holding.
    assert!(matches!(
        lossy.restored_from_exact_backing(
            &evidence,
            state,
            version,
            span,
            &hash("another-manifest"),
            &held_content
        ),
        Err(StateRefusal::ExactBackingNamesAnotherManifest { .. })
    ));

    // Content that is not what the backing decodes to. Without this an "exact backing" could be a
    // copy of different numbers.
    assert!(matches!(
        lossy.restored_from_exact_backing(
            &evidence,
            state,
            version,
            span,
            &held_manifest,
            &hash("other-content")
        ),
        Err(StateRefusal::ExactBackingContentMismatch { .. })
    ));

    // And the shortest route of all, the one the panel demonstrated: build the evidence naming the
    // root of the very lineage being erased. A lossy representation is not exact backing for
    // another one, and the accumulated 400 ppm survives the attempt.
    let self_backed = ExactBackingEvidence::new(
        held_manifest.clone(),
        state,
        version,
        before.clone(),
        StateRange::of(0, 16).expect("a range"),
        held_content.clone(),
    );
    assert!(matches!(
        lossy.restored_from_exact_backing(
            &self_backed,
            state,
            version,
            span,
            &held_manifest,
            &held_content
        ),
        Err(StateRefusal::ExactBackingIsNotExact { .. })
    ));
    assert_eq!(
        lossy
            .accumulated()
            .map(|contract| contract.accumulated().parts_per_million()),
        Some(400)
    );
}

#[test]
fn every_tie_break_resolves_and_every_selector_dimension_narrows() {
    // `TieBreak::FirstDeclared` and `TieBreak::MostSpecific` had no constructor anywhere in the
    // workspace, so the whole of `resolve`'s tie-breaking — a loop, a specificity comparison and
    // its own refusal — had never executed. Only `Refuse` was ever built. And `with_head`,
    // `with_token_range` and `with_block` had no callers at all, so three of the six selector
    // dimensions the card's scope names could not be set by anybody and three arms of the
    // schema-admission check were unreachable.
    let schema = schema();
    let first = profile("kv-first", 1, &schema, None, None);
    let second = profile("kv-second", 1, &schema, None, None);
    let context = StateSelectorContext {
        component: "kv".to_owned(),
        layer: 3,
        head: 1,
        position: 4,
        block: 2,
        age: 9,
    };

    // Two rules at the same priority, both matching, the second strictly more specific.
    let broad = PolicyRule::new(
        StateEncodingSelector::everything().with_layer(3),
        PolicyTarget::Profile(first.reference().clone()),
        10,
    );
    let narrow = PolicyRule::new(
        StateEncodingSelector::everything()
            .with_layer(3)
            .with_component("kv")
            .with_head(1),
        PolicyTarget::Profile(second.reference().clone()),
        10,
    );
    let policy = |tie_break| {
        StateEncodingPolicy::new(
            StateEncodingPolicyId::new("kv").expect("a policy id"),
            1,
            vec![broad.clone(), narrow.clone()],
            tie_break,
            &schema,
        )
        .expect("a policy")
    };

    assert!(matches!(
        policy(TieBreak::Refuse).resolve(&context),
        Err(StateRefusal::PolicyTie { priority: 10 })
    ));
    assert_eq!(
        policy(TieBreak::FirstDeclared).resolve(&context),
        Ok(&PolicyTarget::Profile(first.reference().clone()))
    );
    assert_eq!(
        policy(TieBreak::MostSpecific).resolve(&context),
        Ok(&PolicyTarget::Profile(second.reference().clone()))
    );

    // Two rules of equal specificity under `MostSpecific` is still a tie: "most specific" is not a
    // way of always producing an answer, it is a way of producing one when there is one.
    let equally_specific = StateEncodingPolicy::new(
        StateEncodingPolicyId::new("kv").expect("a policy id"),
        1,
        vec![
            PolicyRule::new(
                StateEncodingSelector::everything().with_layer(3),
                PolicyTarget::Profile(first.reference().clone()),
                10,
            ),
            PolicyRule::new(
                StateEncodingSelector::everything().with_block(2),
                PolicyTarget::Profile(second.reference().clone()),
                10,
            ),
        ],
        TieBreak::MostSpecific,
        &schema,
    )
    .expect("a policy");
    assert!(matches!(
        equally_specific.resolve(&context),
        Err(StateRefusal::PolicyTie { priority: 10 })
    ));

    // Each of the six dimensions narrows on its own: a rule that names one, and a context that
    // fails it, does not match. `head`, `token_range` and `block` had no caller at all before this.
    for selector in [
        StateEncodingSelector::everything().with_component("v"),
        StateEncodingSelector::everything().with_layer(4),
        StateEncodingSelector::everything().with_head(2),
        StateEncodingSelector::everything()
            .with_token_range(StateRange::of(100, 200).expect("a range")),
        StateEncodingSelector::everything().with_block(3),
        StateEncodingSelector::everything().with_minimum_age(100),
    ] {
        let kinds = selector.kinds();
        assert_eq!(kinds.len(), 1, "the selector names more than one dimension");
        let narrowed = StateEncodingPolicy::new(
            StateEncodingPolicyId::new("kv").expect("a policy id"),
            1,
            vec![PolicyRule::new(
                selector,
                PolicyTarget::Profile(first.reference().clone()),
                10,
            )],
            TieBreak::Refuse,
            &schema,
        )
        .expect("a policy");
        assert!(
            matches!(
                narrowed.resolve(&context),
                Err(StateRefusal::NoPolicyRuleMatches)
            ),
            "a rule selecting on {kinds:?} matched a context that does not satisfy it"
        );
    }
}

#[test]
fn every_calibration_mode_and_every_sidecar_kind_reaches_an_identity() {
    // `StateCalibrationMode::Offline` and `::OnlineEvolving` had no constructor anywhere in the
    // workspace, and three of the four `OutlierSidecarKind`s had none either — so the arms that
    // encode them into an instance's and a profile's content hash had never run, and "the mode is
    // part of the instance's identity" was a claim about one variant out of three.
    let schema = schema();
    let base = profile("kv-fp16", 1, &schema, None, None);

    let modes = [
        StateCalibrationMode::Static,
        StateCalibrationMode::Offline {
            dataset: hash("offline-calibration"),
        },
        StateCalibrationMode::OnlineEvolving {
            calibration_state: StateId::new(41).expect("a state"),
        },
        StateCalibrationMode::Derivable(DerivableCalibrationResult::new(
            hash("committed-input"),
            base.reference().version(),
            hash("algorithm"),
        )),
    ];
    let mut identities = BTreeSet::new();
    let mut names = BTreeSet::new();
    for mode in modes.clone() {
        assert!(names.insert(mode.as_str()), "{mode:?} shares a name");
        let resolved = StateEncodingInstance::resolve(
            base.reference().clone(),
            hash("parameters"),
            mode.clone(),
            base.error_contract().cloned(),
        )
        .expect("an instance");
        assert!(
            identities.insert(resolved.id().clone()),
            "two calibration modes produced one instance identity"
        );
    }
    assert_eq!(identities.len(), modes.len());

    // And every sidecar kind changes the profile body: a profile with an outlier index and one with
    // zero points are two different formats, and a hash that treated them alike would let one be
    // decoded as the other.
    let mut bodies = BTreeSet::new();
    let registry = numeric_registry();
    for kind in [
        OutlierSidecarKind::Scales,
        OutlierSidecarKind::ZeroPoints,
        OutlierSidecarKind::OutlierIndex,
        OutlierSidecarKind::OutlierValues,
    ] {
        let draft = StateEncodingProfile::new(
            StateEncodingProfileRef::new(
                "kv-sidecars",
                1,
                hash("placeholder"),
                schema.reference().clone(),
            )
            .expect("a reference"),
            &schema,
            storage_alias(&registry, "int8"),
            &registry,
            None,
            hash("parameters"),
            PositionalStage::AfterPositional,
            None,
            vec![kind],
            StateCalibrationMode::Static,
            None,
            tenta_memory::StateBackingRule::Recompute {
                descriptor: hash("recompute"),
                deterministic: true,
            },
        )
        .expect("a draft");
        assert!(
            bodies.insert(draft.body_digest().expect("a body digest")),
            "{kind:?} produced a body digest another sidecar kind already produced"
        );
    }
    assert_eq!(bodies.len(), 4);
}

// ---- publication ---------------------------------------------------------------------------------

/// The range every state in this section covers. Non-empty on purpose — see [`prepared_state`].
const PREPARED_POSITIONS: u64 = 16;

/// The keys the prepared map is split by: K and V of one layer, one head.
fn prepared_keys() -> Vec<EncodingSpanKey> {
    vec![
        EncodingSpanKey::new("k", 0, 0).expect("a key"),
        EncodingSpanKey::new("v", 0, 0).expect("a key"),
    ]
}

/// A map covering the prepared state's whole range, one span per key.
fn prepared_map(
    id: &StateEncodingInstanceId,
    instances: &BTreeMap<StateEncodingInstanceId, StateEncodingInstance>,
) -> ResolvedStateEncodingMap {
    let range = StateRange::of(0, PREPARED_POSITIONS).expect("a range");
    let spans = prepared_keys()
        .into_iter()
        .map(|key| EncodingSpan::new(key, range, id.clone()).expect("a span"))
        .collect();
    ResolvedStateEncodingMap::of(range, spans, instances).expect("a map")
}

/// A state, a schema, an instance and the map that covers it — the setup an activation needs.
///
/// The state is **appended to**, and the map covers a real range with a real span per key. It used
/// to be created and left empty, with `ResolvedStateEncodingMap::of(StateRange::empty_at(0),
/// Vec::new(), ..)`, and all four publication tests used it — so every per-span step inside
/// `publish_exact_transcode` and `activate_transition` (instance resolution, coverage, `is_exact`,
/// the span-to-lineage binding) executed zero times in every one of them, and the map refusals they
/// gate were reachable only from the map's own unit test.
fn prepared_state() -> (
    Arc<StateRuntime>,
    StateId,
    StateEncodingProfile,
    StateEncodingInstance,
    ResolvedStateEncodingMap,
    BTreeMap<StateEncodingInstanceId, StateEncodingInstance>,
) {
    let runtime = runtime();
    let handle = runtime.create(creation()).expect("created");
    let backend = crate::fixture::InMemoryStateBackend::complete().expect("a backend");
    let lineage_root = NumericalLineage::exact().root().expect("a root");
    let spec = crate::backend::StateRepresentationSpec::new(
        layout(),
        lineage_root.hash().clone(),
        StateEncodingPhase::InUse,
        lineage_root,
    );
    let representation = runtime
        .materialize(&backend, &handle, &spec)
        .expect("materialized");
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            tenta_core_types::StateVersion::initial(),
            &writer,
            crate::backend::StateAppend::new(PREPARED_POSITIONS, vec![1, 2, 3]).expect("an append"),
        )
        .expect("appended");
    runtime
        .release_writer(
            &handle,
            TenantId::new(7).expect("a tenant"),
            SecurityScopeId::new(11).expect("a scope"),
            &writer,
        )
        .expect("released");

    let schema = schema();
    let exact = profile("kv-fp16", 1, &schema, None, None);
    let instance = instance(&exact, "exact");
    let mut instances = BTreeMap::new();
    instances.insert(instance.id().clone(), instance.clone());
    let map = prepared_map(instance.id(), &instances);
    // The guard that keeps this from silently becoming empty again: every publication test below
    // depends on the map having spans, and an empty map satisfies every per-span rule vacuously.
    assert_eq!(
        map.spans().len(),
        prepared_keys().len(),
        "the prepared map has no spans, so the publication path's per-span rules run zero times"
    );
    (runtime, handle.id(), exact, instance, map, instances)
}

#[test]
fn exact_transcode_publishes_same_version() {
    let (runtime, state, exact, _, _, mut instances) = prepared_state();
    let version = runtime.published(state).expect("published");
    let before = runtime.active_numerics(state).expect("numerics");

    // A second exact instance of the same profile, covering the same range.
    let other = instance(&exact, "exact-repacked");
    instances.insert(other.id().clone(), other.clone());
    let map = prepared_map(other.id(), &instances);

    // The neutrality proof. Chapter 17.3 allows an exact republication *if a verifier proves the
    // neutrality*, so the evidence has to decode to the content this version already published —
    // it is read from the published record rather than restated by the caller, and evidence that
    // decodes to anything else is refused below.
    let record = runtime.published_record(state).expect("a record");
    let safe_point = runtime.commit_safe_point(state).expect("a safe point");
    let evidence = |content: ContentHash| {
        ExactBackingEvidence::new(
            hash("repacked-manifest"),
            state,
            version,
            NumericalLineage::exact().root().expect("a root"),
            record.range(),
            content,
        )
    };

    let generation = runtime
        .publish_exact_transcode(
            state,
            safe_point,
            &map,
            &instances,
            &evidence(record.content().clone()),
        )
        .expect("published");

    // The version did not move; the generation did.
    assert_eq!(runtime.published(state).expect("published"), version);
    assert_eq!(generation, before.generation() + 1);

    let after = runtime.active_numerics(state).expect("numerics");
    // And the numerical fingerprint did not change, which is what "exact" means.
    assert_eq!(after.fingerprint(), before.fingerprint());
    assert_eq!(after.lineage_root(), before.lineage_root());
    assert_eq!(after.error_contract(), None);

    // A repack that in fact changed the values cannot produce the published content hash, and is
    // refused rather than carried forward under the previous numerical identity. This is the case
    // an assertion on the copied fingerprint cannot see, because the copy is what the code does.
    let safe_point = runtime.commit_safe_point(state).expect("a safe point");
    assert!(matches!(
        runtime.publish_exact_transcode(
            state,
            safe_point,
            &map,
            &instances,
            &evidence(hash("different-values")),
        ),
        Err(StateRefusal::ExactTranscodeIsNotNeutral { .. })
    ));

    // And a republication outside a committed safe point is refused: it is a maintenance
    // publication like any other.
    let uncommitted = crate::identity::SafePointId::new(999).expect("a safe point");
    assert!(matches!(
        runtime.publish_exact_transcode(
            state,
            uncommitted,
            &map,
            &instances,
            &evidence(record.content().clone()),
        ),
        Err(StateRefusal::ForkOutsideSafePoint)
    ));

    // A map with a lossy instance is refused: that is a lossy change, and a lossy change becomes
    // visible only through a maintenance commit.
    let lossy_profile = profile(
        "kv-int4",
        1,
        &schema(),
        None,
        Some(contract(7, 100, 1_000, true)),
    );
    let lossy = instance(&lossy_profile, "lossy");
    let mut with_lossy = instances.clone();
    with_lossy.insert(lossy.id().clone(), lossy.clone());
    let span = EncodingSpan::new(
        EncodingSpanKey::new("k", 0, 0).expect("a key"),
        StateRange::of(0, 8).expect("a range"),
        lossy.id().clone(),
    )
    .expect("a span");
    let lossy_map = ResolvedStateEncodingMap::of(
        StateRange::of(0, 8).expect("a range"),
        vec![span],
        &with_lossy,
    )
    .expect("a map");
    let safe_point = runtime.commit_safe_point(state).expect("a safe point");
    assert!(matches!(
        runtime.publish_exact_transcode(
            state,
            safe_point,
            &lossy_map,
            &with_lossy,
            &evidence(record.content().clone()),
        ),
        Err(StateRefusal::ExactTranscodeIsNotExact)
    ));
}

/// A transition against the state's published version.
fn transition(
    id: u64,
    state: StateId,
    version: StateVersion,
    profile: &StateEncodingProfile,
    map: &ResolvedStateEncodingMap,
    lineage: &NumericalLineage,
    authorization: &str,
) -> NumericalRepresentationTransition {
    NumericalRepresentationTransition::new(
        NumericalRepresentationTransitionId::new(id).expect("an id"),
        state,
        StateRepresentationRequirement::new(
            version,
            profile.reference().clone(),
            StateEncodingPhase::InUse,
            layout(),
            StateTierKind::DeviceLocal,
        ),
        tenta_core_types::WriterEpoch::from_raw(2),
        StepCommitAnchor::Previous {
            commit: tenta_core_types::StepCommitId::new(41).expect("a commit"),
            commit_hash: hash("source-commit"),
        },
        version,
        map.clone(),
        lineage.root().expect("a root"),
        lineage.fingerprint().expect("a fingerprint"),
        StateErrorContractId::new(7).expect("an id"),
        hash("prepared-manifest"),
        None,
        StepDurabilityClass::DurableLocal,
        ProvisionalStateRefSet::of(
            vec![hash("orphan-manifest")],
            vec![hash("orphan-primary")],
            Vec::new(),
            Vec::new(),
        )
        .expect("a ref set"),
        AdmissionToken::new(hash(authorization)),
    )
    .expect("a transition")
}

#[test]
fn lossy_preparation_is_invisible_until_maintenance_commit() {
    let (runtime, state, exact, _, map, _) = prepared_state();
    let version = runtime.published(state).expect("published");
    let before = runtime.active_numerics(state).expect("numerics");
    let lossy = NumericalLineage::exact()
        .with_lossy_step(
            StateRange::of(0, 16).expect("a range"),
            &contract(7, 100, 1_000, true),
        )
        .expect("a step");

    let prepared = transition(1, state, version, &exact, &map, &lossy, "admission");
    let id = runtime.prepare_transition(prepared).expect("prepared");
    assert_eq!(runtime.prepared_transitions(), Ok(1));

    // Invisible: nothing about the published state moved.
    let after_preparation = runtime.active_numerics(state).expect("numerics");
    assert_eq!(after_preparation, before);
    assert_eq!(runtime.published(state).expect("published"), version);

    // Activation needs a committed safe point, and one that names the published version.
    let safe_point = runtime.commit_safe_point(state).expect("a safe point");
    let activation = runtime
        .activate_transition(id, safe_point)
        .expect("activated");

    // The version still did not move — a maintenance commit does not move it — and the numerics
    // did.
    assert_eq!(activation.version(), version);
    assert_eq!(runtime.published(state).expect("published"), version);
    let after = runtime.active_numerics(state).expect("numerics");
    assert_eq!(after.generation(), before.generation() + 1);
    assert_ne!(after.lineage_root(), before.lineage_root());
    assert_ne!(after.fingerprint(), before.fingerprint());
    assert_eq!(after.error_contract(), Some(7));
    assert_eq!(runtime.prepared_transitions(), Ok(0));

    // And activating it a second time is a refusal: it is gone.
    assert!(matches!(
        runtime.activate_transition(id, safe_point),
        Err(StateRefusal::UnknownTransition { .. })
    ));
}

#[test]
fn a_maintenance_publication_refuses_a_map_for_another_range() {
    // Both maintenance publications install a map root into the published `NumericalStamp`, and
    // neither used to compare the map's own range with the range the state publishes.
    // `ResolvedStateEncodingMap::build` checks completeness only *within the range the map declares
    // about itself*, so a map over `[0,4)` is internally complete, passes `is_exact`, and, published
    // for a state over `[0,16)`, leaves twelve positions described by nothing — the "a gap is a
    // position nothing can decode" refusal, defeated by publishing a shorter map instead of a map
    // with a hole in it.
    let (runtime, state, exact, instance, _, instances) = prepared_state();
    let version = runtime.published(state).expect("published");
    let record = runtime.published_record(state).expect("a record");
    let before = runtime.active_numerics(state).expect("numerics");
    assert_eq!(record.range().end(), PREPARED_POSITIONS);

    // A map that is internally complete over a quarter of the state.
    let short_range = StateRange::of(0, PREPARED_POSITIONS / 4).expect("a range");
    let short_spans = prepared_keys()
        .into_iter()
        .map(|key| EncodingSpan::new(key, short_range, instance.id().clone()).expect("a span"))
        .collect();
    let short = ResolvedStateEncodingMap::of(short_range, short_spans, &instances).expect("a map");
    assert!(short.is_exact(&instances).expect("exactness"));

    // The exact republication refuses it, and names both ranges.
    let safe_point = runtime.commit_safe_point(state).expect("a safe point");
    let evidence = ExactBackingEvidence::new(
        hash("repacked-manifest"),
        state,
        version,
        NumericalLineage::exact().root().expect("a root"),
        record.range(),
        record.content().clone(),
    );
    match runtime.publish_exact_transcode(state, safe_point, &short, &instances, &evidence) {
        Err(StateRefusal::EncodingMapRangeMismatch { map, published }) => {
            assert_eq!(map, short_range);
            assert_eq!(published, record.range());
        }
        other => panic!("a quarter-length map was published for the whole state: {other:?}"),
    }

    // The activation refuses it too, and this is the worse of the two: it would publish a lossy
    // lineage root and an error contract over positions the map never described.
    let lossy = NumericalLineage::exact()
        .with_lossy_step(short_range, &contract(7, 100, 1_000, true))
        .expect("a step");
    let prepared = transition(1, state, version, &exact, &short, &lossy, "admission");
    let id = runtime.prepare_transition(prepared).expect("prepared");
    assert!(matches!(
        runtime.activate_transition(id, safe_point),
        Err(StateRefusal::EncodingMapRangeMismatch { .. })
    ));

    // Nothing moved on either attempt: a refused maintenance publication is not a publication.
    assert_eq!(runtime.active_numerics(state).expect("numerics"), before);
    assert_eq!(runtime.published(state).expect("published"), version);
    // The preparation is still there and still invisible, so it can be collected.
    assert_eq!(runtime.prepared_transitions(), Ok(1));
    assert_eq!(runtime.collect_prepared(id), Ok(true));

    // And the full-length map — the only difference is the range — is admitted, so the refusal is
    // about the range and not about the path.
    let full = prepared_map(instance.id(), &instances);
    assert_eq!(full.range(), record.range());
    let safe_point = runtime.commit_safe_point(state).expect("a safe point");
    runtime
        .publish_exact_transcode(state, safe_point, &full, &instances, &evidence)
        .expect("the full-length map is published");
}

#[test]
fn lost_cas_callback_cannot_activate_lineage() {
    let (runtime, state, exact, _, map, _) = prepared_state();
    let version = runtime.published(state).expect("published");
    let before = runtime.active_numerics(state).expect("numerics");
    let first_lineage = NumericalLineage::exact()
        .with_lossy_step(
            StateRange::of(0, 16).expect("a range"),
            &contract(7, 100, 1_000, true),
        )
        .expect("a step");
    let second_lineage = NumericalLineage::exact()
        .with_lossy_step(
            StateRange::of(0, 16).expect("a range"),
            &contract(8, 250, 1_000, true),
        )
        .expect("a step");

    // Two preparations against the same generation. Both are invisible.
    let first = runtime
        .prepare_transition(transition(
            1,
            state,
            version,
            &exact,
            &map,
            &first_lineage,
            "one",
        ))
        .expect("prepared");
    let second = runtime
        .prepare_transition(transition(
            2,
            state,
            version,
            &exact,
            &map,
            &second_lineage,
            "two",
        ))
        .expect("prepared");
    let safe_point = runtime.commit_safe_point(state).expect("a safe point");

    // The first wins.
    let activation = runtime
        .activate_transition(first, safe_point)
        .expect("activated");
    let after_first = runtime.active_numerics(state).expect("numerics");
    assert_eq!(after_first.lineage_root(), activation.lineage_root().hash());

    // The second arrives afterwards — the callback of a compare-and-swap it already lost. It does
    // not activate anything, and the active lineage does not move.
    match runtime.activate_transition(second, safe_point) {
        Err(StateRefusal::LostMaintenanceRace {
            expected,
            published,
        }) => {
            assert_eq!(expected, before.generation());
            assert_eq!(published, after_first.generation());
        }
        other => panic!("a lost transition activated: {other:?}"),
    }
    let after_second = runtime.active_numerics(state).expect("numerics");
    assert_eq!(after_second, after_first, "the active lineage moved");

    // Its preparation is still there and still invisible, waiting for a collector — and collecting
    // it twice is not an error, which is what "idempotent" means for something a crash leaves
    // behind.
    assert_eq!(runtime.prepared_transitions(), Ok(1));
    assert_eq!(runtime.collect_prepared(second), Ok(true));
    assert_eq!(runtime.collect_prepared(second), Ok(false));
    assert_eq!(runtime.prepared_transitions(), Ok(0));
}

#[test]
fn transition_hash_covers_every_field_but_authorization() {
    let (runtime, state, exact, _, map, _) = prepared_state();
    let version = runtime.published(state).expect("published");
    let lineage = NumericalLineage::exact()
        .with_lossy_step(
            StateRange::of(0, 16).expect("a range"),
            &contract(7, 100, 1_000, true),
        )
        .expect("a step");
    let base = transition(1, state, version, &exact, &map, &lineage, "admission");
    let hash_of = |transition: &NumericalRepresentationTransition| {
        transition.admission_payload_hash().expect("a payload hash")
    };
    let baseline = hash_of(&base);

    // The authorization is not covered: the same body under another admission hashes the same.
    let other_admission = transition(
        1,
        state,
        version,
        &exact,
        &map,
        &lineage,
        "another-admission",
    );
    assert_eq!(hash_of(&other_admission), baseline);
    assert_ne!(
        other_admission.authorization(),
        base.authorization(),
        "the two admissions are actually different"
    );

    // Every other field is. One at a time, and each has to move the hash.
    let other_id = transition(2, state, version, &exact, &map, &lineage, "admission");
    assert_ne!(hash_of(&other_id), baseline, "the id is not covered");

    let other_lineage = NumericalLineage::exact()
        .with_lossy_step(
            StateRange::of(0, 16).expect("a range"),
            &contract(8, 400, 1_000, true),
        )
        .expect("a step");
    let other_numbers = transition(1, state, version, &exact, &map, &other_lineage, "admission");
    assert_ne!(
        hash_of(&other_numbers),
        baseline,
        "the lineage root and fingerprint are not covered"
    );

    let other_profile = profile("kv-int8", 1, &schema(), None, None);
    let other_source = transition(
        1,
        state,
        version,
        &other_profile,
        &map,
        &lineage,
        "admission",
    );
    assert_ne!(
        hash_of(&other_source),
        baseline,
        "the source is not covered"
    );

    // Structural: the body list and the excluded list are the whole struct, and the excluded list
    // is exactly one name. A field added to the body is hashed because the macro generates the
    // struct from the same list; a field added to the excluded list fails here.
    assert_eq!(
        NumericalRepresentationTransition::EXCLUDED_FIELDS,
        ["authorization"],
        "a field was excluded from the admission payload hash"
    );
    assert_eq!(
        NumericalRepresentationTransition::BODY_FIELDS.len(),
        14,
        "the body list changed; every field of it must be in the hash"
    );
    let source = code_only(include_str!("encoding/transition.rs"));
    // The struct exists once and only inside the macro. If it were declared outside one, a field
    // could be added to it without appearing in either list — which is exactly the mistake this
    // whole arrangement exists to prevent.
    let macro_start = source
        .find("macro_rules! transition {")
        .expect("the macro is here");
    let macro_end = source
        .find("transition! {")
        .expect("the invocation is here");
    let declarations: Vec<_> = source
        .match_indices("pub struct NumericalRepresentationTransition {")
        .collect();
    assert_eq!(
        declarations.len(),
        1,
        "the struct is declared more than once"
    );
    let at = declarations.first().map(|(index, _)| *index).unwrap_or(0);
    assert!(
        at > macro_start && at < macro_end,
        "the struct is declared outside the macro, so a field could be added outside both lists"
    );
    assert_eq!(
        source.matches("transition! {").count(),
        1,
        "there is more than one transition declaration"
    );

    // And the target version must be the source's expected version.
    assert!(matches!(
        NumericalRepresentationTransition::new(
            NumericalRepresentationTransitionId::new(3).expect("an id"),
            state,
            StateRepresentationRequirement::new(
                version,
                exact.reference().clone(),
                StateEncodingPhase::InUse,
                layout(),
                StateTierKind::DeviceLocal,
            ),
            tenta_core_types::WriterEpoch::from_raw(2),
            StepCommitAnchor::Previous {
                commit: tenta_core_types::StepCommitId::new(41).expect("a commit"),
                commit_hash: hash("source-commit"),
            },
            version.successor().expect("a successor"),
            map.clone(),
            lineage.root().expect("a root"),
            lineage.fingerprint().expect("a fingerprint"),
            StateErrorContractId::new(7).expect("an id"),
            hash("prepared-manifest"),
            None,
            StepDurabilityClass::DurableLocal,
            ProvisionalStateRefSet::of(Vec::new(), Vec::new(), Vec::new(), Vec::new())
                .expect("a ref set"),
            AdmissionToken::new(hash("admission")),
        ),
        Err(StateRefusal::TransitionVersionMismatch { .. })
    ));
}

// ---- the object set ------------------------------------------------------------------------------

fn object(
    kind: StateObjectKind,
    instance: &StateEncodingInstanceId,
    range: StateRange,
    label: &str,
) -> EncodedObjectRef {
    EncodedObjectRef::new(kind, instance.clone(), range, hash(label))
}

#[test]
fn object_set_rejects_missing_extra_duplicate_and_foreign() {
    let schema = schema();
    let kv = profile("kv-int8", 1, &schema, None, None);
    let entry = instance(&kv, "instance");
    let range = StateRange::of(0, 16).expect("a range");
    let scales = object(
        StateObjectKind::Sidecar(OutlierSidecarKind::Scales),
        entry.id(),
        range,
        "scales",
    );
    let codebook = object(
        StateObjectKind::Sidecar(OutlierSidecarKind::Codebook),
        entry.id(),
        range,
        "codebook",
    );
    let calibration = object(
        StateObjectKind::CalibrationResult,
        entry.id(),
        range,
        "calibration",
    );
    let decoder = object(
        StateObjectKind::DecoderMetadata,
        entry.id(),
        range,
        "decoder",
    );
    let primary = object(StateObjectKind::Primary, entry.id(), range, "primary");

    let manifest = StateEncodingInstanceManifest::new(
        entry.id().clone(),
        range,
        layout(),
        StateTierKind::DeviceLocal,
        MemorySpaceId::new(1).expect("a space"),
        vec![scales.clone(), codebook.clone()],
        Some(calibration.clone()),
        Some(decoder.clone()),
        NumericalLineage::exact().root().expect("a root"),
        Some(hash("error-proof")),
    )
    .expect("a manifest");
    let dependencies = manifest.dependencies().expect("dependencies");

    // The whole set: sealed, with a root.
    let whole = StateBlockObjectSet::seal(
        &manifest,
        primary.clone(),
        vec![scales.clone(), codebook.clone()],
        dependencies.clone(),
    )
    .expect("a set");
    assert_eq!(whole.sidecars().len(), 2);
    assert_eq!(whole.dependencies().len(), 2);

    // Missing: the manifest declares two sidecars and the set carries one. The primary is not
    // published, which is what "a primary without its full set is invisible" means in practice.
    assert!(matches!(
        StateBlockObjectSet::seal(
            &manifest,
            primary.clone(),
            vec![scales.clone()],
            dependencies.clone()
        ),
        Err(StateRefusal::ObjectSetMissingMember)
    ));

    // Extra: one the manifest does not declare.
    let rotation = object(
        StateObjectKind::Sidecar(OutlierSidecarKind::Rotation),
        entry.id(),
        range,
        "rotation",
    );
    assert!(matches!(
        StateBlockObjectSet::seal(
            &manifest,
            primary.clone(),
            vec![scales.clone(), codebook.clone(), rotation],
            dependencies.clone()
        ),
        Err(StateRefusal::ObjectSetExtraMember)
    ));

    // Duplicate: the same one twice.
    assert!(matches!(
        StateBlockObjectSet::seal(
            &manifest,
            primary.clone(),
            vec![scales.clone(), scales.clone()],
            dependencies.clone()
        ),
        Err(StateRefusal::ObjectSetDuplicate { .. })
    ));

    // Foreign: the right kind, from the neighbouring range. This is the one that would decode to
    // wrong numbers rather than to an error.
    let neighbour = StateRange::of(16, 32).expect("a range");
    let foreign = object(
        StateObjectKind::Sidecar(OutlierSidecarKind::Codebook),
        entry.id(),
        neighbour,
        "codebook",
    );
    assert!(matches!(
        StateBlockObjectSet::seal(
            &manifest,
            primary.clone(),
            vec![scales.clone(), foreign],
            dependencies.clone()
        ),
        Err(StateRefusal::ObjectSetForeignMember { .. })
    ));

    // And one from another instance entirely.
    let other_instance = instance(&kv, "other-instance");
    let other = object(
        StateObjectKind::Sidecar(OutlierSidecarKind::Codebook),
        other_instance.id(),
        range,
        "codebook",
    );
    assert!(matches!(
        StateBlockObjectSet::seal(
            &manifest,
            primary.clone(),
            vec![scales.clone(), other],
            dependencies.clone()
        ),
        Err(StateRefusal::ObjectSetForeignMember { .. })
    ));

    // A dependency that is not one is refused when it is built, not when it is used.
    assert!(matches!(
        StateObjectDependency::new(scales.clone()),
        Err(StateRefusal::ObjectSetForeignMember { .. })
    ));

    // Missing dependencies, with every sidecar present.
    assert!(matches!(
        StateBlockObjectSet::seal(&manifest, primary, vec![scales, codebook], Vec::new()),
        Err(StateRefusal::ObjectSetMissingMember)
    ));
}

#[test]
fn an_absent_selector_dimension_does_not_hash_like_a_present_one() {
    // The canonical hash exists to catch the policy edit that changed the answer and forgot to
    // move the version — `policy.rs` says so in its own words. Until 2026-08-25 it could not,
    // because absence was encoded as a sentinel *value* rather than as a tag: `""` for the
    // component and `u64::MAX` for the four numeric dimensions. Four of those six sentinels are
    // reachable, so `everything()` and `everything().with_block(u64::MAX)` produced byte-identical
    // bodies while being opposite rules — the first matches every context, the second matches
    // none. Narrowing a catch-all rule into a dead one was therefore invisible to the hash.
    //
    // `layer` and `head` are checked here too. They never collided, but only because they are
    // `u32` widened through `u64::from`, so `u64::MAX` was out of their reach — luck of a field
    // width, not a property, and it would have gone away the day either is widened.
    let schema = schema();
    let profile = profile("kv-hash", 1, &schema, None, None);

    let policy = |selector: StateEncodingSelector| {
        StateEncodingPolicy::new(
            StateEncodingPolicyId::new("kv").expect("a policy id"),
            1,
            vec![PolicyRule::new(
                selector,
                PolicyTarget::Profile(profile.reference().clone()),
                10,
            )],
            TieBreak::Refuse,
            &schema,
        )
        .expect("a policy")
        .canonical_hash()
        .expect("a hash")
    };

    let everything = policy(StateEncodingSelector::everything());

    for (dimension, sentinel) in [
        (
            "component",
            StateEncodingSelector::everything().with_component(""),
        ),
        (
            "layer",
            StateEncodingSelector::everything().with_layer(u32::MAX),
        ),
        (
            "head",
            StateEncodingSelector::everything().with_head(u32::MAX),
        ),
        (
            "token_range",
            StateEncodingSelector::everything()
                .with_token_range(StateRange::of(u64::MAX, u64::MAX).expect("a range")),
        ),
        (
            "block",
            StateEncodingSelector::everything().with_block(u64::MAX),
        ),
        (
            "minimum_age",
            StateEncodingSelector::everything().with_minimum_age(u64::MAX),
        ),
    ] {
        // The two selectors really are different rules, not two spellings of one. If this
        // stopped holding the hash assertion below would be meaningless.
        assert_eq!(
            sentinel.kinds().len(),
            1,
            "the `{dimension}` selector names no dimension, so there is nothing to distinguish"
        );

        assert_ne!(
            everything,
            policy(sentinel),
            "`everything()` and a selector whose `{dimension}` holds the sentinel value hash the \
             same, so a policy edit that narrows a catch-all rule into a dead one is invisible"
        );
    }
}

#[test]
fn two_sentinel_dimensions_do_not_hash_like_each_other() {
    // The tag has to be per field, not one flag for the whole selector: a single "some fields are
    // set" marker would still let two different dimensions carrying the same sentinel collapse
    // onto one another.
    let schema = schema();
    let profile = profile("kv-hash-pair", 1, &schema, None, None);

    let policy = |selector: StateEncodingSelector| {
        StateEncodingPolicy::new(
            StateEncodingPolicyId::new("kv").expect("a policy id"),
            1,
            vec![PolicyRule::new(
                selector,
                PolicyTarget::Profile(profile.reference().clone()),
                10,
            )],
            TieBreak::Refuse,
            &schema,
        )
        .expect("a policy")
        .canonical_hash()
        .expect("a hash")
    };

    assert_ne!(
        policy(StateEncodingSelector::everything().with_block(u64::MAX)),
        policy(StateEncodingSelector::everything().with_minimum_age(u64::MAX)),
        "a block selector and an age selector carrying the same number hash the same"
    );
}

// ---------------------------------------------------------------------------
// The arithmetic of the narrow state encodings, `TF-P02-067`
// ---------------------------------------------------------------------------

use crate::encoding::codec::{
    INT_BLOCK_ELEMENTS, INT4_BLOCK_BYTES, INT8_BLOCK_BYTES, NVFP4_BLOCK_ELEMENTS,
    decode_int4_block, decode_int4_row, decode_nvfp4_block, decode_nvfp4_row, e2m1_from_f32,
    e2m1_to_f32, e4m3_from_f32, e4m3_to_f32, e5m2_from_f32, e5m2_to_f32, encode_int4_block,
    encode_int4_row, encode_int8_block, encode_nvfp4_block, encode_nvfp4_row, f32_to_fp16,
    int4_row_bytes, int4_row_scale_offset, nvfp4_row_bytes, nvfp4_row_scale_offset,
};

/// A block whose values span three orders of magnitude and both signs, so a scale taken over the
/// wrong extreme or a nibble sign-extended the wrong way shows.
fn spread_block() -> [f32; INT_BLOCK_ELEMENTS] {
    let mut values = [0.0f32; INT_BLOCK_ELEMENTS];
    for (index, slot) in values.iter_mut().enumerate() {
        let magnitude = 0.011 * (1.0 + index as f32) * (1.0 + 0.37 * (index % 5) as f32);
        *slot = if index % 3 == 0 {
            -magnitude
        } else {
            magnitude
        };
    }
    values
}

#[test]
fn every_number_an_eight_bit_float_holds_names_itself_again() {
    // The round trip is the load-bearing property: a kernel that stores a code and reads it back
    // has to get the same code, or a cache drifts every time it is transcoded.
    for code in 0u8..=255 {
        for (name, decode, encode) in [
            (
                "e4m3",
                e4m3_to_f32 as fn(u8) -> Option<f32>,
                e4m3_from_f32 as fn(f32) -> u8,
            ),
            ("e5m2", e5m2_to_f32, e5m2_from_f32),
        ] {
            let Some(value) = decode(code) else {
                continue;
            };
            // Negative zero round-trips too, and only because the hardware said so:
            // `TF-P02-067`'s probe found this reference sending a negative value to positive zero
            // where `v_cvt_pk_fp8_f32` keeps the sign, so the tie between the two zeros is decided
            // by the sign of the value before parity is consulted.
            assert_eq!(
                encode(value),
                code,
                "{name} code {code:#04x} decoded to {value} and encoded back to {:#04x}",
                encode(value)
            );
        }
    }
}

#[test]
fn an_eight_bit_float_saturates_where_it_ends_rather_than_wrapping() {
    // `e4m3` ends at 448 and has no infinity; `e5m2` ends at 57344 and does. Neither may answer a
    // magnitude of the opposite sign, which is what a wrap would do.
    assert_eq!(e4m3_to_f32(0x7e), Some(448.0), "e4m3's largest finite");
    assert_eq!(e4m3_from_f32(1.0e9), 0x7e, "a huge positive saturates");
    assert_eq!(e4m3_from_f32(-1.0e9), 0xfe, "a huge negative saturates");
    assert_eq!(e5m2_to_f32(0x7b), Some(57344.0), "e5m2's largest finite");
    assert_eq!(
        e5m2_from_f32(1.0e9),
        0x7b,
        "a finite overflow does not become infinity"
    );
    assert_eq!(
        e5m2_to_f32(0x7c),
        Some(f32::INFINITY),
        "e5m2 spends the widest exponent on infinity"
    );
    assert_eq!(
        e5m2_from_f32(f32::INFINITY),
        0x7c,
        "infinity in, infinity out"
    );
    assert!(e4m3_to_f32(0x7f).is_none(), "e4m3's only not-a-number");
    assert!(
        e4m3_to_f32(e4m3_from_f32(f32::NAN)).is_none(),
        "NaN stays NaN"
    );
    assert!(
        e5m2_to_f32(e5m2_from_f32(f32::NAN)).is_none(),
        "NaN stays NaN"
    );
}

#[test]
fn the_four_bit_float_holds_exactly_the_values_its_format_names() {
    // `e2m1` is small enough to write down, so it is written down rather than derived: this is the
    // table `nvfp4` is built on and a kernel that unpacks it has to agree with these sixteen.
    let expected = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for (code, value) in expected.iter().copied().enumerate() {
        assert_eq!(
            e2m1_to_f32(code as u8),
            value,
            "e2m1 code {code} is not {value}"
        );
    }
    assert_eq!(e2m1_from_f32(1.2), 2, "1.2 rounds to 1.0");
    assert_eq!(e2m1_from_f32(1.3), 3, "1.3 rounds to 1.5");
    assert_eq!(e2m1_from_f32(100.0), 7, "a magnitude past six saturates");
    assert_eq!(e2m1_from_f32(-100.0), 15, "and so does a negative one");
    assert_eq!(e2m1_from_f32(1.25), 2, "a tie goes to the even code");
}

#[test]
fn an_eight_bit_block_is_read_by_the_decoder_the_references_already_trust() {
    // The layout is `Q8_0`'s so that this is possible: the encoder is new, the decoder is the one
    // the `ADR-0002` frozen tokens were measured through, and the two have to meet.
    let values = spread_block();
    let block = encode_int8_block(&values);
    assert_eq!(block.len(), INT8_BLOCK_BYTES);
    assert_eq!(block.len(), tenta_quant::Q8_0_BLOCK_BYTES);
    let registry =
        tenta_quant::NumericRegistry::with_standard_formats().expect("original registry");
    let id = tenta_quant::standard_alias(&registry, "gguf-q8-0").expect("Q8 ID");
    let storage = tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("Q8 body"))
        .expect("reference");
    let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
        blocks: 1,
        input_bytes: 34,
        output_elements: 32,
    });
    let mut output = [0_u32; INT_BLOCK_ELEMENTS];
    let decoded = tenta_quant::decode_block(
        &registry,
        &storage,
        tenta_quant::BlockInput {
            bytes: &block,
            offset: 0,
            order: tenta_quant::ScalarByteOrder::Little,
        },
        &mut output,
        &mut budget,
    )
    .expect("the block this encoder wrote is a Q8_0 block");
    let decoded: Vec<f32> = decoded.bits().iter().copied().map(f32::from_bits).collect();
    let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for (index, (want, got)) in values.iter().zip(decoded.iter()).enumerate() {
        assert!(
            (want - got).abs() <= scale * 0.5 + f32::EPSILON,
            "element {index}: {want} came back as {got}, further than half a step of {scale}"
        );
    }
}

#[test]
fn a_four_bit_block_round_trips_inside_half_a_step_of_its_own_scale() {
    let values = spread_block();
    let block = encode_int4_block(&values);
    assert_eq!(block.len(), INT4_BLOCK_BYTES);
    let decoded = decode_int4_block(&block);
    let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    assert!(scale > 0.0, "a block with values in it has a scale");
    for (index, (want, got)) in values.iter().zip(decoded.iter()).enumerate() {
        assert!(
            (want - got).abs() <= scale * 0.5 + f32::EPSILON,
            "element {index}: {want} came back as {got}, further than half a step of {scale}"
        );
        assert!(
            got.abs() <= scale * 7.0 + f32::EPSILON,
            "element {index}: {got} used a code outside the symmetric range"
        );
    }
}

#[test]
fn an_nvfp4_block_round_trips_inside_the_step_its_scale_names() {
    let mut values = [0.0f32; NVFP4_BLOCK_ELEMENTS];
    for (index, slot) in values.iter_mut().enumerate() {
        let magnitude = 0.031 * (1.0 + index as f32);
        *slot = if index % 4 == 0 {
            -magnitude
        } else {
            magnitude
        };
    }
    let block = encode_nvfp4_block(&values);
    let decoded = decode_nvfp4_block(&block);
    let scale = e4m3_to_f32(block[0]).expect("the scale of a block is a number");
    assert!(scale > 0.0, "a block with values in it has a scale");
    // `e2m1`'s widest step is from four to six, so half a step at the top is one whole scale.
    for (index, (want, got)) in values.iter().zip(decoded.iter()).enumerate() {
        assert!(
            (want - got).abs() <= scale + f32::EPSILON,
            "element {index}: {want} came back as {got}, further than a step of {scale}"
        );
    }
}

#[test]
fn a_block_of_nothing_encodes_to_nothing_in_every_narrow_form() {
    // A cache position nobody wrote is zero, and zero has to survive every encoding without a
    // scale of zero turning into a division or a not-a-number.
    let zeros = [0.0f32; INT_BLOCK_ELEMENTS];
    let registry =
        tenta_quant::NumericRegistry::with_standard_formats().expect("original registry");
    let id = tenta_quant::standard_alias(&registry, "gguf-q8-0").expect("Q8 ID");
    let storage = tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("Q8 body"))
        .expect("reference");
    let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
        blocks: 1,
        input_bytes: 34,
        output_elements: 32,
    });
    let mut output = [0_u32; INT_BLOCK_ELEMENTS];
    let encoded = encode_int8_block(&zeros);
    let decoded = tenta_quant::decode_block(
        &registry,
        &storage,
        tenta_quant::BlockInput {
            bytes: &encoded,
            offset: 0,
            order: tenta_quant::ScalarByteOrder::Little,
        },
        &mut output,
        &mut budget,
    )
    .expect("a zero block is still a block");
    for value in decoded.bits().iter().copied().map(f32::from_bits) {
        assert_eq!(value, 0.0, "an eight-bit block of zeros decoded to {value}");
    }
    for value in decode_int4_block(&encode_int4_block(&zeros)) {
        assert_eq!(value, 0.0, "a four-bit block of zeros decoded to {value}");
    }
    let narrow_zeros = [0.0f32; NVFP4_BLOCK_ELEMENTS];
    for value in decode_nvfp4_block(&encode_nvfp4_block(&narrow_zeros)) {
        assert_eq!(value, 0.0, "an nvfp4 block of zeros decoded to {value}");
    }
}

#[test]
fn a_half_precision_scale_names_itself_again() {
    // The scale of every block goes through this, so a code that does not survive the round trip is
    // a block whose values are all wrong by the same factor.
    for code in [
        0u16, 1, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0x8001, 0xbc00, 0xfbff,
    ] {
        let value = tenta_quant::fp16_to_f32(code);
        assert_eq!(
            f32_to_fp16(value),
            code,
            "half code {code:#06x} is {value} and encoded back to {:#06x}",
            f32_to_fp16(value)
        );
    }
    assert_eq!(f32_to_fp16(-0.0), 0x8000, "the sign of a zero survives");
    assert_eq!(
        f32_to_fp16(1.0e9),
        0x7bff,
        "an overflow saturates, not infinity"
    );
    assert_eq!(f32_to_fp16(-1.0e9), 0xfbff, "and so does a negative one");
}

#[test]
fn a_packed_row_is_its_blocks_moved_and_nothing_else() {
    let elements = 1_024;
    let values: Vec<f32> = (0..elements)
        .map(|index| {
            // A spread wide enough that consecutive blocks land on different scales, so a row that
            // put a scale under the wrong block would be seen to.
            let step = index as f32 - elements as f32 / 2.0;
            step * (1.0 + (index % 17) as f32) / 64.0
        })
        .collect();
    let row = encode_nvfp4_row(&values).expect("a thousand and twenty-four is sixty-four blocks");
    assert_eq!(
        row.len(),
        576,
        "five hundred and twelve nibble bytes and sixty-four scales"
    );
    assert_eq!(nvfp4_row_scale_offset(elements), Ok(512));
    for (index, chunk) in values
        .as_chunks::<NVFP4_BLOCK_ELEMENTS>()
        .0
        .iter()
        .enumerate()
    {
        let mut block = [0.0f32; NVFP4_BLOCK_ELEMENTS];
        block.copy_from_slice(chunk);
        let packed = encode_nvfp4_block(&block);
        assert_eq!(row[512 + index], packed[0], "block {index} keeps its scale");
        let at = index * 8;
        assert_eq!(
            &row[at..at + 8],
            &packed[1..],
            "block {index} keeps its nibbles"
        );
    }
    let read = decode_nvfp4_row(&row, elements).expect("the row it just wrote");
    let mut widened = Vec::with_capacity(elements);
    for chunk in values.as_chunks::<NVFP4_BLOCK_ELEMENTS>().0 {
        let mut block = [0.0f32; NVFP4_BLOCK_ELEMENTS];
        block.copy_from_slice(chunk);
        widened.extend_from_slice(&decode_nvfp4_block(&encode_nvfp4_block(&block)));
    }
    assert_eq!(read, widened, "and reads back exactly what its blocks hold");
}

#[test]
fn a_row_that_is_not_a_whole_number_of_blocks_is_refused() {
    assert!(nvfp4_row_bytes(1_000).is_err(), "not sixteen's multiple");
    assert!(nvfp4_row_bytes(0).is_err(), "a row of nothing is not a row");
    let short = vec![0u8; 575];
    assert!(
        decode_nvfp4_row(&short, 1_024).is_err(),
        "a row a byte short is refused rather than read past"
    );
}

#[test]
fn a_four_bit_row_costs_what_the_narrow_float_row_costs_and_holds_its_own_blocks() {
    let elements = 1_024;
    let values: Vec<f32> = (0..elements)
        .map(|index| {
            let step = index as f32 - elements as f32 / 2.0;
            step * (1.0 + (index % 23) as f32) / 128.0
        })
        .collect();
    assert_eq!(
        int4_row_bytes(elements),
        nvfp4_row_bytes(elements),
        "a coarser block under an exact scale and a finer block under a narrow one spend the same"
    );
    assert_eq!(int4_row_scale_offset(elements), Ok(512));
    let row = encode_int4_row(&values).expect("a thousand and twenty-four is thirty-two blocks");
    assert_eq!(row.len(), 576);
    for (index, chunk) in values
        .as_chunks::<INT_BLOCK_ELEMENTS>()
        .0
        .iter()
        .enumerate()
    {
        let mut block = [0.0f32; INT_BLOCK_ELEMENTS];
        block.copy_from_slice(chunk);
        let packed = encode_int4_block(&block);
        assert_eq!(
            &row[512 + index * 2..512 + index * 2 + 2],
            &packed[..2],
            "block {index} keeps its half-precision scale"
        );
        let at = index * (INT_BLOCK_ELEMENTS / 2);
        assert_eq!(
            &row[at..at + INT_BLOCK_ELEMENTS / 2],
            &packed[2..],
            "block {index} keeps its nibbles"
        );
    }
    let read = decode_int4_row(&row, elements).expect("the row it just wrote");
    let mut widened = Vec::with_capacity(elements);
    for chunk in values.as_chunks::<INT_BLOCK_ELEMENTS>().0 {
        let mut block = [0.0f32; INT_BLOCK_ELEMENTS];
        block.copy_from_slice(chunk);
        widened.extend_from_slice(&decode_int4_block(&encode_int4_block(&block)));
    }
    assert_eq!(read, widened);
}

#[test]
fn a_uniform_grid_breaks_its_ties_toward_the_even_code() {
    // A block whose scale is exactly one: its peak is the largest code, so every midpoint of the
    // grid is a midpoint of the block, and the tie rule is the whole answer.
    let mut values = [0.0f32; INT_BLOCK_ELEMENTS];
    values[0] = 7.0;
    for (step, slot) in values.iter_mut().enumerate().skip(1).take(7) {
        *slot = step as f32 - 0.5;
    }
    let read = decode_int4_block(&encode_int4_block(&values));
    let wanted = [0.0f32, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0];
    for (index, want) in wanted.iter().copied().enumerate() {
        assert_eq!(
            read[index + 1],
            want,
            "the midpoint {} rounds to the even code",
            index as f32 + 0.5
        );
    }
}

// ---- the resident cache's own profiles, `TF-P02-067` ----

fn resident_numerics() -> NumericRegistry {
    NumericRegistry::with_standard_formats().expect("the standard formats")
}

/// **Every profile registers, resolves, and its body is the body its hash names.**
///
/// `resolve` compares the whole reference and then re-digests the body, so a profile that
/// registered under one hash and answers with another fails here rather than in a planner.
#[test]
fn every_resident_profile_resolves_through_the_registry() {
    let registry = resident_numerics();
    let held = resident::ResidentEncodings::build(&registry).expect("the resident profiles");
    assert_eq!(held.len(), resident::KEYS.len() + resident::VALUES.len());
    for (keys, values) in [("fp16", "fp16"), ("int4", "fp16"), ("int4", "fp8-e4m3")] {
        let (key, value) = held.resolve(keys, values).expect("a registered pair");
        assert_eq!(
            key.reference().version(),
            resident::RESIDENT_PROFILE_VERSION
        );
        assert_eq!(
            value.reference().version(),
            resident::RESIDENT_PROFILE_VERSION
        );
        key.admit_body_hash().expect("the key's body is its body");
        value
            .admit_body_hash()
            .expect("the value's body is its body");
    }
}

/// A format this runtime holds no profile for is a refusal, never a fallback.
#[test]
fn a_format_with_no_profile_is_refused_rather_than_substituted() {
    let registry = resident_numerics();
    let held = resident::ResidentEncodings::build(&registry).expect("the resident profiles");
    for (keys, values) in [("nvfp4", "fp16"), ("fp16", "nvfp4"), ("int8", "int8")] {
        let refusal = held.resolve(keys, values);
        assert!(
            refusal.is_err(),
            "{keys}/{values} has no profile here and must not resolve to one"
        );
    }
}

/// **A lossy profile promises something, and a lossless one promises nothing because it loses
/// nothing.** The first is chapter 17.3's rule and `StateEncodingProfile::new` enforces it; this
/// says the numbers on this side of the boundary are the ones the card measured.
#[test]
fn every_lossy_profile_carries_a_measured_error_contract() {
    let registry = resident_numerics();
    let held = resident::ResidentEncodings::build(&registry).expect("the resident profiles");
    for entry in resident::KEYS.iter().chain(resident::VALUES.iter()) {
        let profile = held.profile_named(entry).expect("a registered profile");
        let contract = profile.error_contract();
        assert_eq!(
            contract.is_some(),
            entry.limit != 0,
            "{} carries a contract exactly when it may lose something",
            entry.profile
        );
        assert!(
            !entry.measured.is_empty(),
            "{} has to say where its numbers come from",
            entry.profile
        );
        if let Some(contract) = contract {
            assert_eq!(contract.step_budget().unit(), ErrorUnit::RelativeError);
            assert!(contract.step_budget().parts_per_million() <= entry.limit);
        }
    }
}

/// Two profiles cannot share a contract identifier by accident.
#[test]
fn every_contract_identifier_is_its_own() {
    let mut seen = Vec::new();
    for entry in resident::KEYS.iter().chain(resident::VALUES.iter()) {
        let identifier = resident::ResidentEncodings::identifier(entry.profile);
        assert!(
            !seen.contains(&identifier),
            "{} shares a contract identifier with another profile",
            entry.profile
        );
        seen.push(identifier);
    }
}

/// **The storage a profile names is a storage format this workspace registered.**
///
/// The same rule the backend's catalogue holds itself to, on the other side of the boundary:
/// the two lists name the same formats because both resolve through `tenta-quant`, and neither
/// is allowed a spelling of its own.
#[test]
fn every_storage_alias_is_a_registered_storage_format() {
    let registry = resident_numerics();
    for entry in resident::KEYS.iter().chain(resident::VALUES.iter()) {
        let alias = tenta_quant::standard_alias(&registry, entry.storage)
            .unwrap_or_else(|error| panic!("{} does not resolve: {error:?}", entry.storage));
        let resolved = registry.resolve(&alias).expect("a registered entry");
        let tenta_quant::SemanticBody::NumericFormat(format) = resolved.body() else {
            panic!("{} is not a numeric format", entry.storage);
        };
        assert!(
            format.roles().contains(tenta_quant::NumericRole::Storage),
            "{} does not declare the storage role",
            entry.storage
        );
    }
}
