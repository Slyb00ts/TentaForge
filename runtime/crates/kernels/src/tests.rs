// =============================================================================
// File: tests.rs
// Description: The card's acceptance criteria as tests, plus the structural checks that read this
//              crate's own source.
// Example: cargo test -p tenta-kernels
// =============================================================================

use crate::abi::{
    AbiKind, AdapterAbiVersion, GraphAbiVersion, KernelAbiVersion, StateAbiVersion, VersionRange,
};
use crate::cluster::accept_shared;
use crate::codegen::{
    CodegenArtifactDescriptor, RelocationKind, RelocationRecord, RelocationTable,
};
use crate::cost::{CostComponent, KernelCostEstimate, KernelCostModel, RegionCostAccount};
use crate::cpu::{CodePermissions, CpuAotKernel, CpuJitKernel, JitPolicy, WritableCode};
use crate::error::{
    ArtifactRefusal, KernelRefusal, KeyDefect, UnsupportedKernelReason, VariantSubject,
};
use crate::fixture::{Fixture, KeyedDigestVerifier, RefusingVerifier, domain_hash, fixture_hash};
use crate::kernel::{Kernel, LaunchContext};
use crate::key::{KernelKey, KernelKeyDraft, KeyField, RegionOperation};
use crate::module_cache::{
    DriverVersion, FinalModule, FinalModuleCache, FinalModuleKey, JitLinkOptions,
};
use crate::npu::{
    ArtifactSourceClass, LivePlatform, NpuArtifactManifest, NpuArtifactSource, ProducerIdentity,
};
use crate::registry::KernelRegistry;
use crate::store::{ArtifactStore, payload_checksum};
use crate::support::{
    RequiredTransform, SupportResult, TransformKind, UnsupportReason, UnsupportedContext,
};
use crate::target::{ModuleFormat, TargetClass, TargetDescriptor};
use crate::trust::{
    AdmissionContext, AlgorithmPolicy, CveFinding, CveSbomGate, NoSecureClock, ProvisionedClock,
    RevocationEpoch, SecureTimestamp, TrustClause, TrustRoot, TrustStore,
};
use std::sync::Arc;
use tenta_core_types::CapabilitySet;
use tenta_device::identity::{AdapterInstanceId, AdapterPathId, AdapterPathKind};
use tenta_ir::{RegionId, TargetDialect};
use tenta_memory::{EventId, PhysicalLayout};
use tenta_plan::{CostUnits, RegionCost};
use tenta_quant::{ExecutionMode, ShapeClassId};

fn fixture() -> Fixture {
    Fixture::new().expect("fixture")
}

// ---- key variation -----------------------------------------------------------------------------

/// The baseline key, with exactly one field changed.
///
/// One function, ten arms, no wildcard: a field added to `KeyField::ALL` without a variation here
/// stops compiling, which is what keeps the per-field tests honest as the key grows.
fn varied(fixture: &Fixture, field: KeyField) -> KernelKey {
    let base = fixture.key().expect("base key");
    let mut draft = KernelKeyDraft {
        op: base.op().clone(),
        input_types: base.input_types().to_vec(),
        output_types: base.output_types().to_vec(),
        layouts: base.layouts().to_vec(),
        quant: base.quant().cloned(),
        state_access: base.state_access().to_vec(),
        target: base.target().clone(),
        required_capabilities: base.required_capabilities().clone(),
        shape_class: base.shape_class().clone(),
        execution_mode: base.execution_mode(),
    };
    match field {
        KeyField::Op => {
            draft.op = RegionOperation::new(vec![fixture.rms_norm.clone()], &fixture.registry)
                .expect("one-op signature")
        }
        KeyField::InputTypes => {
            draft.input_types = vec![fixture.fp16().expect("fp16")];
        }
        KeyField::OutputTypes => {
            draft.output_types = vec![fixture.fp16().expect("fp16")];
        }
        KeyField::Layouts => {
            draft.layouts = vec![PhysicalLayout {
                byte_length: 8192,
                ..fixture.layout(4096)
            }];
        }
        KeyField::Quant => {
            draft.quant = Some(fixture.quant.clone());
        }
        KeyField::StateAccess => {
            draft.state_access = vec![fixture.access_profile("kv-at-rest").expect("profile")];
        }
        KeyField::Target => {
            draft.target = TargetClass::new(
                TargetDialect::NpuGraph,
                AdapterPathKind::new("native-amdxdna", 1).expect("kind"),
            );
        }
        KeyField::RequiredCapabilities => {
            let mut capabilities = CapabilitySet::new();
            capabilities.declare(fixture.capability("wmma", 2).expect("capability"));
            draft.required_capabilities = capabilities;
        }
        KeyField::ShapeClass => {
            draft.shape_class = ShapeClassId::new("prefill-512").expect("class");
        }
        KeyField::ExecutionMode => {
            draft.execution_mode = ExecutionMode::Fast;
        }
    }
    KernelKey::new(draft, &fixture.registry).expect("varied key")
}

fn registry_holding(fixture: &Fixture, key: KernelKey) -> KernelRegistry {
    let mut registry = KernelRegistry::new();
    registry
        .register(Arc::new(
            fixture
                .kernel(
                    key,
                    SupportResult::Supported,
                    KernelCostEstimate::of_compute(CostUnits::new(10)),
                    ArtifactSourceClass::RuntimeEmitted,
                )
                .expect("kernel"),
        ))
        .expect("registration");
    registry
}

#[test]
fn missing_kernel_returns_unsupported() {
    let fixture = fixture();
    let registry = registry_holding(&fixture, fixture.key().expect("base"));
    for field in KeyField::ALL {
        let key = varied(&fixture, field);
        let answer = registry.select(&key);
        match answer {
            Err(KernelRefusal::UnsupportedKernel {
                key: refused,
                reason,
            }) => {
                assert_eq!(*refused, key, "{field} refusal names another key");
                assert_eq!(
                    reason,
                    UnsupportedKernelReason::NoRegisteredVariant,
                    "{field} refused for the wrong reason"
                );
            }
            other => panic!("{field}: expected UnsupportedKernel, got {other:?}"),
        }
    }
    assert_eq!(KeyField::ALL.len(), 10);
}

#[test]
fn no_approximate_key_match() {
    let fixture = fixture();
    let registry = registry_holding(&fixture, fixture.key().expect("base"));
    // The card's six: dtype alone, layout alone, shape class alone, quant spec alone, state access
    // profile alone, capability mask alone. Each differs from the registered key in exactly one
    // field, and each is refused.
    let cases = [
        KeyField::InputTypes,
        KeyField::Layouts,
        KeyField::ShapeClass,
        KeyField::Quant,
        KeyField::StateAccess,
        KeyField::RequiredCapabilities,
    ];
    for field in cases {
        let key = varied(&fixture, field);
        assert!(
            matches!(
                registry.select(&key),
                Err(KernelRefusal::UnsupportedKernel { .. })
            ),
            "{field}: a key differing only here was answered"
        );
        assert!(
            registry
                .legal_candidates(&key)
                .expect("candidates")
                .is_empty(),
            "{field}: a candidate was offered for a key with no exact match"
        );
    }
    // And the registered key itself still hits, so the six above are not refused by accident.
    assert!(registry.select(&fixture.key().expect("base")).is_ok());
}

#[test]
fn no_silent_fallback_path() {
    // Structural. The registry's lookup and the selector's decision are read as text, because the
    // property is "there is no branch that answers with something other than the exact hit", and a
    // value test can only show that the branches which exist did not fire.
    let registry = include_str!("registry.rs");
    let lookup = registry
        .split_once("pub fn select(&self, key: &KernelKey)")
        .expect("select is present")
        .1
        .split_once("\n    }")
        .expect("select ends")
        .0;
    assert_eq!(
        lookup.matches("Ok(").count(),
        1,
        "select has more than one way to answer"
    );
    assert!(!lookup.contains("nearest"));
    assert!(!lookup.contains("unwrap_or"));
    assert!(!lookup.contains("or_else"));
    for forbidden in [
        "fallback",
        "approximate",
        "closest",
        "similar",
        "compatible",
    ] {
        assert!(
            !registry.to_lowercase().contains(&format!("fn {forbidden}")),
            "the registry defines a {forbidden} lookup"
        );
    }

    let selection = include_str!("selection.rs");
    let decide = selection
        .split_once("pub(crate) fn decide(")
        .expect("decide is present")
        .1
        .split_once("\n    }")
        .expect("decide ends")
        .0;
    assert_eq!(
        decide.matches("Ok(SelectedRegion").count(),
        1,
        "decide has more than one way to answer with a selection"
    );
    // The sink adapter must not manufacture an answer where `decide` refused.
    let sink = selection
        .split_once("fn offer_region(")
        .expect("offer_region is present")
        .1;
    assert!(
        !sink.contains("SelectedRegion::new"),
        "the sink builds a selection of its own"
    );
}

#[test]
fn support_result_carries_reason() {
    let supported = SupportResult::Supported;
    let transformed = SupportResult::SupportedWithTransform(RequiredTransform::new(
        TransformKind::LayoutRewrite,
        KernelCostEstimate::zero().with(CostComponent::Conversion, CostUnits::new(7)),
    ));
    let refused = SupportResult::Unsupported(UnsupportedContext::new(
        KeyField::Layouts,
        UnsupportReason::OutsideImplementedSet,
    ));

    assert!(supported.admits() && transformed.admits() && !refused.admits());
    // The two yeses are distinguishable, which is the half a boolean loses.
    assert!(supported.transform().is_none());
    assert_eq!(
        transformed.transform().map(RequiredTransform::kind),
        Some(TransformKind::LayoutRewrite)
    );
    assert_ne!(supported, transformed);
    // The no carries its field and its cause.
    let reason = refused.refusal().expect("a reason");
    assert_eq!(reason.field(), KeyField::Layouts);
    assert_eq!(reason.reason(), UnsupportReason::OutsideImplementedSet);
    assert_eq!(reason.to_string(), "layouts: outside-implemented-set");
}

#[test]
fn a_transform_a_kernel_needs_is_paid_for() {
    // The transform's cost is not decoration: it is added to the estimate the account totals.
    let model = KernelCostModel::uniform();
    let base = KernelCostEstimate::of_compute(CostUnits::new(100));
    let transform = KernelCostEstimate::zero().with(CostComponent::Conversion, CostUnits::new(31));
    let with_transform = base.add(&transform).expect("sum");
    assert_eq!(
        model.evaluate(&with_transform).expect("total").get()
            - model.evaluate(&base).expect("total").get(),
        31
    );
}

#[test]
fn cost_model_distinguishes_every_component() {
    let model = KernelCostModel::uniform();
    let zero = RegionCost::default();
    let baseline = RegionCostAccount::new(zero, KernelCostEstimate::zero());
    let baseline_total = model.evaluate_account(&baseline).expect("total");
    let mut seen = Vec::new();
    for component in CostComponent::ALL {
        let account = RegionCostAccount::new(
            zero,
            KernelCostEstimate::zero().with(component, CostUnits::new(1)),
        );
        let total = model.evaluate_account(&account).expect("total");
        assert_ne!(
            total, baseline_total,
            "{component} does not change the estimate"
        );
        seen.push(component);
    }
    assert_eq!(seen.len(), 13);
    // Pairwise: two regions differing only in which component carries the unit are still one
    // number under a uniform model, so the distinguishing part is the account, not the total.
    for component in CostComponent::ALL {
        let account = RegionCostAccount::new(
            zero,
            KernelCostEstimate::zero().with(component, CostUnits::new(5)),
        );
        assert_eq!(account.kernel().component(component), CostUnits::new(5));
        for other in CostComponent::ALL {
            if other != component {
                assert_eq!(account.kernel().component(other), CostUnits::ZERO);
            }
        }
    }
}

#[test]
fn every_cost_component_declares_whether_a_plan_can_hold_it() {
    let mapped: Vec<_> = CostComponent::ALL
        .into_iter()
        .filter(|component| component.plan_site().is_some())
        .collect();
    assert_eq!(mapped.len(), 5, "the plan's cost has five homes, not more");
    let account = RegionCostAccount::new(
        RegionCost::default(),
        CostComponent::ALL
            .into_iter()
            .fold(KernelCostEstimate::zero(), |estimate, component| {
                estimate.with(component, CostUnits::new(1))
            }),
    );
    let projected = account.projected().expect("projection");
    // The five that map are added; the eight that do not are not folded into a field that would
    // then mean two things.
    assert_eq!(projected.compute, CostUnits::new(1));
    assert_eq!(projected.memory_movement, CostUnits::new(1));
    assert_eq!(projected.layout_transform, CostUnits::new(1));
    assert_eq!(projected.device_transfer, CostUnits::new(1));
    assert_eq!(projected.synchronization, CostUnits::new(1));
    assert_eq!(account.unprojected().len(), 8);
    for (_, units) in account.unprojected() {
        assert_eq!(units, CostUnits::new(1));
    }
}

#[test]
fn the_neighbourhood_is_part_of_every_total() {
    let model = KernelCostModel::uniform();
    let kernel = KernelCostEstimate::of_compute(CostUnits::new(10));
    let bare = RegionCostAccount::new(RegionCost::default(), kernel);
    let with_neighbours = RegionCostAccount::new(
        RegionCost {
            layout_transform: CostUnits::new(7),
            device_transfer: CostUnits::new(11),
            ..RegionCost::default()
        },
        kernel,
    );
    assert_eq!(
        model.evaluate_account(&bare).expect("total"),
        CostUnits::new(10)
    );
    assert_eq!(
        model.evaluate_account(&with_neighbours).expect("total"),
        CostUnits::new(28)
    );
}

#[test]
fn a_cost_that_does_not_fit_is_a_refusal() {
    let model = KernelCostModel::uniform();
    let estimate = KernelCostEstimate::zero()
        .with(CostComponent::Compute, CostUnits::new(u64::MAX))
        .with(CostComponent::Memory, CostUnits::new(u64::MAX));
    assert!(matches!(
        model.evaluate(&estimate),
        Err(KernelRefusal::CostOverflow { .. })
    ));
}

// ---- registration ------------------------------------------------------------------------------

#[test]
fn a_refused_registration_installs_nothing() {
    let fixture = fixture();
    let key = fixture.key().expect("key");
    let mut registry = registry_holding(&fixture, key.clone());
    let before = registry.len();
    let original = registry
        .select(&key)
        .expect("original")
        .descriptor()
        .version()
        .version();
    let refused = registry.register(Arc::new(
        fixture
            .kernel(
                key.clone(),
                SupportResult::Supported,
                KernelCostEstimate::zero(),
                ArtifactSourceClass::DriverCompiled,
            )
            .expect("second kernel"),
    ));
    assert!(matches!(
        refused,
        Err(KernelRefusal::DuplicateKernel { .. })
    ));
    assert_eq!(
        registry.len(),
        before,
        "a refused registration changed the count"
    );
    assert_eq!(
        registry
            .select(&key)
            .expect("original")
            .descriptor()
            .source_class(),
        ArtifactSourceClass::RuntimeEmitted,
        "a refused registration replaced the entry"
    );
    assert_eq!(
        registry
            .select(&key)
            .expect("original")
            .descriptor()
            .version()
            .version(),
        original
    );
}

#[test]
fn the_key_is_read_off_the_kernel_not_supplied_beside_it() {
    // Structural: `register` takes one argument and it is the kernel.
    let source = include_str!("registry.rs");
    let signature = source
        .split_once("pub fn register(")
        .expect("register is present")
        .1
        .split_once(')')
        .expect("signature ends")
        .0;
    assert!(!signature.contains("KernelKey"), "register takes a key");
    assert!(signature.contains("kernel: Arc<dyn Kernel>"));
    // And the value half: the entry is filed under the descriptor's own key.
    let fixture = fixture();
    let key = fixture.key().expect("key");
    let registry = registry_holding(&fixture, key.clone());
    let entry = registry.select(&key).expect("hit");
    assert_eq!(entry.key(), entry.descriptor().key());
}

// ---- codegen descriptor ------------------------------------------------------------------------

#[test]
fn codegen_descriptor_fields_match_cache_key() {
    // Chapter 13's list, transcribed from the chapter rather than from the struct.
    const CHAPTER_13: [&str; 11] = [
        "emitter_version",
        "source_ir_hash",
        "target",
        "module_format",
        "instruction_set_version",
        "kernel_abi",
        "relocations",
        "required_capabilities",
        "resource_usage",
        "compile_options",
        "verification",
    ];
    assert_eq!(CodegenArtifactDescriptor::FIELD_NAMES, CHAPTER_13);

    // Structural: one list, one macro invocation, and the encoder is generated from it.
    let source = include_str!("codegen.rs");
    assert_eq!(
        source.matches("codegen_fields! {").count(),
        1,
        "there is a second field list"
    );
    let after_macro = source
        .split_once("codegen_fields! {")
        .expect("the invocation is present")
        .1;
    assert!(
        !after_macro.contains("pub struct CodegenArtifactDescriptor {"),
        "the struct is written by hand somewhere"
    );
    assert_eq!(
        source
            .matches("pub struct CodegenArtifactDescriptor {")
            .count(),
        1,
        "the struct exists outside the one macro"
    );
    for field in CHAPTER_13 {
        assert!(
            source.contains(&format!("{field}:")),
            "{field} is not in the one list"
        );
    }

    // Value: each of the eleven moves the key.
    let fixture = fixture();
    let base = fixture.codegen().expect("descriptor");
    let base_key = base.cache_key().expect("key");
    let mut variations = Vec::new();
    for field in CHAPTER_13 {
        let mut draft = fixture.codegen_draft().expect("draft");
        match field {
            "emitter_version" => {
                draft.emitter_version = crate::codegen::EmitterVersion::new(
                    tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                    4,
                )
            }
            "source_ir_hash" => draft.source_ir_hash = fixture_hash("other-ir").expect("hash"),
            "target" => {
                draft.target = TargetDescriptor::new(
                    fixture.target().expect("class"),
                    "gfx1200",
                    CapabilitySet::new(),
                )
                .expect("target")
            }
            "module_format" => draft.module_format = ModuleFormat::Cubin,
            "instruction_set_version" => {
                draft.instruction_set_version = crate::target::InstructionSetVersion::new(12, 0, 2)
            }
            "kernel_abi" => draft.kernel_abi = KernelAbiVersion::new(7),
            "relocations" => {
                draft.relocations = RelocationTable::of(vec![RelocationRecord {
                    kind: RelocationKind::Absolute64,
                    patch_offset: 0,
                    target_offset: 0,
                }])
            }
            "required_capabilities" => {
                let mut capabilities = CapabilitySet::new();
                capabilities.declare(fixture.capability("wmma", 1).expect("capability"));
                draft.required_capabilities = capabilities;
            }
            "resource_usage" => draft.resource_usage.vector_registers = 128,
            "compile_options" => {
                draft.compile_options = crate::codegen::CompileOptions::none().set(
                    tenta_quant::SemanticName::new("opt").expect("name"),
                    tenta_quant::SemanticName::new("fast").expect("name"),
                )
            }
            "verification" => {
                draft.verification = crate::codegen::VerificationRecord::new(
                    tenta_quant::SemanticName::new("code-object-contract").expect("name"),
                    2,
                    fixture_hash("verdict").expect("hash"),
                )
            }
            other => panic!("no variation for {other}"),
        }
        let varied = CodegenArtifactDescriptor::new(draft).expect("varied descriptor");
        let key = varied.cache_key().expect("key");
        assert_ne!(key, base_key, "{field} does not move the cache key");
        variations.push(key);
    }
    for (at, key) in variations.iter().enumerate() {
        for (other, second) in variations.iter().enumerate() {
            if at != other {
                assert_ne!(key, second, "two variations collide");
            }
        }
    }
}

#[test]
fn an_intermediate_module_carries_no_relocations() {
    let fixture = fixture();
    let mut draft = fixture.codegen_draft().expect("draft");
    draft.module_format = ModuleFormat::Ptx;
    draft.relocations = RelocationTable::of(vec![RelocationRecord {
        kind: RelocationKind::Absolute64,
        patch_offset: 0,
        target_offset: 0,
    }]);
    // Its own clause, not the out-of-bounds one: an operator counting refusals by clause must not
    // count "the driver has not linked this yet" as "a patch site runs past the payload".
    assert!(matches!(
        CodegenArtifactDescriptor::new(draft),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::IntermediateModuleDeclaresRelocations { declared: 1 })
    ));
}

#[test]
fn a_relocation_outside_the_payload_is_refused() {
    let table = RelocationTable::of(vec![RelocationRecord {
        kind: RelocationKind::Absolute64,
        patch_offset: 120,
        target_offset: 0,
    }]);
    assert!(table.validate(128).is_ok());
    assert!(matches!(
        table.validate(124),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::RelocationOutOfBounds { at: 0 })
    ));
    let overflowing = RelocationTable::of(vec![RelocationRecord {
        kind: RelocationKind::Absolute64,
        patch_offset: u64::MAX,
        target_offset: 0,
    }]);
    assert!(overflowing.validate(u64::MAX).is_err());
}

// ---- artifacts ---------------------------------------------------------------------------------

fn admitted(fixture: &Fixture, payload: &[u8]) -> crate::trust::AdmittedArtifact {
    let manifest = NpuArtifactManifest::seal(
        fixture
            .manifest_body(
                payload,
                NpuArtifactSource::RuntimeEmitted(ProducerIdentity::new(
                    tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                    3,
                )),
            )
            .expect("body"),
    )
    .expect("manifest");
    let clock = ProvisionedClock::at(SecureTimestamp::from_seconds(1_000));
    let verifier = KeyedDigestVerifier;
    let mut store = TrustStore::provisioned(
        1,
        AlgorithmPolicy::admitting_nothing(128).admit(&fixture.algorithm().expect("algorithm")),
        CveSbomGate::new(7, true),
        RevocationEpoch::new(9),
        &clock,
        &verifier,
    );
    store
        .admit(
            &manifest,
            &AdmissionContext::strict(fixture_hash("binding-schema").expect("hash")),
        )
        .expect("admitted")
}

#[test]
fn corrupt_artifact_not_loaded() {
    let fixture = fixture();
    let payload = b"code-object-bytes".to_vec();
    let descriptor = fixture.codegen().expect("descriptor");
    let key = descriptor.cache_key().expect("key");
    let record = admitted(&fixture, &payload);

    // 1. A checksum that does not match what the manifest declares.
    let store = ArtifactStore::new();
    let mut staging = store.stage(&descriptor).expect("staging");
    staging.write(b"code-object-byteX");
    assert!(matches!(
        staging.clone().seal(payload.len() as u64, &payload_checksum(&payload).expect("hash")),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::PayloadChecksumMismatch)
    ));

    // 2. A truncated payload.
    let mut short = store.stage(&descriptor).expect("staging");
    short.write(b"code-object");
    assert!(matches!(
        short.seal(payload.len() as u64, &payload_checksum(&payload).expect("hash")),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::PayloadTruncated { .. })
    ));

    // 3. A payload published correctly, then loaded against a manifest that describes another one.
    let mut good = store.stage(&descriptor).expect("staging");
    good.write(&payload);
    let sealed = good
        .seal(
            payload.len() as u64,
            &payload_checksum(&payload).expect("hash"),
        )
        .expect("sealed");
    store.publish(sealed).expect("published");
    let other = admitted(&fixture, b"another-object");
    assert!(matches!(
        store.load(&key, &other),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::PayloadTruncated { .. } | ArtifactRefusal::PayloadChecksumMismatch)
    ));
    // And the correct manifest loads it.
    assert_eq!(store.load(&key, &record).expect("loaded").bytes(), payload);
}

#[test]
fn artifact_write_is_atomic() {
    let fixture = fixture();
    let descriptor = fixture.codegen().expect("descriptor");
    let key = descriptor.cache_key().expect("key");
    let store = Arc::new(ArtifactStore::new());
    let payload: Vec<u8> = (0..64_u32).map(|byte| byte as u8).collect();
    let checksum = payload_checksum(&payload).expect("checksum");

    // A staging that is never published is never visible. This is the interrupted write: the
    // process wrote half the bytes and stopped.
    let mut abandoned = store.stage(&descriptor).expect("staging");
    abandoned.write(&payload[..32]);
    assert_eq!(abandoned.written(), 32);
    drop(abandoned);
    assert!(!store.contains(&key), "an abandoned staging became visible");

    // A reader racing a writer sees either nothing or the whole thing, never a prefix.
    //
    // Two things make this deterministic rather than hopeful, and both are about the construction
    // rather than about the scheduler. The barrier holds the writer until the reader has read at
    // least once, so the race window really is a window. And the reader stops on its own first
    // *whole* read instead of on a flag the writer sets after a fixed number of yields: a
    // publication is permanent, so a reader that keeps looking is guaranteed to see it, whereas a
    // reader stopped by the writer could be descheduled across the whole window and count nothing
    // — which is what happened about once in twelve whole-workspace runs, where a dozen test
    // binaries compete for cores. The deadline is only there so a store that never publishes
    // fails the assertion instead of hanging the suite.
    let started = Arc::new(std::sync::Barrier::new(2));
    let reader = {
        let store = Arc::clone(&store);
        let started = Arc::clone(&started);
        let key = key.clone();
        let record = admitted(&fixture, &payload);
        std::thread::spawn(move || {
            let mut partial = 0_u32;
            let mut whole = 0_u32;
            let mut missing = 0_u32;
            let mut announced = false;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            loop {
                match store.load(&key, &record) {
                    Ok(artifact) => {
                        if artifact.len() == 64 {
                            whole += 1;
                        } else {
                            partial += 1;
                        }
                    }
                    Err(KernelRefusal::ArtifactNotPublished) => missing += 1,
                    Err(other) => panic!("reader saw {other:?}"),
                }
                if !announced {
                    announced = true;
                    started.wait();
                }
                if whole > 0 || std::time::Instant::now() >= deadline {
                    break;
                }
                std::thread::yield_now();
            }
            (partial, whole, missing)
        })
    };
    started.wait();
    let mut staging = store.stage(&descriptor).expect("staging");
    for chunk in payload.chunks(4) {
        staging.write(chunk);
        std::thread::yield_now();
    }
    let sealed = staging.seal(64, &checksum).expect("sealed");
    store.publish(sealed).expect("published");
    let (partial, whole, missing) = reader.join().expect("reader");
    assert_eq!(partial, 0, "a reader saw a partial artifact");
    // The two halves the card claims, and they are about observations rather than about an empty
    // loop: the concurrent reader saw the whole artifact at least once, and never a prefix.
    assert!(
        whole > 0,
        "the concurrent reader never observed the published artifact ({missing} reads found \
         nothing)"
    );
    // The reader's first read happened before the writer staged anything, so at least one read
    // found nothing. That is the other end of the window, asserted rather than assumed.
    assert!(
        missing > 0,
        "the reader never read before the publication, so there was no race to observe"
    );
    // And the publication itself is whole, checked here rather than left to the racing thread to
    // have happened to see.
    let published = store
        .load(&key, &admitted(&fixture, &payload))
        .expect("published");
    assert_eq!(published.len(), 64, "the published artifact is not whole");

    // And a second publication under the same key is refused rather than overwriting.
    let mut again = store.stage(&descriptor).expect("staging");
    again.write(&payload);
    let sealed = again.seal(64, &checksum).expect("sealed");
    assert!(matches!(
        store.publish(sealed),
        Err(KernelRefusal::ArtifactAlreadyPublished)
    ));
}

#[test]
fn offline_signed_has_no_unsigned_variant() {
    // Structural. The variant holds a type whose fields are private, so there is no literal that
    // omits the signature; the compile_fail doctest in `lib.rs` carries that half (E0451). Here:
    // every constructor of the requirement takes a signature, and `signed()` answers `Some` for
    // both classes that have one and `None` for both that do not.
    let source = include_str!("npu.rs");
    let requirement = source
        .split_once("impl SignedArtifactRequirement {")
        .expect("impl is present")
        .1
        .split_once("\n}")
        .expect("impl ends")
        .0;
    assert_eq!(
        requirement.matches("pub const fn new(").count(),
        1,
        "the requirement has more than one constructor"
    );
    assert!(
        requirement.contains("signature: ArtifactSignature,"),
        "the constructor does not take a signature"
    );
    assert!(
        !source.contains("Option<ArtifactSignature>"),
        "a signature is optional somewhere"
    );
    let fixture = fixture();
    let signed = fixture
        .signed_source(
            b"payload",
            fixture.algorithm().expect("algorithm"),
            SecureTimestamp::from_seconds(2_000),
            RevocationEpoch::new(1),
            false,
        )
        .expect("source");
    assert!(signed.signed().is_some());
    assert_eq!(signed.class(), ArtifactSourceClass::OfflineCompiledSigned);
    let emitted = NpuArtifactSource::RuntimeEmitted(ProducerIdentity::new(
        tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
        3,
    ));
    assert!(emitted.signed().is_none());
    // An empty signature is not a signature.
    assert!(crate::npu::ArtifactSignature::new(Vec::new()).is_err());
}

#[test]
fn external_package_denied_by_default() {
    let fixture = fixture();
    let payload = b"external-package".to_vec();
    let manifest = fixture
        .signed_manifest(
            &payload,
            fixture.algorithm().expect("algorithm"),
            SecureTimestamp::from_seconds(2_000),
            RevocationEpoch::new(1),
            true,
        )
        .expect("manifest");
    assert_eq!(
        manifest.source_class(),
        ArtifactSourceClass::ExternalBinaryPackage
    );
    assert!(ArtifactSourceClass::ExternalBinaryPackage.requires_explicit_admission());

    let clock = ProvisionedClock::at(SecureTimestamp::from_seconds(1_000));
    let verifier = KeyedDigestVerifier;
    let mut store = TrustStore::provisioned(
        1,
        AlgorithmPolicy::admitting_nothing(128).admit(&fixture.algorithm().expect("algorithm")),
        CveSbomGate::new(7, true),
        RevocationEpoch::new(9),
        &clock,
        &verifier,
    );
    store.provision_root(
        TrustRoot::provisioned(fixture.root_key().expect("root"), 1)
            .vouching_for(fixture.signer().expect("signer")),
    );
    let strict = AdmissionContext::strict(fixture_hash("binding-schema").expect("hash"));
    assert!(matches!(
        store.admit(&manifest, &strict),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::SourceClassNotAdmitted { .. }))
    ));

    // The allowlist alone is not enough: the distribution policy has to be provisioned too, and
    // then the producer has to be on the allowlist.
    let with_allowlist = strict.clone().with_allowlist(crate::npu::AllowlistId::new(
        tenta_quant::SemanticName::new("vendor-allowlist").expect("name"),
        1,
    ));
    assert!(matches!(
        store.admit(&manifest, &with_allowlist),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::DistributionPolicyNotProvisioned { .. }))
    ));
    let with_policy =
        with_allowlist
            .clone()
            .with_distribution_policy(crate::npu::DistributionPolicyId::new(
                tenta_quant::SemanticName::new("internal-only").expect("name"),
                1,
            ));
    assert!(matches!(
        store.admit(&manifest, &with_policy),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::ProducerNotAllowlisted { .. }))
    ));
    let complete = with_policy.with_allowlisted_producer(
        crate::npu::AllowlistId::new(
            tenta_quant::SemanticName::new("vendor-allowlist").expect("name"),
            1,
        ),
        ProducerIdentity::new(
            tenta_quant::SemanticName::new("vendor-aie").expect("name"),
            4,
        ),
    );
    assert!(store.admit(&manifest, &complete).is_ok());
    assert_eq!(store.audit().len(), 4);
    assert_eq!(
        store
            .audit()
            .iter()
            .filter(|entry| entry.admitted())
            .count(),
        1
    );
}

#[test]
fn manifest_hash_has_no_self_reference() {
    let fixture = fixture();
    let payload = b"payload".to_vec();
    let manifest = fixture
        .signed_manifest(
            &payload,
            fixture.algorithm().expect("algorithm"),
            SecureTimestamp::from_seconds(2_000),
            RevocationEpoch::new(1),
            false,
        )
        .expect("manifest");
    let hash = manifest.canonical_manifest_hash().clone();

    // Replacing the stored hash does not change what the fields produce.
    let with_other_hash = NpuArtifactManifest::claimed(
        manifest.body().clone(),
        domain_hash("npu-artifact-manifest", 1, "not-the-hash").expect("hash"),
    );
    assert_eq!(with_other_hash.recompute().expect("recompute"), hash);
    // ...and the claim is refused, which is the other half: the recomputation is compared.
    assert!(matches!(
        with_other_hash.verify_self_hash(),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::ManifestHashMismatch)
    ));

    // Replacing the signature does not change it either.
    let other_signature = fixture
        .signed_source(
            &payload,
            fixture.algorithm().expect("algorithm"),
            SecureTimestamp::from_seconds(2_000),
            RevocationEpoch::new(1),
            false,
        )
        .expect("source");
    let mut resigned = manifest.body().clone();
    let scope = match (&resigned.source, &other_signature) {
        (NpuArtifactSource::OfflineCompiledSigned(original), _) => {
            original.signature_scope().clone()
        }
        _ => panic!("the fixture built another class"),
    };
    let signer = fixture.signer().expect("signer");
    resigned.source =
        NpuArtifactSource::OfflineCompiledSigned(crate::npu::SignedArtifactRequirement::new(
            crate::npu::PublisherIdentity::new(
                tenta_quant::SemanticName::new("vendor-publishing").expect("name"),
                1,
            ),
            crate::npu::DistributorIdentity::new(
                tenta_quant::SemanticName::new("vendor-distribution").expect("name"),
                1,
            ),
            signer,
            fixture.algorithm().expect("algorithm"),
            scope,
            crate::npu::ArtifactSignature::new(vec![0xff; 32]).expect("signature"),
            SecureTimestamp::from_seconds(2_000),
            RevocationEpoch::new(1),
        ));
    assert_eq!(
        resigned.canonical_hash().expect("recompute"),
        hash,
        "the signature is inside the hash it signs"
    );

    // Every protected field moves it.
    let mut architecture = manifest.body().clone();
    architecture.npu_architecture = crate::npu::NpuArchitectureId::new(
        tenta_quant::SemanticName::new("xdna3").expect("name"),
        1,
    );
    assert_ne!(architecture.canonical_hash().expect("hash"), hash);
    let mut firmware = manifest.body().clone();
    firmware.firmware_range = VersionRange::new(100, 201).expect("range");
    assert_ne!(firmware.canonical_hash().expect("hash"), hash);
    let mut classes = manifest.body().clone();
    classes.shape_classes = vec![ShapeClassId::new("decode-1").expect("class")];
    assert_ne!(classes.canonical_hash().expect("hash"), hash);
    let mut expiry = manifest.body().clone();
    if let NpuArtifactSource::OfflineCompiledSigned(requirement) = &expiry.source {
        expiry.source =
            NpuArtifactSource::OfflineCompiledSigned(crate::npu::SignedArtifactRequirement::new(
                requirement.publisher().clone(),
                requirement.distributor().clone(),
                requirement.signer_key_id().clone(),
                requirement.signature_algorithm().clone(),
                requirement.signature_scope().clone(),
                requirement.signature().clone(),
                SecureTimestamp::from_seconds(9_999),
                requirement.revocation_epoch(),
            ));
    }
    assert_ne!(
        expiry.canonical_hash().expect("hash"),
        hash,
        "the expiry is not protected"
    );
}

fn platform() -> LivePlatform {
    LivePlatform::new(
        crate::npu::NpuArchitectureId::new(
            tenta_quant::SemanticName::new("xdna2").expect("name"),
            1,
        ),
        150,
        15,
        AdapterPathId::new(
            tenta_core_types::PhysicalDeviceId::new(7).expect("device"),
            AdapterPathKind::new("native-amdxdna", 1).expect("kind"),
            AdapterInstanceId::new(1).expect("instance"),
        ),
        GraphAbiVersion::new(2),
        StateAbiVersion::new(3),
        AdapterAbiVersion::new(5),
        KernelAbiVersion::new(6),
        fixture_hash("binding-schema").expect("hash"),
    )
}

#[test]
fn launch_records_the_dispatched_source_class() {
    // Chapter 13: the source class is never hidden. A `LaunchContext` starts with nothing recorded
    // and the only way it acquires a class is a launch saying which one it dispatched, so a launch
    // that declined to say leaves `dispatched()` empty and the omission is visible rather than
    // being an unrecorded default.
    let fixture = fixture();
    let completion = EventId::new(41).expect("event");
    for source in ArtifactSourceClass::ALL {
        let kernel = fixture
            .kernel(
                fixture.key().expect("key"),
                SupportResult::Supported,
                KernelCostEstimate::zero(),
                source,
            )
            .expect("kernel");
        let mut context = LaunchContext::new(RegionId::new(3), completion);
        assert_eq!(context.dispatched(), None, "nothing is recorded up front");
        let event = kernel.launch(&mut context).expect("launch");
        assert_eq!(event, completion);
        assert_eq!(context.region(), RegionId::new(3));
        assert_eq!(context.dispatched(), Some(source));
        assert_eq!(
            context.dispatched(),
            Some(kernel.descriptor().source_class()),
            "the class recorded is the descriptor's, not one the caller supplied"
        );
    }
}

/// The emitted-module descriptor the live platform is compared against.
///
/// A separate helper from [`platform`] on purpose: the kernel ABI is the artifact's, and a check
/// that read both halves out of one value would be the artifact agreeing with itself.
fn artifact() -> CodegenArtifactDescriptor {
    fixture().codegen().expect("descriptor")
}

#[test]
fn shape_class_outside_artifact_is_unsupported() {
    let fixture = fixture();
    let manifest = NpuArtifactManifest::seal(
        fixture
            .manifest_body(
                b"payload",
                NpuArtifactSource::RuntimeEmitted(ProducerIdentity::new(
                    tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                    3,
                )),
            )
            .expect("body"),
    )
    .expect("manifest");
    let platform = platform();
    assert!(
        manifest
            .compatible_with(
                &artifact(),
                &platform,
                &ShapeClassId::new("decode-1").expect("class")
            )
            .is_ok()
    );
    assert!(matches!(
        manifest.compatible_with(&artifact(), &platform, &ShapeClassId::new("decode-256").expect("class")),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::ShapeClassOutsideArtifact)
    ));
}

#[test]
fn adapter_path_kind_mismatch_is_unsupported() {
    let fixture = fixture();
    let native = |kinds: Vec<AdapterPathKind>| {
        let mut body = fixture
            .manifest_body(
                b"payload",
                NpuArtifactSource::RuntimeEmitted(ProducerIdentity::new(
                    tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                    3,
                )),
            )
            .expect("body");
        body.compatible_adapter_path_kinds = kinds;
        NpuArtifactManifest::seal(body).expect("manifest")
    };
    let xrt = AdapterPathKind::new("external-xrt", 1).expect("kind");
    let amdxdna = AdapterPathKind::new("native-amdxdna", 1).expect("kind");
    let platform = platform();
    let class = ShapeClassId::new("decode-1").expect("class");

    // Declaring only external-xrt is not valid for the native path.
    assert!(matches!(
        native(vec![xrt.clone()]).compatible_with(&artifact(), &platform, &class),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::AdapterPathKindMismatch)
    ));
    // Declaring only native-amdxdna is not valid for an XRT path.
    let xrt_platform = LivePlatform::new(
        crate::npu::NpuArchitectureId::new(
            tenta_quant::SemanticName::new("xdna2").expect("name"),
            1,
        ),
        150,
        15,
        AdapterPathId::new(
            tenta_core_types::PhysicalDeviceId::new(7).expect("device"),
            xrt.clone(),
            AdapterInstanceId::new(1).expect("instance"),
        ),
        GraphAbiVersion::new(2),
        StateAbiVersion::new(3),
        AdapterAbiVersion::new(5),
        KernelAbiVersion::new(6),
        fixture_hash("binding-schema").expect("hash"),
    );
    assert!(matches!(
        native(vec![amdxdna.clone()]).compatible_with(&artifact(), &xrt_platform, &class),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::AdapterPathKindMismatch)
    ));
    // Declaring both passes on both.
    let both = native(vec![xrt, amdxdna]);
    assert!(both.compatible_with(&artifact(), &platform, &class).is_ok());
    assert!(
        both.compatible_with(&artifact(), &xrt_platform, &class)
            .is_ok()
    );
}

#[test]
fn abi_version_mismatch_rejected() {
    let fixture = fixture();
    let class = ShapeClassId::new("decode-1").expect("class");
    let body = |graph: u32, state: u32, adapter: u32| {
        let mut body = fixture
            .manifest_body(
                b"payload",
                NpuArtifactSource::RuntimeEmitted(ProducerIdentity::new(
                    tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                    3,
                )),
            )
            .expect("body");
        body.graph_abi = GraphAbiVersion::new(graph);
        body.state_abi = StateAbiVersion::new(state);
        body.adapter_abi = AdapterAbiVersion::new(adapter);
        NpuArtifactManifest::seal(body).expect("manifest")
    };
    let platform = platform();
    for (manifest, kind, offered) in [
        (body(99, 3, 5), AbiKind::Graph, 99),
        (body(2, 99, 5), AbiKind::State, 99),
        (body(2, 3, 99), AbiKind::Adapter, 99),
    ] {
        match manifest.compatible_with(&artifact(), &platform, &class) {
            Err(KernelRefusal::UnsupportedArtifact(refusal)) => match *refusal {
                ArtifactRefusal::AbiMismatch {
                    kind: found,
                    offered: found_version,
                    ..
                } => {
                    assert_eq!(found, kind);
                    assert_eq!(found_version, offered);
                }
                other => panic!("{kind}: {other:?}"),
            },
            other => panic!("{kind}: {other:?}"),
        }
    }
    // The fourth ABI is the kernel's. It lives on the codegen descriptor rather than on the
    // manifest, so it is compared by handing `compatible_with` an artifact — and the refusal is a
    // refused *artifact*, on the same admission path as the other three, not a bare comparison of
    // two literal versions.
    let good = body(2, 3, 5);
    assert!(good.compatible_with(&artifact(), &platform, &class).is_ok());
    let mut draft = fixture.codegen_draft().expect("draft");
    draft.kernel_abi = KernelAbiVersion::new(7);
    let other_abi = CodegenArtifactDescriptor::new(draft).expect("descriptor");
    assert!(matches!(
        good.compatible_with(&other_abi, &platform, &class),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::AbiMismatch { kind: AbiKind::Kernel, required: 6, offered: 7 })
    ));
    // And the associated function the admission path calls, driven directly.
    assert!(NpuArtifactManifest::compatible_kernel_abi(&artifact(), &platform).is_ok());
    assert!(matches!(
        NpuArtifactManifest::compatible_kernel_abi(&other_abi, &platform),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::AbiMismatch { kind: AbiKind::Kernel, required: 6, offered: 7 })
    ));
    assert_eq!(AbiKind::ALL.len(), 4);
}

#[test]
fn firmware_and_driver_range_mismatch_rejected() {
    let fixture = fixture();
    let class = ShapeClassId::new("decode-1").expect("class");
    let manifest = NpuArtifactManifest::seal(
        fixture
            .manifest_body(
                b"payload",
                NpuArtifactSource::RuntimeEmitted(ProducerIdentity::new(
                    tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                    3,
                )),
            )
            .expect("body"),
    )
    .expect("manifest");
    let ok = platform();
    assert!(manifest.compatible_with(&artifact(), &ok, &class).is_ok());

    let with = |firmware: u32, driver: u32| {
        LivePlatform::new(
            crate::npu::NpuArchitectureId::new(
                tenta_quant::SemanticName::new("xdna2").expect("name"),
                1,
            ),
            firmware,
            driver,
            AdapterPathId::new(
                tenta_core_types::PhysicalDeviceId::new(7).expect("device"),
                AdapterPathKind::new("native-amdxdna", 1).expect("kind"),
                AdapterInstanceId::new(1).expect("instance"),
            ),
            GraphAbiVersion::new(2),
            StateAbiVersion::new(3),
            AdapterAbiVersion::new(5),
            KernelAbiVersion::new(6),
            fixture_hash("binding-schema").expect("hash"),
        )
    };
    assert!(matches!(
        manifest.compatible_with(&artifact(), &with(99, 15), &class),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::FirmwareOutOfRange { found: 99 })
    ));
    assert!(matches!(
        manifest.compatible_with(&artifact(), &with(201, 15), &class),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::FirmwareOutOfRange { found: 201 })
    ));
    assert!(matches!(
        manifest.compatible_with(&artifact(), &with(150, 9), &class),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::DriverOutOfRange { found: 9 })
    ));
    assert!(matches!(
        manifest.compatible_with(&artifact(), &with(150, 21), &class),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::DriverOutOfRange { found: 21 })
    ));
    // The range's own boundary is inclusive on both ends, and an inverted range is not a range.
    assert!(VersionRange::new(100, 200).expect("range").admits(100));
    assert!(VersionRange::new(100, 200).expect("range").admits(200));
    assert!(matches!(
        VersionRange::new(200, 100),
        Err(KernelRefusal::MalformedVersionRange {
            lowest: 200,
            highest: 100
        })
    ));
}

// ---- trust -------------------------------------------------------------------------------------

struct TrustCase {
    clock: ProvisionedClock,
    verifier: KeyedDigestVerifier,
}

fn store_for<'a>(fixture: &Fixture, case: &'a TrustCase, epoch: RevocationEpoch) -> TrustStore<'a> {
    let mut store = TrustStore::provisioned(
        1,
        AlgorithmPolicy::admitting_nothing(128).admit(&fixture.algorithm().expect("algorithm")),
        CveSbomGate::new(7, true),
        epoch,
        &case.clock,
        &case.verifier,
    );
    store.provision_root(
        TrustRoot::provisioned(fixture.root_key().expect("root"), 1)
            .vouching_for(fixture.signer().expect("signer")),
    );
    store
}

#[test]
fn trust_store_fail_closed() {
    let fixture = fixture();
    let payload = b"signed-payload".to_vec();
    let context = AdmissionContext::strict(fixture_hash("binding-schema").expect("hash"));
    let good = || {
        fixture
            .signed_manifest(
                &payload,
                fixture.algorithm().expect("algorithm"),
                SecureTimestamp::from_seconds(2_000),
                RevocationEpoch::new(1),
                false,
            )
            .expect("manifest")
    };

    // The baseline is admitted, so each refusal below is caused by the one thing it changes.
    let case = TrustCase {
        clock: ProvisionedClock::at(SecureTimestamp::from_seconds(1_000)),
        verifier: KeyedDigestVerifier,
    };
    let mut store = store_for(&fixture, &case, RevocationEpoch::new(9));
    assert!(store.admit(&good(), &context).is_ok());

    // 1. No secure time.
    let no_clock = NoSecureClock;
    let verifier = KeyedDigestVerifier;
    let mut timeless = TrustStore::provisioned(
        1,
        AlgorithmPolicy::admitting_nothing(128).admit(&fixture.algorithm().expect("algorithm")),
        CveSbomGate::new(7, true),
        RevocationEpoch::new(9),
        &no_clock,
        &verifier,
    );
    timeless.provision_root(
        TrustRoot::provisioned(fixture.root_key().expect("root"), 1)
            .vouching_for(fixture.signer().expect("signer")),
    );
    assert!(matches!(
        timeless.admit(&good(), &context),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::NoSecureTime))
    ));
    assert_eq!(timeless.audit().len(), 1);
    assert!(!timeless.audit().first().expect("entry").admitted());

    // 2. An expired signature.
    let expired = fixture
        .signed_manifest(
            &payload,
            fixture.algorithm().expect("algorithm"),
            SecureTimestamp::from_seconds(500),
            RevocationEpoch::new(1),
            false,
        )
        .expect("manifest");
    assert!(matches!(
        store.admit(&expired, &context),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::SignatureExpired { .. }))
    ));

    // 3. A revoked key.
    let mut revoking = store_for(&fixture, &case, RevocationEpoch::new(9));
    revoking.revoke(fixture.signer().expect("signer"), RevocationEpoch::new(10));
    assert!(matches!(
        revoking.admit(&good(), &context),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::KeyRevoked { .. }))
    ));

    // 4. An algorithm below the policy floor.
    let weak = fixture
        .signed_manifest(
            &payload,
            fixture.weak_algorithm().expect("algorithm"),
            SecureTimestamp::from_seconds(2_000),
            RevocationEpoch::new(1),
            false,
        )
        .expect("manifest");
    assert!(matches!(
        store.admit(&weak, &context),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::AlgorithmBelowPolicy { required_bits: 128, .. }))
    ));

    // 5. An incomplete chain: the key is rotated out of every root.
    let mut rotated = store_for(&fixture, &case, RevocationEpoch::new(9));
    assert!(rotated.rotate_out(&fixture.signer().expect("signer")));
    assert!(matches!(
        rotated.admit(&good(), &context),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::IncompleteTrustChain { .. }))
    ));

    // 6. A binding schema that is not the one in use.
    let other_schema = AdmissionContext::strict(fixture_hash("another-schema").expect("hash"));
    assert!(matches!(
        store.admit(&good(), &other_schema),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::BindingSchemaMismatch))
    ));

    // 7. A protected field changed and the artifact re-sealed with the signature it arrived with.
    //    The canonical hash it carries is correct again, so `verify_self_hash` passes and the
    //    binding schema still matches; what refuses is the scope, which still names the document
    //    the signature was actually taken over. Without this clause the pair (scope, signature)
    //    would admit an arbitrary other manifest.
    let mut tampered_body = good().body().clone();
    tampered_body.model_hash = fixture_hash("another-model").expect("hash");
    let tampered = NpuArtifactManifest::seal(tampered_body).expect("manifest");
    assert!(
        tampered.verify_self_hash().is_ok(),
        "the re-sealed manifest is internally consistent, which is what makes this the hard case"
    );
    assert!(matches!(
        store.admit(&tampered, &context),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::SignatureScopeDoesNotBindManifest))
    ));

    // ...and, beyond the card's six: stale revocation information, and a signature that does not
    // verify at all.
    let mut stale = store_for(&fixture, &case, RevocationEpoch::new(0));
    assert!(matches!(
        stale.admit(&good(), &context),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::RevocationInformationStale { .. }))
    ));
    let refusing = RefusingVerifier;
    let clock = ProvisionedClock::at(SecureTimestamp::from_seconds(1_000));
    let mut never = TrustStore::provisioned(
        1,
        AlgorithmPolicy::admitting_nothing(128).admit(&fixture.algorithm().expect("algorithm")),
        CveSbomGate::new(7, true),
        RevocationEpoch::new(9),
        &clock,
        &refusing,
    );
    never.provision_root(
        TrustRoot::provisioned(fixture.root_key().expect("root"), 1)
            .vouching_for(fixture.signer().expect("signer")),
    );
    assert!(matches!(
        never.admit(&good(), &context),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::SignatureDoesNotVerify))
    ));

    // Every refusal above wrote an audit entry naming its clause.
    assert_eq!(store.audit().len(), 5);
    assert_eq!(
        store
            .audit()
            .iter()
            .filter(|entry| entry.admitted())
            .count(),
        1
    );
    for entry in store.audit().iter().filter(|entry| !entry.admitted()) {
        assert!(entry.clause().is_some());
        assert_eq!(
            entry.source_class(),
            ArtifactSourceClass::OfflineCompiledSigned
        );
    }
}

#[test]
fn cve_sbom_gate_rejects_by_policy() {
    let fixture = fixture();
    let payload = b"signed-payload".to_vec();
    let manifest = fixture
        .signed_manifest(
            &payload,
            fixture.algorithm().expect("algorithm"),
            SecureTimestamp::from_seconds(2_000),
            RevocationEpoch::new(1),
            false,
        )
        .expect("manifest");
    let sbom = domain_hash("npu-artifact-sbom", 1, "sbom").expect("hash");
    let clock = ProvisionedClock::at(SecureTimestamp::from_seconds(1_000));
    let verifier = KeyedDigestVerifier;

    let build = |gate: CveSbomGate| {
        let mut store = TrustStore::provisioned(
            1,
            AlgorithmPolicy::admitting_nothing(128).admit(&fixture.algorithm().expect("algorithm")),
            gate,
            RevocationEpoch::new(9),
            &clock,
            &verifier,
        );
        store.provision_root(
            TrustRoot::provisioned(fixture.root_key().expect("root"), 1)
                .vouching_for(fixture.signer().expect("signer")),
        );
        store
    };
    let context = AdmissionContext::strict(fixture_hash("binding-schema").expect("hash"));

    // Severity above the policy's maximum.
    let mut severe =
        build(CveSbomGate::new(5, false).record(sbom.clone(), CveFinding::new(9, false)));
    assert!(matches!(
        severe.admit(&manifest, &context),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::CveSbomGate { .. }))
    ));
    assert_eq!(
        severe.audit().first().expect("entry").clause(),
        Some(&TrustClause::CveSbomGate {
            finding: CveFinding::new(9, false)
        }),
        "the reason was not recorded"
    );

    // Below the maximum but exploitable, under a policy that refuses exploitable findings.
    let mut exploitable =
        build(CveSbomGate::new(9, true).record(sbom.clone(), CveFinding::new(3, true)));
    assert!(exploitable.admit(&manifest, &context).is_err());

    // Below the maximum and not exploitable: admitted.
    let mut benign = build(CveSbomGate::new(9, true).record(sbom, CveFinding::new(3, false)));
    assert!(benign.admit(&manifest, &context).is_ok());
}

#[test]
fn a_corrupt_manifest_is_refused_under_its_own_clause() {
    // A manifest whose claimed canonical hash its own fields do not produce is a corrupt or
    // tampered document. It is not a signature failure, and a `RuntimeEmitted` artifact makes the
    // difference plain: it carries no signature at all, so a refusal named
    // `SignatureDoesNotVerify` reports an event that could not have happened.
    let fixture = fixture();
    let payload = b"runtime-emitted-payload".to_vec();
    let context = AdmissionContext::strict(fixture_hash("binding-schema").expect("hash"));
    let body = fixture
        .manifest_body(
            &payload,
            NpuArtifactSource::RuntimeEmitted(ProducerIdentity::new(
                tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                3,
            )),
        )
        .expect("body");
    let sealed = NpuArtifactManifest::seal(body.clone()).expect("manifest");
    assert!(
        sealed.source().signed().is_none(),
        "this case is only sharp while the source carries no signature"
    );

    let clock = ProvisionedClock::at(SecureTimestamp::from_seconds(1_000));
    let verifier = KeyedDigestVerifier;
    let mut store = TrustStore::provisioned(
        1,
        AlgorithmPolicy::admitting_nothing(128).admit(&fixture.algorithm().expect("algorithm")),
        CveSbomGate::new(7, true),
        RevocationEpoch::new(9),
        &clock,
        &verifier,
    );
    // The same body, admitted, so the only difference below is the claimed hash.
    assert!(store.admit(&sealed, &context).is_ok());

    let corrupt = NpuArtifactManifest::claimed(
        body,
        domain_hash("npu-artifact-manifest", 1, "hash-from-the-wire").expect("hash"),
    );
    assert!(matches!(
        store.admit(&corrupt, &context),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::ManifestHashDoesNotVerify))
    ));
    let entry = store
        .audit()
        .last()
        .expect("a refusal writes an audit entry");
    assert_eq!(
        entry.clause(),
        Some(&TrustClause::ManifestHashDoesNotVerify),
        "the audit names the clause that refused"
    );
    assert_ne!(
        entry.clause(),
        Some(&TrustClause::SignatureDoesNotVerify),
        "a corrupt manifest was counted as a signature failure"
    );

    // And the other event still reaches its own clause, so the two are told apart rather than
    // merged: a signed artifact whose signature does not verify.
    let refusing = RefusingVerifier;
    let mut signing = TrustStore::provisioned(
        1,
        AlgorithmPolicy::admitting_nothing(128).admit(&fixture.algorithm().expect("algorithm")),
        CveSbomGate::new(7, true),
        RevocationEpoch::new(0),
        &clock,
        &refusing,
    );
    signing.provision_root(
        TrustRoot::provisioned(fixture.root_key().expect("root"), 1)
            .vouching_for(fixture.signer().expect("signer")),
    );
    let signed = fixture
        .signed_manifest(
            &payload,
            fixture.algorithm().expect("algorithm"),
            SecureTimestamp::from_seconds(2_000),
            RevocationEpoch::new(0),
            false,
        )
        .expect("manifest");
    assert!(matches!(
        signing.admit(&signed, &context),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::Trust(TrustClause::SignatureDoesNotVerify))
    ));
    assert_eq!(
        signing.audit().last().expect("entry").clause(),
        Some(&TrustClause::SignatureDoesNotVerify)
    );
}

// ---- CPU paths ---------------------------------------------------------------------------------

#[test]
fn cpu_jit_disabled_leaves_system_functional() {
    let fixture = fixture();
    // With the JIT path forbidden, nothing JIT can be built at all.
    assert!(matches!(
        WritableCode::open(JitPolicy::Forbidden),
        Err(KernelRefusal::JitDisabled)
    ));
    let code = WritableCode::open(JitPolicy::Permitted).expect("permitted");
    assert!(matches!(
        CpuJitKernel::prepare(
            JitPolicy::Forbidden,
            code,
            &RelocationTable::empty(),
            fixture.capability("sysv-amd64", 1).expect("capability"),
        ),
        Err(KernelRefusal::JitDisabled)
    ));

    // And every CPU selection still works on the AOT path alone.
    let mut required = CapabilitySet::new();
    required.declare(fixture.capability("avx512", 1).expect("capability"));
    let kernel = CpuAotKernel::requiring(required);
    let mut detected = CapabilitySet::new();
    detected.declare(fixture.capability("avx512", 1).expect("capability"));
    assert!(kernel.dispatchable_on(&detected).is_ok());

    let cpu_target = TargetClass::new(
        TargetDialect::CpuVector,
        AdapterPathKind::new("native-cpu", 1).expect("kind"),
    );
    let base = fixture.key().expect("key");
    let cpu_key = KernelKey::new(
        KernelKeyDraft {
            op: base.op().clone(),
            input_types: base.input_types().to_vec(),
            output_types: base.output_types().to_vec(),
            layouts: base.layouts().to_vec(),
            quant: None,
            state_access: base.state_access().to_vec(),
            target: cpu_target,
            required_capabilities: base.required_capabilities().clone(),
            shape_class: base.shape_class().clone(),
            execution_mode: base.execution_mode(),
        },
        &fixture.registry,
    )
    .expect("cpu key");
    let registry = registry_holding(&fixture, cpu_key.clone());
    assert!(registry.select(&cpu_key).is_ok());
    // A machine without the feature gets the capability answer rather than a wrong kernel.
    let bare = CapabilitySet::new();
    assert!(kernel.dispatchable_on(&bare).is_err());
}

#[test]
fn cpu_jit_respects_w_xor_x() {
    let mut writable = WritableCode::open(JitPolicy::Permitted).expect("permitted");
    assert_eq!(writable.permissions(), CodePermissions::WriteOnly);
    assert!(writable.permissions().writable());
    assert!(!writable.permissions().executable());
    writable.emit(&[0x90, 0x90, 0x90, 0x90]);

    // Sealing consumes the writable handle, so no alias of the same bytes survives it.
    let executable = writable.seal(&RelocationTable::empty()).expect("sealed");
    assert_eq!(executable.permissions(), CodePermissions::ExecuteOnly);
    assert!(executable.permissions().executable());
    assert!(!executable.permissions().writable());
    assert_eq!(executable.len(), 4);

    // The value form of the same rule, for the loader that is about to ask an OS for a mapping.
    assert_eq!(
        executable.refuse_write(),
        KernelRefusal::CodePermissionViolation {
            required: CodePermissions::WriteOnly,
            held: CodePermissions::ExecuteOnly,
        }
    );

    // Structural: the executable form has no writing method.
    let source = include_str!("cpu.rs");
    let sealed = source
        .split_once("impl ExecutableCode {")
        .expect("impl is present")
        .1
        .split_once("\n}")
        .expect("impl ends")
        .0;
    assert!(
        !sealed.contains("&mut self"),
        "sealed code has a mutating method"
    );
    assert!(!sealed.contains("fn emit"));
    // And a relocation table that does not fit the buffer stops the seal.
    let mut short = WritableCode::open(JitPolicy::Permitted).expect("permitted");
    short.emit(&[0x90]);
    assert!(
        short
            .seal(&RelocationTable::of(vec![RelocationRecord {
                kind: RelocationKind::Absolute64,
                patch_offset: 0,
                target_offset: 0,
            }]))
            .is_err()
    );
}

// ---- cluster -----------------------------------------------------------------------------------

#[test]
fn cluster_share_requires_identical_descriptor() {
    let fixture = fixture();
    let payload = b"shared-object".to_vec();
    let mine = fixture.codegen().expect("descriptor");
    let record = admitted(&fixture, &payload);

    assert!(accept_shared(&mine, &mine, &payload, &record).is_ok());

    // A descriptor differing in one field is not identical, even though the cache key differs too.
    let mut draft = fixture.codegen_draft().expect("draft");
    draft.kernel_abi = KernelAbiVersion::new(7);
    let theirs = CodegenArtifactDescriptor::new(draft).expect("descriptor");
    assert!(matches!(
        accept_shared(&mine, &theirs, &payload, &record),
        Err(KernelRefusal::ClusterDescriptorMismatch)
    ));

    // The receiver verifies the payload even when the descriptors match.
    assert!(matches!(
        accept_shared(&mine, &mine, b"tampered-object", &record),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::PayloadTruncated { .. } | ArtifactRefusal::PayloadChecksumMismatch)
    ));
    let mut same_length = payload.clone();
    if let Some(last) = same_length.last_mut() {
        *last = b'X';
    }
    assert!(matches!(
        accept_shared(&mine, &mine, &same_length, &record),
        Err(KernelRefusal::UnsupportedArtifact(refusal))
            if matches!(*refusal, ArtifactRefusal::PayloadChecksumMismatch)
    ));

    // And it verifies the manifest: a claimed hash the fields do not produce is refused.
    let claimed = NpuArtifactManifest::claimed(
        record.manifest().body().clone(),
        domain_hash("npu-artifact-manifest", 1, "not-the-hash").expect("hash"),
    );
    assert!(claimed.verify_self_hash().is_err());
}

// ---- unknown variants --------------------------------------------------------------------------

#[test]
fn unknown_variants_fail_closed() {
    // Target.
    assert!(matches!(
        crate::target::parse_target_dialect("gpu-simd"),
        Err(KernelRefusal::UnknownVariant {
            subject: VariantSubject::Target
        })
    ));
    // Module format.
    assert!(matches!(
        ModuleFormat::parse("hsaco"),
        Err(KernelRefusal::UnknownVariant {
            subject: VariantSubject::ModuleFormat
        })
    ));
    // Artifact source.
    assert!(matches!(
        ArtifactSourceClass::parse("vendor-blob"),
        Err(KernelRefusal::UnknownVariant {
            subject: VariantSubject::ArtifactSource
        })
    ));
    // Shape class: an identity outside the canonical charset is not a class.
    assert!(ShapeClassId::new("Decode 1").is_err());
    // Execution mode: `tenta-plan`'s catalog owns the spelling, and this crate never parses one —
    // the mode arrives typed from the request. The structural half is that there is no parse here.
    let source = include_str!("target.rs");
    assert!(!source.contains("fn parse_execution_mode"));
    // Signature algorithm with no declared strength.
    assert!(matches!(
        crate::npu::SignatureAlgorithm::new(
            tenta_quant::SemanticName::new("ml-dsa-65").expect("name"),
            1,
            0
        ),
        Err(KernelRefusal::UnknownVariant {
            subject: VariantSubject::SignatureAlgorithm
        })
    ));
    // Adapter path kind outside the charset.
    assert!(AdapterPathKind::new("Native AMDXDNA", 1).is_err());
    // And every parse of a known spelling round-trips.
    for format in ModuleFormat::ALL {
        assert_eq!(
            ModuleFormat::parse(format.as_str()).expect("round trip"),
            format
        );
    }
    for class in ArtifactSourceClass::ALL {
        assert_eq!(
            ArtifactSourceClass::parse(class.as_str()).expect("round trip"),
            class
        );
    }
}

#[test]
fn a_malformed_key_is_refused() {
    let fixture = fixture();
    let base = fixture.key().expect("key");
    let draft = |mutate: &dyn Fn(&mut KernelKeyDraft)| {
        let mut draft = KernelKeyDraft {
            op: base.op().clone(),
            input_types: base.input_types().to_vec(),
            output_types: base.output_types().to_vec(),
            layouts: base.layouts().to_vec(),
            quant: base.quant().cloned(),
            state_access: base.state_access().to_vec(),
            target: base.target().clone(),
            required_capabilities: base.required_capabilities().clone(),
            shape_class: base.shape_class().clone(),
            execution_mode: base.execution_mode(),
        };
        mutate(&mut draft);
        KernelKey::new(draft, &fixture.registry)
    };
    // One empty side is legal: a source operation has no operand, a pure state append no result.
    assert!(draft(&|draft| draft.input_types.clear()).is_ok());
    assert!(draft(&|draft| draft.output_types.clear()).is_ok());
    // Both empty is a region that does nothing.
    assert!(matches!(
        draft(&|draft| {
            draft.input_types.clear();
            draft.output_types.clear();
        }),
        Err(KernelRefusal::MalformedKey {
            defect: KeyDefect::NoTypesAtAll
        })
    ));
    assert!(matches!(
        draft(&|draft| draft.layouts.clear()),
        Err(KernelRefusal::MalformedKey {
            defect: KeyDefect::EmptyLayouts
        })
    ));
    assert!(matches!(
        draft(&|draft| {
            let first = draft.state_access.first().cloned();
            if let Some(profile) = first {
                draft.state_access.push(profile);
            }
        }),
        Err(KernelRefusal::MalformedKey {
            defect: KeyDefect::DuplicateStateAccess
        })
    ));
    assert!(matches!(
        RegionOperation::new(Vec::new(), &fixture.registry),
        Err(KernelRefusal::MalformedKey {
            defect: KeyDefect::EmptyOperation
        })
    ));
    // A semantic nobody registered is not a key either, and the refusal happens at construction.
    let stranger = tenta_quant::RegisteredSemanticId::new(
        tenta_quant::SemanticNamespace::new("fixture").expect("namespace"),
        tenta_quant::SemanticName::new("never-registered").expect("name"),
        tenta_quant::SemanticVersion::new(1),
        fixture_hash("schema").expect("hash"),
    );
    assert!(RegionOperation::new(vec![stranger], &fixture.registry).is_err());
}

// ---- final module cache ------------------------------------------------------------------------

#[test]
fn the_final_module_cache_key_covers_every_component() {
    let fixture = fixture();
    let base = FinalModuleKey::new(
        ModuleFormat::Ptx,
        fixture.target_descriptor().expect("target"),
        DriverVersion::new(tenta_quant::SemanticName::new("amdgpu").expect("name"), 6),
        JitLinkOptions::none(),
        crate::codegen::EmitterVersion::new(
            tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
            3,
        ),
        fixture_hash("source-ir").expect("hash"),
    );
    let identity = base.identity().expect("identity");
    let variations = [
        FinalModuleKey::new(
            ModuleFormat::SpirV,
            fixture.target_descriptor().expect("target"),
            DriverVersion::new(tenta_quant::SemanticName::new("amdgpu").expect("name"), 6),
            JitLinkOptions::none(),
            crate::codegen::EmitterVersion::new(
                tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                3,
            ),
            fixture_hash("source-ir").expect("hash"),
        ),
        FinalModuleKey::new(
            ModuleFormat::Ptx,
            TargetDescriptor::new(
                fixture.target().expect("class"),
                "gfx1200",
                CapabilitySet::new(),
            )
            .expect("target"),
            DriverVersion::new(tenta_quant::SemanticName::new("amdgpu").expect("name"), 6),
            JitLinkOptions::none(),
            crate::codegen::EmitterVersion::new(
                tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                3,
            ),
            fixture_hash("source-ir").expect("hash"),
        ),
        FinalModuleKey::new(
            ModuleFormat::Ptx,
            fixture.target_descriptor().expect("target"),
            DriverVersion::new(tenta_quant::SemanticName::new("amdgpu").expect("name"), 7),
            JitLinkOptions::none(),
            crate::codegen::EmitterVersion::new(
                tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                3,
            ),
            fixture_hash("source-ir").expect("hash"),
        ),
        FinalModuleKey::new(
            ModuleFormat::Ptx,
            fixture.target_descriptor().expect("target"),
            DriverVersion::new(tenta_quant::SemanticName::new("amdgpu").expect("name"), 6),
            JitLinkOptions::none().set(
                tenta_quant::SemanticName::new("opt").expect("name"),
                tenta_quant::SemanticName::new("three").expect("name"),
            ),
            crate::codegen::EmitterVersion::new(
                tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                3,
            ),
            fixture_hash("source-ir").expect("hash"),
        ),
        FinalModuleKey::new(
            ModuleFormat::Ptx,
            fixture.target_descriptor().expect("target"),
            DriverVersion::new(tenta_quant::SemanticName::new("amdgpu").expect("name"), 6),
            JitLinkOptions::none(),
            crate::codegen::EmitterVersion::new(
                tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                4,
            ),
            fixture_hash("source-ir").expect("hash"),
        ),
        FinalModuleKey::new(
            ModuleFormat::Ptx,
            fixture.target_descriptor().expect("target"),
            DriverVersion::new(tenta_quant::SemanticName::new("amdgpu").expect("name"), 6),
            JitLinkOptions::none(),
            crate::codegen::EmitterVersion::new(
                tenta_quant::SemanticName::new("gfx1201-emitter").expect("name"),
                3,
            ),
            fixture_hash("other-ir").expect("hash"),
        ),
    ];
    assert_eq!(variations.len(), 6, "chapter 13 names six components");
    for variation in &variations {
        assert_ne!(variation.identity().expect("identity"), identity);
    }

    let mut cache = FinalModuleCache::new();
    cache
        .store(base.clone(), FinalModule::of(vec![1, 2, 3]))
        .expect("stored");
    assert_eq!(
        cache.lookup(&base).expect("lookup").map(FinalModule::bytes),
        Some(&[1_u8, 2, 3][..])
    );
    for variation in &variations {
        assert!(cache.lookup(variation).expect("lookup").is_none());
    }
    assert!(cache.store(base, FinalModule::of(vec![9])).is_err());
}

// ---- P01 migration ------------------------------------------------------------------------------

mod p01_migration {
    use super::*;
    use crate::p01;

    #[test]
    fn exact_proof_descriptor_is_selected() {
        let registry = p01::KernelRegistry::p01();
        let descriptor = registry
            .select(&p01::KernelKey::proof_fill(256))
            .expect("exact proof key");
        assert_eq!(descriptor.name, "fill_u32");
    }

    #[test]
    fn shape_and_phase_changes_do_not_fallback() {
        let registry = p01::KernelRegistry::p01();
        assert!(matches!(
            registry.select(&p01::KernelKey::proof_fill(255)),
            Err(p01::KernelError::UnsupportedKernel(_))
        ));
        assert_eq!(
            p01::KernelKey::model(
                tenta_ir::CoreOperation::RmsNorm,
                p01::ExecutionPhase::Proof,
                p01::ShapeClass::new(1, 1, 4096).expect("shape"),
            ),
            Err(p01::KernelError::InvalidPhase)
        );
    }

    #[test]
    fn every_model_operation_is_unsupported_in_p01_registry() {
        let registry = p01::KernelRegistry::p01();
        let key = p01::KernelKey::model(
            tenta_ir::CoreOperation::RmsNorm,
            p01::ExecutionPhase::Decode,
            p01::ShapeClass::new(1, 1, 4096).expect("shape"),
        )
        .expect("model key");
        assert!(matches!(
            registry.select(&key),
            Err(p01::KernelError::UnsupportedKernel(actual)) if actual == key
        ));
    }

    #[test]
    fn duplicate_registration_is_rejected() {
        let mut registry = p01::KernelRegistry::p01();
        let key = p01::KernelKey::proof_fill(256);
        assert!(matches!(
            registry.register(
                key,
                p01::KernelDescriptor {
                    name: "replacement",
                    artifact_id: "replacement",
                }
            ),
            Err(p01::KernelError::DuplicateKernel(actual)) if actual == key
        ));
        assert_eq!(registry.select(&key).expect("original").name, "fill_u32");
    }

    /// The four P01 fields land on four of the ten, and nothing is merged on the way.
    #[test]
    fn p01_keys_migrate_without_collapsing() {
        let mut numeric = tenta_ir::IrRegistry::with_standard_formats().expect("registry");
        let proof = p01::KernelKey::proof_fill(256);
        let decode = p01::KernelKey::model(
            tenta_ir::CoreOperation::QuantizedProjection {
                role: tenta_ir::ProjectionRole::Query,
                weights: tenta_ir::WeightEncoding::Q4K,
            },
            p01::ExecutionPhase::Decode,
            p01::ShapeClass::new(1, 1, 4096).expect("shape"),
        )
        .expect("key");
        let prefill = p01::KernelKey::model(
            tenta_ir::CoreOperation::QuantizedProjection {
                role: tenta_ir::ProjectionRole::Query,
                weights: tenta_ir::WeightEncoding::Q4K,
            },
            p01::ExecutionPhase::Prefill,
            p01::ShapeClass::new(1, 1, 4096).expect("shape"),
        )
        .expect("key");
        let other_weights = p01::KernelKey::model(
            tenta_ir::CoreOperation::QuantizedProjection {
                role: tenta_ir::ProjectionRole::Query,
                weights: tenta_ir::WeightEncoding::Q6K,
            },
            p01::ExecutionPhase::Decode,
            p01::ShapeClass::new(1, 1, 4096).expect("shape"),
        )
        .expect("key");

        // The phase is in the shape class, so prefill and decode at one shape stay two.
        assert_ne!(
            p01::migrate_shape_class(&decode).expect("class"),
            p01::migrate_shape_class(&prefill).expect("class")
        );
        // The payload is in the semantic name, so two weight encodings stay two.
        let decode_op = p01::migrate_operation(&decode, &mut numeric).expect("operation");
        let other_op = p01::migrate_operation(&other_weights, &mut numeric).expect("operation");
        assert_ne!(decode_op, other_op);
        // The migration is idempotent: registering the same semantic twice is not a conflict.
        assert_eq!(
            p01::migrate_operation(&decode, &mut numeric).expect("operation"),
            decode_op
        );
        // And the proof key migrates too.
        let proof_op = p01::migrate_operation(&proof, &mut numeric).expect("operation");
        assert_ne!(proof_op, decode_op);
        assert_eq!(
            p01::migrate_shape_class(&proof).expect("class").as_str(),
            "p01-proof-b1-s256-h1"
        );
        assert!(p01::target_class().expect("class").dialect() == TargetDialect::GpuSimt);
    }

    /// The P01 registry's three properties hold in the ten-field registry.
    #[test]
    fn the_p01_properties_hold_after_migration() {
        let fixture = fixture();
        let key = fixture.key().expect("key");
        let registry = registry_holding(&fixture, key.clone());
        // Exact hit.
        assert!(registry.select(&key).is_ok());
        // No fallback on a near miss.
        assert!(matches!(
            registry.select(&varied(&fixture, KeyField::ShapeClass)),
            Err(KernelRefusal::UnsupportedKernel { .. })
        ));
        // Duplicate refused, original intact — covered in full by
        // `a_refused_registration_installs_nothing`.
        let mut registry = registry;
        assert!(
            registry
                .register(Arc::new(
                    fixture
                        .kernel(
                            key.clone(),
                            SupportResult::Supported,
                            KernelCostEstimate::zero(),
                            ArtifactSourceClass::RuntimeEmitted,
                        )
                        .expect("kernel"),
                ))
                .is_err()
        );
        assert_eq!(registry.len(), 1);
    }
}

// ---- dependency whitelist ----------------------------------------------------------------------

fn dependency_table(manifest: &str, table: &str) -> Vec<String> {
    let body = manifest
        .split_once(&format!("\n[{table}]\n"))
        .unwrap_or_else(|| panic!("a {table} table"))
        .1
        .split("\n[")
        .next()
        .expect("the table ends")
        .to_owned();
    let mut found: Vec<String> = body
        .lines()
        .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
        .map(|line| {
            line.split_once(['=', '.'])
                .map(|(name, _)| name.trim().to_owned())
                .unwrap_or_else(|| line.trim().to_owned())
        })
        .collect();
    found.sort();
    found.dedup();
    found
}

#[test]
fn the_kernels_crate_depends_on_exactly_these_crates() {
    let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .expect("the crate's own manifest");
    // Both tables, each against its own exact list. A dev-dependency is still a dependency: it is
    // what the tests link, and a backend reaching in through the test build would be as wrong as
    // one reaching in through the library.
    let found = dependency_table(&manifest, "dependencies");
    let expected = [
        "sha2",
        "tenta-compiler",
        "tenta-core-types",
        "tenta-device",
        "tenta-ir",
        "tenta-memory",
        "tenta-plan",
        "tenta-quant",
    ];
    assert_eq!(
        found, expected,
        "the whole dependency set changed; a new edge needs a card, not a line"
    );
    let development = dependency_table(&manifest, "dev-dependencies");
    assert_eq!(development, ["tenta-compiler", "tenta-tensor"]);
    for name in found.iter().chain(development.iter()) {
        assert!(
            !name.contains("backend")
                && !name.contains("serving")
                && !name.contains("amd")
                && !name.contains("nvidia")
                && !name.contains("intel")
                && !name.contains("vulkan")
                && !name.contains("apple")
                && !name.contains("xdna")
                && !name.contains("qualcomm")
                && !name.contains("webgpu"),
            "{name} is a backend or a serving dependency"
        );
    }
}

#[test]
fn nothing_outside_the_tests_unwraps() {
    for file in [
        include_str!("abi.rs"),
        include_str!("canonical.rs"),
        include_str!("cluster.rs"),
        include_str!("codegen.rs"),
        include_str!("cost.rs"),
        include_str!("cpu.rs"),
        include_str!("error.rs"),
        include_str!("kernel.rs"),
        include_str!("key.rs"),
        include_str!("module_cache.rs"),
        include_str!("npu.rs"),
        include_str!("registry.rs"),
        include_str!("selection.rs"),
        include_str!("store.rs"),
        include_str!("support.rs"),
        include_str!("target.rs"),
        include_str!("trust.rs"),
    ] {
        for forbidden in [
            ".unwrap()",
            ".expect(",
            "panic!(",
            "unreachable!(",
            "todo!(",
        ] {
            assert!(
                !file.contains(forbidden),
                "a library file contains {forbidden}"
            );
        }
    }
}

// ---- the chapter this crate transcribes ---------------------------------------------------------

/// Chapter 13 of `ARCHITECTURE.md`, from its stable anchor to the next one.
///
/// Read at test time, the way `tenta-telemetry` reads `ADR-0003`. The card's own rule about two
/// lists that "were supposed to agree" is applied here between the code and the normative document
/// it transcribes, and not only between a struct and its cache key.
fn chapter_13() -> String {
    let architecture = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../ARCHITECTURE.md"
    ))
    .expect("the normative architecture is in the tree");
    let after = architecture
        .split_once("<a id=\"ARCH-KERNEL-REGISTRY\"></a>")
        .expect("chapter 13 has its stable anchor")
        .1;
    after
        .split_once("\n<a id=\"")
        .map_or_else(|| after.to_owned(), |(chapter, _)| chapter.to_owned())
}

/// The field names of one `pub struct` written in one of the chapter's Rust blocks.
fn chapter_struct_fields(chapter: &str, name: &str) -> Vec<String> {
    let body = chapter
        .split_once(&format!("pub struct {name} {{"))
        .expect("the chapter declares this struct")
        .1
        .split_once("\n}")
        .expect("the declaration ends")
        .0;
    body.lines()
        .filter_map(|line| line.trim().strip_prefix("pub "))
        .filter_map(|line| line.split_once(':'))
        .map(|(field, _)| field.trim().to_owned())
        .collect()
}

#[test]
fn the_ten_key_fields_are_read_from_chapter_13_not_remembered() {
    let chapter = chapter_13();
    let declared: Vec<String> = chapter_struct_fields(&chapter, "KernelKey")
        .into_iter()
        .map(|field| field.replace('_', "-"))
        .collect();
    let held: Vec<String> = KeyField::ALL
        .iter()
        .map(|field| field.as_str().to_owned())
        .collect();
    assert_eq!(
        declared, held,
        "`KeyField::ALL` and chapter 13's `KernelKey` are two lists that were supposed to agree"
    );
}

#[test]
fn the_eleven_descriptor_fields_are_read_from_chapter_13_not_remembered() {
    let chapter = chapter_13();
    let declared = chapter_struct_fields(&chapter, "CodegenArtifactDescriptor");
    assert_eq!(
        declared,
        CodegenArtifactDescriptor::FIELD_NAMES.to_vec(),
        "the descriptor's one field list and chapter 13's have drifted"
    );
}

#[test]
fn the_thirteen_cost_components_are_read_from_chapter_13_not_remembered() {
    let chapter = chapter_13();
    // The chapter writes the sum as a text block, so the block is parsed rather than a count being
    // remembered: `compute + memory + ... + compilation amortization`.
    let block = chapter
        .split_once("```text\ncompute +")
        .expect("chapter 13 sums the cost components in a text block")
        .1
        .split_once("\n```")
        .expect("the block ends")
        .0;
    let declared: Vec<String> = format!("compute +{block}")
        .replace('\n', " ")
        .split('+')
        .map(|component| {
            component
                .trim()
                .to_lowercase()
                // `persistent I/O` is one component, not two, and the chapter spells it with a
                // slash the same way it spells `prefetch/writeback`.
                .replace("i/o", "io")
                .replace(['/', ' '], "-")
        })
        .filter(|component| !component.is_empty())
        .collect();
    let held: Vec<String> = CostComponent::ALL
        .iter()
        .map(|component| component.as_str().to_owned())
        .collect();
    assert_eq!(
        declared, held,
        "`CostComponent::ALL` and chapter 13's sum are two lists that were supposed to agree"
    );
}

#[test]
fn the_four_abi_kinds_are_read_from_chapter_13_not_remembered() {
    let chapter = chapter_13();
    // The chapter never lists the four in one place: three are fields of `NpuArtifactManifest` and
    // the fourth is a field of `CodegenArtifactDescriptor`. That split is exactly what the card
    // says about `compatible_with`, and it is why the list is collected rather than transcribed.
    let mut declared: Vec<String> = chapter
        .lines()
        .filter_map(|line| line.trim().strip_prefix("pub "))
        .filter_map(|line| line.split_once(':'))
        .filter_map(|(field, _)| field.trim().strip_suffix("_abi"))
        .map(str::to_owned)
        .collect();
    declared.sort();
    let mut held: Vec<String> = AbiKind::ALL
        .iter()
        .map(|kind| kind.as_str().to_owned())
        .collect();
    held.sort();
    assert_eq!(
        declared, held,
        "`AbiKind::ALL` and the four ABIs chapter 13 names have drifted"
    );
}

#[test]
fn the_second_state_abi_version_is_where_this_crate_says_it_is() {
    // The duplicate itself belongs to `TF-P02-030`. What belongs here is that this crate's note
    // about it stays true, and that the reason the tree-wide gate does not report it is a recorded
    // fact rather than an assumption.
    let backend = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../state/src/backend.rs"
    ))
    .expect("the state backend is in the tree");
    let line = backend
        .lines()
        .position(|line| line.trim() == "pub struct StateAbiVersion(pub u32);")
        .map(|index| index + 1);
    let Some(line) = line else {
        panic!(
            "the second `StateAbiVersion` is gone from `tenta-state`; `abi.rs` still routes it to \
             TF-P02-030 and that note now needs correcting"
        );
    };
    let note = include_str!("abi.rs");
    assert!(
        note.contains(&format!("runtime/crates/state/src/backend.rs:{line}")),
        "the routing note cites another line than the one the declaration is on ({line})"
    );

    // And this crate's half is generated inside a macro. Until 2026-08-25 that made it invisible to
    // the tree-wide duplicate gate; the gate now resolves the name at the invocation, so what this
    // asserts is the shape the resolution depends on — a template naming its type `$name`, and an
    // invocation supplying `StateAbiVersion` as the first identifier.
    assert!(
        note.contains("pub struct $name(u32);"),
        "the four versions are no longer macro-generated, so the routing note's account of how \
         `E137` reaches this half is stale"
    );
    assert!(
        !note
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .any(|line| line.contains("pub struct StateAbiVersion")),
        "this crate now spells the name in a declaration a text scan can read"
    );
    assert!(
        note.contains("abi_version!(\n    StateAbiVersion,"),
        "the name reaches the macro somewhere else"
    );

    // The duplicate is a recorded concession, not an invisible one. A bare name is not an entry:
    // the allowlist parser refuses a line with no reason, so the assertion is that the line carries
    // one and names the owner that resolves it.
    let allowlist = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tools/task-validator/data/duplicate-type-allowlist.md"
    ))
    .expect("the duplicate-type allowlist is in the tree");
    let entry = allowlist
        .lines()
        .find(|line| line.starts_with("StateAbiVersion | "))
        .expect(
            "the duplicate is not on the type allowlist, so either it has been resolved — and this \
             note with it — or the gate is green over an unrecorded duplicate again",
        );
    assert!(
        entry.contains("DEBT"),
        "the entry stopped being debt without this crate's note being told: {entry}"
    );
    // Since 2026-08-25 an entry pins the crates that define the name, not the name alone, so a
    // third definition appearing anywhere is `E145` rather than silence. This crate is one of the
    // two the line names; if it stops being, the line is wrong before this test is.
    assert!(
        entry.starts_with("StateAbiVersion | tenta-kernels, tenta-state = "),
        "the allowlist line no longer names this crate and `tenta-state` as the two that define \
         the name: {entry}"
    );
    assert!(
        allowlist.contains("TF-P02-030"),
        "the allowlist no longer names the owner that resolves this duplicate"
    );
}
