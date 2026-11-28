// =============================================================================
// File: tests.rs
// Description: The card's autotuning acceptance criteria as tests, plus the structural checks that
//              read this crate's own source.
// Example: cargo test -p tenta-autotune
// =============================================================================

use crate::cache::{AutotuneCache, LegalCandidates};
use crate::entry::AutotuneEntry;
use crate::error::{AutotuneRefusal, ValidityCondition};
use crate::harness::{AutotuneHarness, TrialOutcome, TrialRole};
use crate::key::{
    AutotuneKey, BackendVersion, DeviceFingerprint, KeyComponent, PowerMode, StateEncodingContext,
};
use std::cell::Cell;
use std::sync::Arc;
use tenta_core_types::PhysicalDeviceId;
use tenta_device::descriptor::HardwareIdentity;
use tenta_device::identity::AdapterPathKind;
use tenta_device::state::{
    AlignmentRequirement, StateAccessOperation, StateEncodingPhase, StateEncodingProfilePattern,
    StateKernelAccessProfile, StateLayoutClass,
};
use tenta_kernels::fixture::{Fixture as KernelFixture, domain_hash};
use tenta_kernels::{
    ArtifactSourceClass, DriverVersion, KernelCostEstimate, KernelKey, KernelKeyDraft,
    KernelRegistry, StateKernelAccessProfileId, SupportResult,
};
use tenta_quant::{
    BackendId, ElementType, ExecutionMode, KernelVersion, NumericRegistry, SemanticName,
    ShapeClassId, standard_alias,
};
use tenta_telemetry::{
    AnswerAgreement, ClauseFailure, ContextTokens, DeclaredWarmup, EnvironmentLabel,
    EnvironmentRecord, HostEnvironment, MeasuredPath, MeasuredPathToken, Measurement,
    MeasurementConditions, MetricKind, Recorded, Reduction, Reported, ResultClass, TrialSet,
    UnavailableReason,
};

fn registry() -> NumericRegistry {
    NumericRegistry::with_standard_formats().expect("registry")
}

fn element(registry: &NumericRegistry, alias: &str) -> ElementType {
    ElementType::Float(tenta_quant::FloatType::new(
        standard_alias(registry, alias).expect("alias"),
    ))
}

/// A registry holding two launch variants of one kernel, and the identities they answer with.
///
/// Everything here comes from `tenta-kernels`: the keys are built through its checked constructor,
/// the kernels are registered through its registry, and the identities are read off the descriptors
/// the registry stored. Nothing in this file writes a candidate identity by hand, which is what
/// makes the "outside the legal set" test mean something.
struct Variants {
    registry: KernelRegistry,
    keys: Vec<KernelKey>,
    first: tenta_quant::RegisteredSemanticId,
    second: tenta_quant::RegisteredSemanticId,
}

fn variants() -> Variants {
    let fixture = KernelFixture::new().expect("kernel fixture");
    let base = fixture.key().expect("key");
    let other = KernelKey::new(
        KernelKeyDraft {
            op: base.op().clone(),
            input_types: base.input_types().to_vec(),
            output_types: base.output_types().to_vec(),
            // A second physical layout: the same kernel, tiled differently.
            layouts: vec![fixture.layout(8192)],
            quant: base.quant().cloned(),
            state_access: base.state_access().to_vec(),
            target: base.target().clone(),
            required_capabilities: base.required_capabilities().clone(),
            shape_class: base.shape_class().clone(),
            execution_mode: base.execution_mode(),
        },
        &fixture.registry,
    )
    .expect("second key");

    let mut registry = KernelRegistry::new();
    for (name, key) in [("wmma", base.clone()), ("wave32", other.clone())] {
        registry
            .register(Arc::new(
                fixture
                    .kernel_named(
                        name,
                        key,
                        SupportResult::Supported,
                        KernelCostEstimate::zero(),
                        ArtifactSourceClass::RuntimeEmitted,
                    )
                    .expect("kernel"),
            ))
            .expect("registration");
    }
    let first = registry
        .select(&base)
        .expect("first")
        .descriptor()
        .identity()
        .clone();
    let second = registry
        .select(&other)
        .expect("second")
        .descriptor()
        .identity()
        .clone();
    Variants {
        registry,
        keys: vec![base, other],
        first,
        second,
    }
}

fn access(name: &str) -> StateKernelAccessProfileId {
    StateKernelAccessProfileId::of(&StateKernelAccessProfile {
        operation: StateAccessOperation::Append,
        encoding: StateEncodingProfilePattern::new(name, 1).expect("pattern"),
        phase: StateEncodingPhase::InUse,
        layout: StateLayoutClass::Paged,
        alignment: AlignmentRequirement(128),
        mutable_access: true,
    })
    .expect("profile identity")
}

fn base_key(registry: &NumericRegistry) -> AutotuneKey {
    key_with_encoding(registry, StateEncodingPhase::InUse, StateLayoutClass::Paged)
}

/// The base key with the state encoding phase and layout class chosen.
///
/// One constructor call for both, so the nine (phase, layout) pairs below and the base key are the
/// same list of eleven components read twice rather than two lists.
fn key_with_encoding(
    registry: &NumericRegistry,
    phase: StateEncodingPhase,
    layout: StateLayoutClass,
) -> AutotuneKey {
    AutotuneKey::new(
        DeviceFingerprint::new(
            PhysicalDeviceId::new(7).expect("device"),
            HardwareIdentity::Pci {
                domain: 0,
                bus: 7,
                device: 0,
                function: 0,
            },
            AdapterPathKind::new("native-kfd", 1).expect("kind"),
        ),
        DriverVersion::new(SemanticName::new("amdgpu").expect("name"), 6),
        BackendVersion::new(BackendId::new("amd-gfx1201").expect("backend"), 1),
        PowerMode::new(SemanticName::new("performance").expect("name"), 1),
        KernelVersion::new(SemanticName::new("q4-gemm-wmma").expect("name"), 3),
        ShapeClassId::new("decode-1").expect("class"),
        element(registry, "fp16"),
        None,
        vec![access("kv-in-use")],
        StateEncodingContext::new(
            StateEncodingProfilePattern::new("kv-in-use", 1).expect("pattern"),
            phase,
            layout,
        ),
        ExecutionMode::Deterministic,
    )
}

/// The base key with exactly one component changed.
///
/// One function, eleven arms, no wildcard: a component added to `KeyComponent::ALL` without a
/// variation here stops compiling.
fn varied(registry: &NumericRegistry, component: KeyComponent) -> AutotuneKey {
    let base = base_key(registry);
    let device = DeviceFingerprint::new(
        PhysicalDeviceId::new(7).expect("device"),
        HardwareIdentity::Pci {
            domain: 0,
            bus: 7,
            device: 0,
            function: 0,
        },
        AdapterPathKind::new("native-kfd", 1).expect("kind"),
    );
    let mut parts = (
        device,
        DriverVersion::new(SemanticName::new("amdgpu").expect("name"), 6),
        BackendVersion::new(BackendId::new("amd-gfx1201").expect("backend"), 1),
        PowerMode::new(SemanticName::new("performance").expect("name"), 1),
        KernelVersion::new(SemanticName::new("q4-gemm-wmma").expect("name"), 3),
        ShapeClassId::new("decode-1").expect("class"),
        element(registry, "fp16"),
        None,
        vec![access("kv-in-use")],
        StateEncodingContext::new(
            StateEncodingProfilePattern::new("kv-in-use", 1).expect("pattern"),
            StateEncodingPhase::InUse,
            StateLayoutClass::Paged,
        ),
        ExecutionMode::Deterministic,
    );
    match component {
        KeyComponent::DeviceFingerprint => {
            // The other of the two identical cards: same model, same driver, different silicon.
            parts.0 = DeviceFingerprint::new(
                PhysicalDeviceId::new(7).expect("device"),
                HardwareIdentity::Pci {
                    domain: 0,
                    bus: 8,
                    device: 0,
                    function: 0,
                },
                AdapterPathKind::new("native-kfd", 1).expect("kind"),
            );
        }
        KeyComponent::DriverVersion => {
            parts.1 = DriverVersion::new(SemanticName::new("amdgpu").expect("name"), 7);
        }
        KeyComponent::BackendVersion => {
            parts.2 = BackendVersion::new(BackendId::new("amd-gfx1201").expect("backend"), 2);
        }
        KeyComponent::PowerMode => {
            parts.3 = PowerMode::new(SemanticName::new("power-saving").expect("name"), 1);
        }
        KeyComponent::KernelVersion => {
            parts.4 = KernelVersion::new(SemanticName::new("q4-gemm-wmma").expect("name"), 4);
        }
        KeyComponent::ShapeClass => {
            parts.5 = ShapeClassId::new("prefill-512").expect("class");
        }
        KeyComponent::DataType => {
            parts.6 = element(registry, "bf16");
        }
        KeyComponent::Quantization => {
            parts.7 = Some(quant_spec(registry));
        }
        KeyComponent::StateAccessProfiles => {
            parts.8 = vec![access("kv-at-rest")];
        }
        KeyComponent::StateEncoding => {
            parts.9 = StateEncodingContext::new(
                StateEncodingProfilePattern::new("kv-in-use", 1).expect("pattern"),
                StateEncodingPhase::AtRest,
                StateLayoutClass::Paged,
            );
        }
        KeyComponent::ExecutionMode => {
            parts.10 = ExecutionMode::Fast;
        }
    }
    let varied = AutotuneKey::new(
        parts.0, parts.1, parts.2, parts.3, parts.4, parts.5, parts.6, parts.7, parts.8, parts.9,
        parts.10,
    );
    assert_ne!(varied, base, "{component} produced the base key");
    varied
}

fn quant_spec(registry: &NumericRegistry) -> tenta_quant::QuantSpecId {
    tenta_quant::QuantSpec::validate(
        tenta_quant::QuantSpecDraft {
            storage: standard_alias(registry, "int8").expect("int8"),
            compute: standard_alias(registry, "fp16").expect("fp16"),
            accumulator: standard_alias(registry, "fp32").expect("fp32"),
            group_size: None,
            scale_layout: tenta_quant::ScaleLayout::PerTensor,
            zero_point: tenta_quant::ZeroPointMode::Absent,
            block_shape: None,
            rounding: tenta_quant::RoundingMode::NearestTiesToEven,
            saturation: tenta_quant::SaturationMode::Saturate,
        },
        registry,
    )
    .expect("spec")
    .id()
    .expect("id")
}

/// A plain host stamp for fixtures. The versions are observed provenance and compared with nothing
/// (ADR-0030), so any complete stamp will do.
fn fixture_host() -> HostEnvironment {
    HostEnvironment::new(
        Recorded::Measured(EnvironmentLabel::new("6.12.0-fixture").expect("release")),
        Recorded::Measured(23),
        Recorded::Measured(3_430),
    )
}

fn environment() -> EnvironmentRecord {
    EnvironmentRecord::new(
        fixture_host(),
        Recorded::Measured(EnvironmentLabel::new("r9700").expect("label")),
        Recorded::Measured(EnvironmentLabel::new("amdgpu-6").expect("label")),
        Recorded::Unavailable(UnavailableReason::NotCollected),
        Recorded::Unavailable(UnavailableReason::NoSensor),
        Recorded::Unavailable(UnavailableReason::NoSensor),
        Recorded::Unavailable(UnavailableReason::NoSensor),
        Recorded::Unavailable(UnavailableReason::NoSensor),
        Recorded::Unavailable(UnavailableReason::NotCollected),
    )
}

fn conditions() -> MeasurementConditions {
    MeasurementConditions::new(
        PhysicalDeviceId::new(7).expect("device"),
        EnvironmentLabel::new("bielik-7b").expect("label"),
        ContextTokens::new(4096).expect("context"),
    )
}

/// The digest a trial answers with, so a test can build agreeing and disagreeing runs.
fn answer(label: &str) -> tenta_core_types::ContentHash {
    domain_hash("autotune-trial-answer", 1, label).expect("answer digest")
}

/// One answer per trial, all the same: what a correct run of one candidate produces.
fn agreeing(count: usize) -> Vec<tenta_core_types::ContentHash> {
    vec![answer("the-one-answer"); count]
}

/// Ten trials with a controlled spread, so the coefficient of variation is a number the test can
/// reason about rather than a constant nobody checked.
///
/// Built with `counted_agreeing`, because an entry cannot be admitted from a set whose answers
/// nobody compared: `ADR-0003`'s answer-agreement clause is one of the six `AutotuneEntry::admit`
/// applies, and `AnswerAgreement::NotRecorded` is a refusal there exactly as it is at the gate.
fn trials(values: Vec<f64>, attempted: u32) -> TrialSet {
    let answers = agreeing(values.len());
    TrialSet::counted_agreeing(
        MeasuredPathToken::diagnostic(),
        MetricKind::DecodeTokensPerSecond,
        attempted,
        values,
        &answers,
    )
    .expect("trial set")
}

/// The same shape, with the answers left uncompared: the honest absence the gate refuses.
fn trials_without_answers(values: Vec<f64>, attempted: u32) -> TrialSet {
    TrialSet::counted(
        MeasuredPathToken::diagnostic(),
        MetricKind::DecodeTokensPerSecond,
        attempted,
        values,
    )
    .expect("trial set")
}

fn tight_ten() -> Vec<f64> {
    vec![29.4, 29.5, 29.3, 29.4, 29.5, 29.4, 29.3, 29.5, 29.4, 29.4]
}

fn measurement(values: Vec<f64>, attempted: u32, warmup: u32) -> Measurement {
    measurement_with(values, attempted, warmup, environment())
}

fn measurement_with(
    values: Vec<f64>,
    attempted: u32,
    warmup: u32,
    environment: EnvironmentRecord,
) -> Measurement {
    Measurement::new(
        conditions(),
        DeclaredWarmup::of(warmup),
        Reduction::mean_of(&trials(values, attempted)).expect("mean"),
        environment,
    )
}

fn admitted(
    registry: &NumericRegistry,
    candidate: tenta_quant::RegisteredSemanticId,
    values: Vec<f64>,
) -> AutotuneEntry {
    AutotuneEntry::admit(candidate, measurement(values, 10, 1), &base_key(registry))
        .expect("admitted")
}

// ---- the key ------------------------------------------------------------------------------------

#[test]
fn autotune_key_covers_all_context() {
    let registry = registry();
    let base = base_key(&registry).identity().expect("identity");
    let mut seen = Vec::new();
    for component in KeyComponent::ALL {
        let key = varied(&registry, component);
        let identity = key.identity().expect("identity");
        assert_ne!(identity, base, "{component} does not change the key");
        seen.push((component, identity));
    }
    assert_eq!(seen.len(), 11, "chapter 13 names eleven components");
    for (component, identity) in &seen {
        for (other, second) in &seen {
            if component != other {
                assert_ne!(identity, second, "{component} and {other} collide");
            }
        }
    }
    // And each variation names itself when compared with the base.
    for component in KeyComponent::ALL {
        assert_eq!(
            base_key(&registry).first_difference(&varied(&registry, component)),
            Some(component)
        );
    }
}

#[test]
fn the_validity_conditions_come_off_the_key() {
    // Five of the eleven are validity conditions and six are not; the list is derived, not written
    // twice.
    let conditions: Vec<_> = KeyComponent::ALL
        .into_iter()
        .filter_map(KeyComponent::validity_condition)
        .collect();
    assert_eq!(conditions.len(), 5);
    assert_eq!(conditions, ValidityCondition::ALL.to_vec());
    // Structural: there is exactly one place the five are listed as fields.
    let source = include_str!("key.rs");
    assert_eq!(source.matches("pub struct ValidityConditions {").count(), 1);
    assert_eq!(source.matches("pub fn validity(&self)").count(), 1);
}

// ---- the entry ----------------------------------------------------------------------------------

#[test]
fn autotune_entry_requires_adr0003_statistics() {
    let registry = registry();
    let key = base_key(&registry);

    let variants = variants();
    // 1. Fewer than ten counted trials.
    let nine = tight_ten().into_iter().take(9).collect::<Vec<_>>();
    assert!(matches!(
        AutotuneEntry::admit(variants.first.clone(), measurement(nine, 9, 1), &key),
        Err(AutotuneRefusal::NotAMeasurement(
            ClauseFailure::TooFewCountedTrials {
                required: 10,
                counted: 9
            }
        ))
    ));

    // 2. Not the arithmetic mean. The best-of-N reduction has no interval and no coefficient of
    //    variation, and it is refused before either is asked for.
    let best = Measurement::new(
        conditions(),
        DeclaredWarmup::of(1),
        Reduction::best_of(&trials(tight_ten(), 10)).expect("best"),
        environment(),
    );
    assert!(matches!(
        AutotuneEntry::admit(variants.first.clone(), best, &key),
        Err(AutotuneRefusal::NotAMeasurement(
            ClauseFailure::ReductionIsNotTheMean { .. }
        ))
    ));

    // 3. No deviation and no interval: fewer than two trials cannot produce either, so the
    //    statistics themselves refuse before an entry is attempted.
    assert!(matches!(
        Reduction::mean_of(&trials(vec![29.4], 1)),
        Err(tenta_telemetry::TelemetryError::SampleDeviationUndefined { trials: 1 })
    ));

    // 4. No declared warm-up.
    assert!(matches!(
        AutotuneEntry::admit(
            variants.first.clone(),
            measurement(tight_ten(), 10, 0),
            &key
        ),
        Err(AutotuneRefusal::NotAMeasurement(
            ClauseFailure::WarmupNotDeclared {
                required: 1,
                declared: 0
            }
        ))
    ));

    // 5. A coefficient of variation above three percent.
    let noisy = vec![29.4, 31.0, 27.5, 30.2, 28.1, 31.4, 27.2, 30.9, 28.6, 31.7];
    let entry = AutotuneEntry::admit(variants.first.clone(), measurement(noisy, 10, 1), &key);
    match entry {
        Err(AutotuneRefusal::NotAMeasurement(ClauseFailure::VariationAboveThreshold {
            observed,
            threshold,
        })) => {
            assert!(observed > 0.03);
            assert!((threshold - 0.03).abs() < f64::EPSILON);
        }
        other => panic!("a cell above the bound was admitted: {other:?}"),
    }

    // The baseline is admitted, so each refusal above is caused by the one thing it changed, and
    // the entry carries the statistics, the interval and the conditions.
    let good = AutotuneEntry::admit(variants.first, measurement(tight_ten(), 10, 1), &key)
        .expect("admitted");
    assert_eq!(good.statistics().trials(), 10);
    assert_eq!(good.interval().degrees_of_freedom(), 9);
    assert!((good.interval().t() - 2.262).abs() < 1e-9);
    assert!(good.statistics().coefficient_of_variation() <= 0.03);
    assert!(good.statistics().sample_deviation() > 0.0);
    assert!(good.still_valid(&key).is_ok());
}

#[test]
fn an_entry_admits_exactly_the_clauses_its_declaration_names() {
    // The two lists this crate has to keep in step are `GateResult::admit`'s clauses and the ones
    // named at `AutotuneEntry`'s declaration. Neither is read from the other, so the drift that
    // let five silently become "the one place this crate differs" is caught here by counting both
    // from source rather than from a sentence about them.
    let entry = include_str!("entry.rs");
    let admit = entry
        .split_once("pub fn admit(")
        .expect("there is one admit")
        .1;
    let applied: Vec<&str> = [
        "ReductionIsNotTheMean",
        "TrialsDiscardedAfterTheFact",
        "TrialsDidNotAgree",
        "TooFewCountedTrials",
        "WarmupNotDeclared",
        "VariationAboveThreshold",
    ]
    .into_iter()
    .collect();
    for clause in &applied {
        assert!(
            admit.contains(clause),
            "the constructor no longer applies {clause}, which its declaration says it does"
        );
    }
    // Six applied, and exactly six: a `ClauseFailure` reached from `admit` that is not on the
    // list is a clause the declaration does not describe.
    assert_eq!(
        admit.matches("ClauseFailure::").count(),
        applied.len(),
        "the constructor applies a number of clauses its declaration does not name"
    );
    // And the three it does not apply are named, with a reason, in the same file — so a reader
    // finds the omission at the declaration rather than by diffing two crates.
    for excluded in [
        "MeasuredPathIsNotProduction",
        "ContextOutsideGateMatrix",
        "EnvironmentFieldMissingForGate",
    ] {
        assert!(
            entry.contains(excluded),
            "{excluded} is neither applied nor accounted for"
        );
        assert!(
            !admit.contains(excluded),
            "{excluded} is listed as not applied and is applied"
        );
    }
}

#[test]
fn an_entry_is_refused_when_its_trials_did_not_agree() {
    // `ADR-0003` §Collection: every trial must answer the same, and a cell in which two answered
    // differently is not counted. The clause is invisible to a mean, a deviation or an interval,
    // so an entry that never asked would rank the fastest *wrong* kernel variant first.
    let registry = registry();
    let key = base_key(&registry);
    let variants = variants();

    // 1. Answers nobody compared. An honest absence, and a refusal — not the value that looks
    //    like a pass.
    let unchecked = Measurement::new(
        conditions(),
        DeclaredWarmup::of(1),
        Reduction::mean_of(&trials_without_answers(tight_ten(), 10)).expect("mean"),
        environment(),
    );
    assert_eq!(
        unchecked.answers(),
        AnswerAgreement::NotRecorded,
        "this case is only sharp while the set really carries no agreement"
    );
    assert!(matches!(
        AutotuneEntry::admit(variants.first.clone(), unchecked, &key),
        Err(AutotuneRefusal::NotAMeasurement(
            ClauseFailure::TrialsDidNotAgree {
                agreement: AnswerAgreement::NotRecorded
            }
        ))
    ));

    // 2. Answers that were compared and differed. This one never reaches `admit`: the run ends in
    //    an error where the answers still exist, which is what the ADR asks for — an error, not a
    //    mean over two different answers.
    let mut answers = agreeing(10);
    answers[6] = answer("a-different-answer");
    assert!(
        TrialSet::counted_agreeing(
            MeasuredPathToken::diagnostic(),
            MetricKind::DecodeTokensPerSecond,
            10,
            tight_ten(),
            &answers,
        )
        .is_err(),
        "a disagreeing run became a trial set"
    );

    // 3. And the harness cannot produce an unchecked set at all: a workload whose seventh run
    //    answers differently ends the collection instead of averaging over it.
    let harness = AutotuneHarness::declaring(DeclaredWarmup::of(1)).expect("harness");
    let counted = Cell::new(0_u32);
    let outcome = harness.collect(
        MeasuredPathToken::diagnostic(),
        MetricKind::DecodeTokensPerSecond,
        |role| {
            if role == TrialRole::Counted {
                counted.set(counted.get() + 1);
            }
            let label = if counted.get() == 7 {
                "a-different-answer"
            } else {
                "the-one-answer"
            };
            Ok(TrialOutcome::new(29.4, answer(label)))
        },
    );
    assert!(outcome.is_err(), "a disagreeing collection was admitted");

    // 4. The agreeing collection is admitted, so the three refusals above are caused by the answer
    //    and by nothing else about the shape of the run.
    let agreed = harness
        .collect(
            MeasuredPathToken::diagnostic(),
            MetricKind::DecodeTokensPerSecond,
            |_| Ok(TrialOutcome::new(29.4, answer("the-one-answer"))),
        )
        .expect("collected");
    assert_eq!(agreed.provenance().answers(), AnswerAgreement::Checked);
}

#[test]
fn autotune_rejects_single_trial_selection() {
    let registry = registry();
    let key = base_key(&registry);
    // A single run cannot even become a reduction: the sample deviation divides by `n - 1`.
    assert!(Reduction::mean_of(&trials(vec![29.4], 1)).is_err());
    // Two runs can, and the entry is still refused — ten are required.
    let variants = variants();
    let two = measurement(vec![29.4, 29.5], 2, 1);
    assert!(matches!(
        AutotuneEntry::admit(variants.first, two, &key),
        Err(AutotuneRefusal::NotAMeasurement(
            ClauseFailure::TooFewCountedTrials { counted: 2, .. }
        ))
    ));
    // And a cache with nothing admitted has nothing to choose: a refusal, never a default.
    let cache = AutotuneCache::new();
    assert!(matches!(
        cache.entries(&key),
        Err(AutotuneRefusal::NothingMeasured)
    ));
    // Structural: there is no constructor taking a mean, a best, or a single value.
    let source = include_str!("entry.rs");
    assert_eq!(source.matches("pub fn admit(").count(), 1);
    for forbidden in ["fn of_mean", "fn from_value", "fn single", "mean: f64"] {
        assert!(!source.contains(forbidden), "entry.rs contains {forbidden}");
    }
}

#[test]
fn autotune_discards_nothing_after_the_fact() {
    // Structural. The harness is read as text: nothing in it filters, sorts, ranks or compares a
    // trial value, and `attempted` is the loop bound rather than a caller's number.
    let source = include_str!("harness.rs");
    let collect = source
        .split_once("pub fn collect<Workload>(")
        .expect("collect is present")
        .1;
    for forbidden in [
        ".filter(",
        ".retain(",
        ".sort(",
        ".sort_by(",
        ".max(",
        ".min(",
        "partial_cmp",
        "fold(",
        "> value",
        "value >",
        "value <",
    ] {
        assert!(
            !collect.contains(forbidden),
            "the collection contains {forbidden}"
        );
    }
    assert!(
        collect.contains("TrialSet::counted_agreeing(\n            path, metric, counted, values, &answers,\n        )"),
        "the trial set is not handed every counted value together with every answer"
    );
    assert!(
        !collect.contains("TrialSet::counted("),
        "a collection path builds a set whose answers nobody compared"
    );
    assert!(
        !source.contains("fn discard"),
        "the harness offers a discard"
    );

    // And the value half: a real collection runs the declared warm-up plus exactly ten counted
    // trials, keeps all ten, and reports no discard.
    let harness = AutotuneHarness::declaring(DeclaredWarmup::of(2)).expect("harness");
    let warmups = Cell::new(0_u32);
    let counted = Cell::new(0_u32);
    let set = harness
        .collect(
            MeasuredPathToken::diagnostic(),
            MetricKind::DecodeTokensPerSecond,
            |role| {
                match role {
                    TrialRole::Warmup => warmups.set(warmups.get() + 1),
                    TrialRole::Counted => counted.set(counted.get() + 1),
                }
                Ok(TrialOutcome::new(
                    29.0 + f64::from(counted.get()) / 100.0,
                    answer("the-one-answer"),
                ))
            },
        )
        .expect("collected");
    assert_eq!(warmups.get(), 2);
    assert_eq!(counted.get(), 10);
    assert_eq!(set.len(), 10);
    assert_eq!(set.provenance().attempted(), 10);
    assert_eq!(set.provenance().discarded_after_the_fact(), 0);

    // A warm-up below the protocol's minimum is refused when the harness is built, so no run
    // happens under a warm-up nobody declared.
    assert!(matches!(
        AutotuneHarness::declaring(DeclaredWarmup::of(0)),
        Err(AutotuneRefusal::WarmupBelowProtocol {
            required: 1,
            declared: 0
        })
    ));

    // A failing trial ends the collection naming its index. That is a trial that did not happen,
    // not a trial dropped for what it said.
    let attempts = Cell::new(0_u32);
    let outcome = harness.collect(
        MeasuredPathToken::diagnostic(),
        MetricKind::DecodeTokensPerSecond,
        |role| {
            if role == TrialRole::Counted {
                attempts.set(attempts.get() + 1);
                if attempts.get() == 4 {
                    return Err(AutotuneRefusal::NothingMeasured);
                }
            }
            Ok(TrialOutcome::new(29.4, answer("the-one-answer")))
        },
    );
    assert!(matches!(
        outcome,
        Err(AutotuneRefusal::TrialFailed { at: 3 })
    ));
}

#[test]
fn autotune_validity_conditions_invalidate_entry() {
    let registry = registry();
    let key = base_key(&registry);
    let variants = variants();
    let entry = admitted(&registry, variants.first, tight_ten());
    assert!(entry.still_valid(&key).is_ok());

    let expected = [
        (
            KeyComponent::DeviceFingerprint,
            ValidityCondition::DeviceFingerprint,
        ),
        (
            KeyComponent::DriverVersion,
            ValidityCondition::DriverVersion,
        ),
        (
            KeyComponent::BackendVersion,
            ValidityCondition::BackendVersion,
        ),
        (KeyComponent::PowerMode, ValidityCondition::PowerMode),
        (
            KeyComponent::KernelVersion,
            ValidityCondition::KernelVersion,
        ),
    ];
    for (component, condition) in expected {
        let changed = varied(&registry, component);
        assert!(
            matches!(
                entry.still_valid(&changed),
                Err(AutotuneRefusal::EntryInvalidated { condition: found }) if found == condition
            ),
            "{component} did not invalidate the entry"
        );
        assert_eq!(entry.invalidating_condition(&changed), Some(condition));
    }

    // The six that are not validity conditions do not invalidate — they make the request about
    // something else, and the *key* keeps those apart, so the entry is never consulted for them.
    for component in KeyComponent::ALL
        .into_iter()
        .filter(|component| component.validity_condition().is_none())
    {
        let other = varied(&registry, component);
        assert!(
            entry.still_valid(&other).is_ok(),
            "{component} was treated as a validity condition"
        );
        assert_ne!(
            other.identity().expect("identity"),
            key.identity().expect("identity"),
            "{component} does not separate the two keys"
        );
    }

    // ...and the cache refuses to serve an entry across a changed condition.
    let mut cache = AutotuneCache::new();
    cache.store(&key, entry).expect("stored");
    let stale = varied(&registry, KeyComponent::DriverVersion);
    // A different key is a different slot, so the honest answer there is that nothing was measured.
    assert!(matches!(
        cache.entries(&stale),
        Err(AutotuneRefusal::NothingMeasured)
    ));
    assert!(cache.entries(&key).is_ok());
}

// ---- the cache ----------------------------------------------------------------------------------

/// Two candidates whose intervals overlap were not told apart, and a choice between them does not
/// reproduce: the harness run five times against the real registry picked the smaller map four
/// times and the larger one once, with every run inside `CV <= 3%`. `ADR-0003` bounds the variation
/// inside one candidate's trials; nothing in it compares two of them. So the comparison refuses.
#[test]
fn a_win_inside_the_rivals_interval_is_a_refusal() {
    let registry = registry();
    let key = base_key(&registry);
    let variants = variants();
    let legal = LegalCandidates::of(&variants.registry, &variants.keys).expect("legal");

    // Two means four hundredths apart, each with a half-width far wider than that distance.
    let mut overlapping = AutotuneCache::new();
    overlapping
        .store(
            &key,
            admitted(&registry, variants.first.clone(), tight_ten()),
        )
        .expect("stored");
    overlapping
        .store(
            &key,
            admitted(
                &registry,
                variants.second.clone(),
                vec![29.4, 29.5, 29.3, 29.4, 29.5, 29.4, 29.3, 29.5, 29.4, 29.5],
            ),
        )
        .expect("stored");
    match overlapping.choose(&key, &legal) {
        Err(AutotuneRefusal::CandidatesDoNotSeparate { winner, rival }) => {
            assert_ne!(*winner, *rival, "a candidate does not fail against itself");
        }
        other => panic!("a win by less than the two half-widths was accepted: {other:?}"),
    }

    // The same two candidates, separated by more than the two half-widths added together, are
    // ranked — the rule refuses an unreproducible choice, not every choice.
    let mut separated = AutotuneCache::new();
    separated
        .store(
            &key,
            admitted(&registry, variants.first.clone(), tight_ten()),
        )
        .expect("stored");
    separated
        .store(
            &key,
            admitted(
                &registry,
                variants.second.clone(),
                vec![45.0, 45.1, 44.9, 45.0, 45.2, 45.0, 44.9, 45.1, 45.0, 45.0],
            ),
        )
        .expect("stored");
    assert_eq!(
        separated.choose(&key, &legal).expect("chosen"),
        variants.second
    );

    // One candidate has no rival to separate from, and is chosen.
    let mut alone = AutotuneCache::new();
    alone
        .store(
            &key,
            admitted(&registry, variants.first.clone(), tight_ten()),
        )
        .expect("stored");
    let only = LegalCandidates::of(&variants.registry, &variants.keys[..1]).expect("legal");
    assert_eq!(alone.choose(&key, &only).expect("chosen"), variants.first);
}

#[test]
fn a_choice_is_made_only_among_legal_candidates() {
    let registry = registry();
    let key = base_key(&registry);
    let variants = variants();
    let mut cache = AutotuneCache::new();
    cache
        .store(
            &key,
            admitted(&registry, variants.first.clone(), tight_ten()),
        )
        .expect("stored");
    cache
        .store(
            &key,
            admitted(
                &registry,
                variants.second.clone(),
                vec![31.0, 31.1, 30.9, 31.0, 31.2, 31.0, 30.9, 31.1, 31.0, 31.0],
            ),
        )
        .expect("stored");

    // The legal set is the registry's answer for the keys the compiler legalised, built here from
    // both of them.
    let legal = LegalCandidates::of(&variants.registry, &variants.keys).expect("legal");
    assert_eq!(legal.len(), 2);
    // With both legal, the faster one wins — and "faster" is the metric's direction, not a
    // hard-coded `max`.
    assert_eq!(cache.choose(&key, &legal).expect("chosen"), variants.second);

    // With one of them outside the legal set — the registry was asked about one key only — the
    // choice is refused rather than falling back to the legal one: a measurement of a variant the
    // compiler did not produce is a finding.
    let narrowed = LegalCandidates::of(&variants.registry, &variants.keys[..1]).expect("legal");
    assert_eq!(narrowed.len(), 1);
    assert!(matches!(
        cache.choose(&key, &narrowed),
        Err(AutotuneRefusal::CandidateOutsideLegalSet)
    ));

    // And an empty legal set — which is what the registry answers for a key with no exact match —
    // chooses nothing. The empty set here is the registry's own answer, not a hand-made value.
    let unregistered = unregistered_key();
    let none = LegalCandidates::of(&variants.registry, &[unregistered]).expect("legal");
    assert!(none.is_empty());
    assert!(matches!(
        cache.choose(&key, &none),
        Err(AutotuneRefusal::CandidateOutsideLegalSet)
    ));
}

/// A well-formed kernel key nothing is registered under.
fn unregistered_key() -> KernelKey {
    let fixture = KernelFixture::new().expect("kernel fixture");
    let base = fixture.key().expect("key");
    KernelKey::new(
        KernelKeyDraft {
            op: base.op().clone(),
            input_types: base.input_types().to_vec(),
            output_types: base.output_types().to_vec(),
            layouts: vec![fixture.layout(16_384)],
            quant: base.quant().cloned(),
            state_access: base.state_access().to_vec(),
            target: base.target().clone(),
            required_capabilities: base.required_capabilities().clone(),
            shape_class: base.shape_class().clone(),
            execution_mode: base.execution_mode(),
        },
        &fixture.registry,
    )
    .expect("key")
}

#[test]
fn a_duration_is_compared_the_way_a_duration_should_be() {
    let registry = registry();
    let key = base_key(&registry);
    let variants = variants();
    let latency = |name: tenta_quant::RegisteredSemanticId, values: Vec<f64>| {
        let answers = agreeing(values.len());
        let set = TrialSet::counted_agreeing(
            MeasuredPathToken::diagnostic(),
            MetricKind::SchedulerDelay,
            10,
            values,
            &answers,
        )
        .expect("trials");
        AutotuneEntry::admit(
            name,
            Measurement::new(
                conditions(),
                DeclaredWarmup::of(1),
                Reduction::mean_of(&set).expect("mean"),
                environment(),
            ),
            &key,
        )
        .expect("admitted")
    };
    let mut cache = AutotuneCache::new();
    cache
        .store(
            &key,
            latency(
                variants.first.clone(),
                vec![
                    900.0, 901.0, 899.0, 900.0, 902.0, 900.0, 899.0, 901.0, 900.0, 900.0,
                ],
            ),
        )
        .expect("stored");
    cache
        .store(
            &key,
            latency(
                variants.second.clone(),
                vec![
                    400.0, 401.0, 399.0, 400.0, 402.0, 400.0, 399.0, 401.0, 400.0, 400.0,
                ],
            ),
        )
        .expect("stored");
    let legal = LegalCandidates::of(&variants.registry, &variants.keys).expect("legal");
    // Smaller is better for a duration. A fold with `max` would have chosen the slower one.
    assert_eq!(cache.choose(&key, &legal).expect("chosen"), variants.second);
}

#[test]
fn two_metrics_are_not_ranked_against_each_other() {
    let registry = registry();
    let key = base_key(&registry);
    let variants = variants();
    let mut cache = AutotuneCache::new();
    cache
        .store(
            &key,
            admitted(&registry, variants.first.clone(), tight_ten()),
        )
        .expect("stored");
    let latency_set = TrialSet::counted_agreeing(
        MeasuredPathToken::diagnostic(),
        MetricKind::SchedulerDelay,
        10,
        vec![
            400.0, 401.0, 399.0, 400.0, 402.0, 400.0, 399.0, 401.0, 400.0, 400.0,
        ],
        &agreeing(10),
    )
    .expect("trials");
    cache
        .store(
            &key,
            AutotuneEntry::admit(
                variants.second.clone(),
                Measurement::new(
                    conditions(),
                    DeclaredWarmup::of(1),
                    Reduction::mean_of(&latency_set).expect("mean"),
                    environment(),
                ),
                &key,
            )
            .expect("admitted"),
        )
        .expect("stored");
    let legal = LegalCandidates::of(&variants.registry, &variants.keys).expect("legal");
    assert!(matches!(
        cache.choose(&key, &legal),
        Err(AutotuneRefusal::IncomparableCandidates)
    ));
}

#[test]
fn a_second_measurement_of_one_candidate_is_a_finding() {
    let registry = registry();
    let key = base_key(&registry);
    let variants = variants();
    let mut cache = AutotuneCache::new();
    cache
        .store(
            &key,
            admitted(&registry, variants.first.clone(), tight_ten()),
        )
        .expect("stored");
    assert!(matches!(
        cache.store(&key, admitted(&registry, variants.first, tight_ten())),
        Err(AutotuneRefusal::DuplicateEntry)
    ));
    assert_eq!(cache.entries(&key).expect("entries").len(), 1);
    assert_eq!(cache.len(), 1);
}

#[test]
fn an_autotuning_number_is_never_a_gate_number() {
    let registry = registry();
    let entry = admitted(&registry, variants().first, tight_ten());
    // The class is a property of the type, not a field, and the citation prints it.
    assert_eq!(
        <tenta_telemetry::DiagnosticObservation as Reported>::CLASS,
        ResultClass::Diagnostic
    );
    let citation = entry.citation();
    assert!(citation.contains("diagnostic"), "{citation}");
    assert!(citation.contains("mean-of-trials(n=10)"), "{citation}");
    assert!(citation.contains("cv="), "{citation}");
    assert!(
        citation.contains("discarded-after-the-fact=0"),
        "{citation}"
    );
    // Structural: nothing in this crate names the gate type.
    for file in [
        include_str!("cache.rs"),
        include_str!("canonical.rs"),
        include_str!("entry.rs"),
        include_str!("error.rs"),
        include_str!("harness.rs"),
        include_str!("key.rs"),
        include_str!("lib.rs"),
    ] {
        let code: String = file
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!code.contains("GateResult"), "a file names GateResult");
    }
}

#[test]
fn the_path_travels_with_the_trials() {
    let registry = registry();
    let entry = admitted(&registry, variants().first, tight_ten());
    // Read off the trials, not declared beside the number: an autotuning run is a diagnostic
    // harness run and says so, and nothing in this crate can re-declare it.
    assert_eq!(entry.path(), MeasuredPath::DiagnosticHarness);
    assert_eq!(entry.metric(), MetricKind::DecodeTokensPerSecond);
}

// ---- dependency whitelist ------------------------------------------------------------------------

#[test]
fn the_autotune_crate_depends_on_exactly_these_crates() {
    let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .expect("the crate's own manifest");
    let table = manifest
        .split_once("\n[dependencies]\n")
        .expect("a dependencies table")
        .1
        .split("\n[")
        .next()
        .expect("the table ends")
        .to_owned();
    let mut found: Vec<String> = table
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
    assert_eq!(
        found,
        [
            "sha2",
            "tenta-core-types",
            "tenta-device",
            "tenta-kernels",
            "tenta-quant",
            "tenta-telemetry",
        ],
        "the whole dependency set changed; a new edge needs a card, not a line"
    );
    let development = manifest
        .split_once("\n[dev-dependencies]\n")
        .expect("a dev-dependencies table")
        .1
        .split("\n[")
        .next()
        .expect("the table ends")
        .to_owned();
    assert!(
        development.trim().starts_with("tenta-kernels ="),
        "the tests link something else"
    );
    assert_eq!(development.trim().lines().count(), 1);
    for name in &found {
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
fn there_is_no_statistics_implementation_in_this_crate() {
    // The whole point of depending on `tenta-telemetry` is that the mean, the deviation, the
    // Student table and the threshold live in one place. A second implementation here would be the
    // finding this test exists to prevent.
    for file in [
        include_str!("cache.rs"),
        include_str!("canonical.rs"),
        include_str!("entry.rs"),
        include_str!("error.rs"),
        include_str!("harness.rs"),
        include_str!("key.rs"),
    ] {
        let code: String = file
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        for forbidden in [
            ".sqrt()",
            "2.262",
            "0.03",
            "sum::<f64>",
            "fn mean",
            "fn sample_deviation",
            "fn student",
        ] {
            assert!(
                !code.contains(forbidden),
                "a file computes statistics: {forbidden}"
            );
        }
    }
}

#[test]
fn nothing_outside_the_tests_unwraps() {
    for file in [
        include_str!("cache.rs"),
        include_str!("canonical.rs"),
        include_str!("entry.rs"),
        include_str!("error.rs"),
        include_str!("harness.rs"),
        include_str!("key.rs"),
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

#[test]
fn an_unrecognised_key_variant_is_refused_not_defaulted() {
    // Three of the key's components are `#[non_exhaustive]` enums this crate does not own:
    // `HardwareIdentity`, `StateEncodingPhase` and `StateLayoutClass`. A build that meets a variant
    // it does not know cannot construct one to test with — that is what `#[non_exhaustive]` means —
    // so what is checked is the shape of the code: every wildcard arm in the key returns the
    // refusal, and no arm writes a stand-in name. The stand-in is the defect: it is a *default*,
    // and the device fingerprint is also a validity condition, so two unrecognised identities
    // hashing alike would serve one candidate's number for another candidate's hardware.
    let source = include_str!("key.rs");
    let code: String = source
        .lines()
        .filter(|line| {
            !line.trim_start().starts_with("//") && !line.trim_start().starts_with("///")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !code.contains("unrecognised-"),
        "a wildcard arm writes a stand-in value instead of refusing"
    );
    let arms = code.match_indices("_ => {").count();
    assert!(arms >= 3, "the three wildcard arms are still here: {arms}");
    for (at, _) in code.match_indices("_ => {") {
        let tail = &code[at..code.len().min(at + 160)];
        assert!(
            tail.contains("AutotuneRefusal::UnknownVariant"),
            "a wildcard arm does not refuse: {tail}"
        );
    }
    // And the subject vocabulary is `tenta-kernels`', which is what keeps the two crates from
    // disagreeing about the same three upstream enums.
    for subject in [
        tenta_kernels::VariantSubject::HardwareIdentity,
        tenta_kernels::VariantSubject::StateEncodingPhase,
        tenta_kernels::VariantSubject::StateLayoutClass,
    ] {
        let refusal = AutotuneRefusal::UnknownVariant { subject };
        assert!(format!("{refusal}").starts_with("unknown "));
    }
    // The recognised variants still produce a key, and every one of them a different one.
    let registry = registry();
    let mut digests = std::collections::BTreeSet::new();
    for phase in [
        StateEncodingPhase::AtRest,
        StateEncodingPhase::InFlight,
        StateEncodingPhase::InUse,
    ] {
        for layout in [
            StateLayoutClass::Blocked,
            StateLayoutClass::Contiguous,
            StateLayoutClass::Paged,
        ] {
            let key = key_with_encoding(&registry, phase, layout);
            assert!(
                digests.insert(key.identity().expect("identity")),
                "two encodings hash alike"
            );
        }
    }
    assert_eq!(digests.len(), 9);
}

#[test]
fn the_eleven_key_components_are_read_from_chapter_13_not_remembered() {
    // The fifth hand-transcribed chapter-13 list in this card, and the only one outside
    // `tenta-kernels`. The chapter names the autotuning key's components in one sentence
    // rather than in a Rust block, so the binding is a total match from the enum to the phrase the
    // chapter uses: adding a twelfth component stops this compiling, and rewording the chapter
    // stops it passing.
    let architecture = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../ARCHITECTURE.md"
    ))
    .expect("the normative architecture is in the tree");
    let chapter = architecture
        .split_once("<a id=\"ARCH-KERNEL-REGISTRY\"></a>")
        .expect("chapter 13 has its stable anchor")
        .1;
    let chapter = chapter
        .split_once("\n<a id=\"")
        .map_or(chapter, |(text, _)| text);
    let sentence = chapter
        .split_once("The autotuning cache uses a key containing ")
        .expect("chapter 13 names the components of the autotuning key")
        .1
        .split_once('.')
        .expect("the sentence ends")
        .0;

    let phrase = |component: KeyComponent| match component {
        KeyComponent::DeviceFingerprint => "device fingerprint",
        KeyComponent::DriverVersion => "driver version",
        KeyComponent::BackendVersion => "backend version",
        KeyComponent::PowerMode => "power mode",
        KeyComponent::KernelVersion => "kernel version",
        KeyComponent::ShapeClass => "shape class",
        KeyComponent::DataType => "dtype",
        KeyComponent::Quantization => "weight/tensor quant",
        KeyComponent::StateAccessProfiles => "state access profiles",
        KeyComponent::StateEncoding => "state encoding/phase/layout",
        KeyComponent::ExecutionMode => "execution mode",
    };
    for component in KeyComponent::ALL {
        assert!(
            sentence.contains(phrase(component)),
            "chapter 13 no longer names `{component}` as `{}`",
            phrase(component)
        );
    }
    // And the other direction: the chapter names eleven components and the key holds eleven. The
    // list separates with commas and joins the last pair with ` and `, so both separators are
    // counted — otherwise a component added to the chapter and not to the key would pass.
    let named: usize = sentence
        .split(',')
        .map(|part| part.matches(" and ").count() + 1)
        .sum();
    assert_eq!(
        named,
        KeyComponent::ALL.len(),
        "chapter 13 names {named} components and the key holds {}",
        KeyComponent::ALL.len()
    );
}
