// =============================================================================
// File: pipeline_tests.rs
// Description: The selector driven through the real compiler pipeline, which is the only way a
//              `RegionSelectionRequest` exists.
// Example: cargo test -p tenta-kernels
// =============================================================================

//! `RegionSelectionRequest::new` is `pub(crate)` in `tenta-compiler`, so nothing here builds one:
//! the requests come from `tenta_compiler::fixture::compile`, which walks chapter 10's stages and
//! hands the selection stage a module it took out of a `VerifiedStage`. That is the point of the
//! boundary and it is why these tests are worth more than the unit ones — they are the shape a
//! caller actually gets.
//!
//! The two-pass structure is not scaffolding. The first pass runs against an **empty** registry, so
//! every region is refused; the refusals carry the ten-field keys the selector derived from the
//! graph, and the second pass registers kernels under exactly those keys. That is how the tests
//! know the keys came from the module rather than from the test.

use crate::cost::{CostComponent, KernelCostEstimate, KernelCostModel};
use crate::error::{KernelRefusal, UnsupportedKernelReason};
use crate::fixture::Fixture as KernelFixture;
use crate::key::KernelKey;
use crate::npu::ArtifactSourceClass;
use crate::registry::KernelRegistry;
use crate::selection::{RegionKernelSelector, SelectionEnvironment};
use crate::support::{RequiredTransform, SupportResult, TransformKind};
use crate::target::TargetClass;
use std::collections::BTreeSet;
use std::sync::Arc;
use tenta_compiler::fixture::{
    CompileRequest, Fixture as CompilerFixture, PlacementPolicy, compile,
};
use tenta_core_types::{CapabilitySet, DeviceId, PlanEpoch};
use tenta_device::identity::AdapterPathKind;
use tenta_ir::{
    Dialect, FusionBoundary, GraphLimits, Materialization, Module, Op, OpId, OperationPayload,
    RegionId, TargetDialect, TargetPayload, Value, ValueId, ValueType,
};
use tenta_plan::{CostUnits, PlanRegion, PlanScope, ShapeClassSpecialization};
use tenta_quant::ShapeClassId;
use tenta_tensor::shape_class::DimClass;
use tenta_tensor::{
    AxisName, LogicalLayout, PaddingPolicy, Shape, ShapeClass, ShapeClassSpecVersion, ShapeExpr,
    TensorTypeDraft,
};

fn class(name: &str) -> ShapeClass {
    ShapeClass::new(
        ShapeClassId::new(name).expect("canonical id"),
        ShapeClassSpecVersion::new(1),
        vec![
            DimClass::Exact(1),
            DimClass::Bucketed {
                boundaries: vec![512, 4096],
            },
        ],
        PaddingPolicy::PadToBucketBoundary,
    )
    .expect("a well-formed class")
}

fn batch() -> ShapeClassSpecialization {
    let class = ShapeClass::new(
        ShapeClassId::new("batch").expect("canonical id"),
        ShapeClassSpecVersion::new(1),
        vec![DimClass::Bucketed {
            boundaries: vec![1, 8, 64],
        }],
        PaddingPolicy::PadToBucketBoundary,
    )
    .expect("a well-formed class");
    ShapeClassSpecialization::new(&class, &Shape::new(vec![1])).expect("within the class")
}

fn environment(kernel_fixture: &KernelFixture) -> SelectionEnvironment {
    // The target class is the CPU-vector dialect the compiler fixture lowers to, reached through a
    // durable path kind. Four fields of the key cannot come from the graph and come from here.
    let mut required = CapabilitySet::new();
    required.declare(kernel_fixture.capability("avx512", 1).expect("capability"));
    let declared = required.clone();
    SelectionEnvironment::new(
        TargetClass::new(
            TargetDialect::CpuVector,
            AdapterPathKind::new("native-cpu", 1).expect("kind"),
        ),
        vec![kernel_fixture.layout(4096)],
        None,
        vec![kernel_fixture.access_profile("kv-in-use").expect("profile")],
        required,
        declared,
    )
}

fn request<'a>(shape: &'a ShapeClass) -> CompileRequest<'a> {
    CompileRequest {
        bundle: "fixture-bundle",
        shape_class: shape,
        sequence: 512,
        batch_class: batch(),
        devices: vec![DeviceId::new(1).expect("device")],
        sampler: Materialization::Cache,
        prefer_fused: false,
        // `None` = let the pipeline choose; this crate's tests are about kernel selection, not
        // about which optimization candidate the stage before it picked.
        prefer_optimization: None,
        placement_policy: PlacementPolicy::Cheapest,
        execution_mode: "deterministic",
        epoch: PlanEpoch::from_raw(1),
        scope: PlanScope::Model,
    }
}

/// Runs the pipeline once against a registry and returns the keys the selector was refused for.
///
/// Empty when the compilation completed, which is how the harvest below knows to stop.
fn refused_keys(
    compiler_fixture: &CompilerFixture,
    kernel_fixture: &KernelFixture,
    registry: &KernelRegistry,
    shape: &ShapeClass,
) -> Vec<KernelKey> {
    let model = KernelCostModel::uniform();
    let mut selector = RegionKernelSelector::new(
        registry,
        &compiler_fixture.registry,
        environment(kernel_fixture),
        model,
    );
    let _ = compile(compiler_fixture, &request(shape), &mut selector);
    selector
        .refusals()
        .iter()
        .map(|record| match record.refusal() {
            KernelRefusal::UnsupportedKernel { key, reason } => {
                assert_eq!(*reason, UnsupportedKernelReason::NoRegisteredVariant);
                (**key).clone()
            }
            other => panic!("the pass refused for another reason: {other:?}"),
        })
        .collect()
}

/// Every key the fixture graph's regions need, harvested one refusal at a time.
///
/// The pipeline stops at the first refusal, so this registers what it asked for and runs again.
/// Nothing here constructs a key: every one of them came out of a refusal the selector produced
/// from the verified module.
fn harvest(
    compiler_fixture: &CompilerFixture,
    kernel_fixture: &KernelFixture,
    shape: &ShapeClass,
) -> Vec<KernelKey> {
    let mut keys: Vec<KernelKey> = Vec::new();
    for _ in 0..8 {
        let registry = registry_for(kernel_fixture, &keys, 10);
        let refused = refused_keys(compiler_fixture, kernel_fixture, &registry, shape);
        match refused.first() {
            Some(key) => keys.push(key.clone()),
            None => return keys,
        }
    }
    panic!("the harvest did not converge")
}

fn registry_for(kernel_fixture: &KernelFixture, keys: &[KernelKey], cost: u64) -> KernelRegistry {
    let mut registry = KernelRegistry::new();
    for key in keys {
        registry
            .register(Arc::new(
                kernel_fixture
                    .kernel(
                        key.clone(),
                        SupportResult::Supported,
                        KernelCostEstimate::of_compute(CostUnits::new(cost)),
                        ArtifactSourceClass::RuntimeEmitted,
                    )
                    .expect("kernel"),
            ))
            .expect("registration");
    }
    registry
}

#[test]
fn an_empty_registry_stops_the_pipeline_and_names_every_region() {
    let compiler_fixture = CompilerFixture::new().expect("compiler fixture");
    let kernel_fixture = KernelFixture::new().expect("kernel fixture");
    let shape = class("decode");
    let empty = KernelRegistry::new();
    let model = KernelCostModel::uniform();
    let mut selector = RegionKernelSelector::new(
        &empty,
        &compiler_fixture.registry,
        environment(&kernel_fixture),
        model,
    );
    let outcome = compile(&compiler_fixture, &request(&shape), &mut selector);
    // The pipeline stops at the first refusal, so exactly one region is recorded — and it is a
    // refusal, not a fallback.
    assert!(outcome.is_err());
    assert_eq!(selector.records().len(), 0);
    assert_eq!(selector.refusals().len(), 1);
    assert!(matches!(
        selector.refusals().first().expect("one").refusal(),
        KernelRefusal::UnsupportedKernel { .. }
    ));
}

#[test]
fn the_key_a_region_needs_is_derived_from_the_verified_graph() {
    let compiler_fixture = CompilerFixture::new().expect("compiler fixture");
    let kernel_fixture = KernelFixture::new().expect("kernel fixture");
    let shape = class("decode");

    // Harvest one region's key at a time: the pipeline stops at the first refusal, so registering
    // what it asked for and running again walks the graph forward.
    let keys = harvest(&compiler_fixture, &kernel_fixture, &shape);
    assert_eq!(keys.len(), 3, "the fixture graph has three regions");

    // The three keys differ in exactly the field the graph decides — the operator semantics — and
    // agree in the six the environment and the request decide.
    let mut operations = BTreeSet::new();
    for key in &keys {
        assert_eq!(key.shape_class().as_str(), "decode");
        assert_eq!(key.target().dialect(), TargetDialect::CpuVector);
        assert_eq!(key.layouts().len(), 1);
        assert_eq!(key.state_access().len(), 1);
        assert_eq!(key.required_capabilities().len(), 1);
        assert_eq!(key.op().semantics().len(), 1);
        operations.insert(format!("{}", key.op()));
    }
    assert_eq!(operations.len(), 3, "three regions produced one operation");

    // With all three registered, the pipeline completes and the plan carries the three kernels.
    let registry = registry_for(&kernel_fixture, &keys, 10);
    let model = KernelCostModel::uniform();
    let mut selector = RegionKernelSelector::new(
        &registry,
        &compiler_fixture.registry,
        environment(&kernel_fixture),
        model,
    );
    let compiled = compile(&compiler_fixture, &request(&shape), &mut selector).expect("compiled");
    assert_eq!(compiled.selected.len(), 3);
    assert_eq!(selector.records().len(), 3);
    assert!(selector.refusals().is_empty());
}

#[test]
fn a_selection_carries_the_neighbourhood_cost_it_was_handed() {
    let compiler_fixture = CompilerFixture::new().expect("compiler fixture");
    let kernel_fixture = KernelFixture::new().expect("kernel fixture");
    let shape = class("decode");
    let keys = harvest(&compiler_fixture, &kernel_fixture, &shape);
    let registry = registry_for(&kernel_fixture, &keys, 10);
    let model = KernelCostModel::uniform();
    let mut selector = RegionKernelSelector::new(
        &registry,
        &compiler_fixture.registry,
        environment(&kernel_fixture),
        model,
    );
    let compiled = compile(&compiler_fixture, &request(&shape), &mut selector).expect("compiled");

    for (record, selected) in selector.records().iter().zip(compiled.selected.iter()) {
        // The account holds both halves.
        let neighbourhood = *record.account().neighbourhood();
        assert!(
            neighbourhood.compute.get() > 0 || neighbourhood.layout_transform.get() > 0,
            "the compiler's region cost never reached the selector"
        );
        // The answer is the neighbourhood plus the kernel's projected components, never the
        // kernel's alone.
        assert_eq!(
            selected.cost().compute.get(),
            neighbourhood.compute.get() + 10
        );
        assert_eq!(
            selected.cost().layout_transform,
            neighbourhood.layout_transform
        );
        // Eight of the thirteen have no home in a plan cost and stay on the account.
        assert_eq!(record.account().unprojected().len(), 8);
    }
}

#[test]
fn a_capability_the_device_did_not_declare_stops_the_selection() {
    let compiler_fixture = CompilerFixture::new().expect("compiler fixture");
    let kernel_fixture = KernelFixture::new().expect("kernel fixture");
    let shape = class("decode");
    let keys = harvest(&compiler_fixture, &kernel_fixture, &shape);
    let registry = registry_for(&kernel_fixture, &keys, 10);

    // The key still requires the capability; the live adapter no longer declares it. The registry
    // hits exactly, and the selection is refused anyway.
    let mut required = CapabilitySet::new();
    required.declare(kernel_fixture.capability("avx512", 1).expect("capability"));
    let environment = SelectionEnvironment::new(
        TargetClass::new(
            TargetDialect::CpuVector,
            AdapterPathKind::new("native-cpu", 1).expect("kind"),
        ),
        vec![kernel_fixture.layout(4096)],
        None,
        vec![kernel_fixture.access_profile("kv-in-use").expect("profile")],
        required,
        CapabilitySet::new(),
    );
    let model = KernelCostModel::uniform();
    let mut selector =
        RegionKernelSelector::new(&registry, &compiler_fixture.registry, environment, model);
    assert!(compile(&compiler_fixture, &request(&shape), &mut selector).is_err());
    match selector.refusals().first().expect("a refusal").refusal() {
        KernelRefusal::UnsupportedKernel { reason, .. } => assert!(matches!(
            reason,
            UnsupportedKernelReason::CapabilityNotDeclared(_)
        )),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_kernel_that_declines_the_context_stops_the_selection() {
    let compiler_fixture = CompilerFixture::new().expect("compiler fixture");
    let kernel_fixture = KernelFixture::new().expect("kernel fixture");
    let shape = class("decode");
    let empty = KernelRegistry::new();
    let keys = refused_keys(&compiler_fixture, &kernel_fixture, &empty, &shape);
    let key = keys.first().expect("one key").clone();

    let mut registry = KernelRegistry::new();
    registry
        .register(Arc::new(
            kernel_fixture
                .kernel(
                    key,
                    SupportResult::Unsupported(crate::support::UnsupportedContext::new(
                        crate::key::KeyField::Layouts,
                        crate::support::UnsupportReason::ExceedsDeviceLimit,
                    )),
                    KernelCostEstimate::zero(),
                    ArtifactSourceClass::RuntimeEmitted,
                )
                .expect("kernel"),
        ))
        .expect("registration");
    let model = KernelCostModel::uniform();
    let mut selector = RegionKernelSelector::new(
        &registry,
        &compiler_fixture.registry,
        environment(&kernel_fixture),
        model,
    );
    assert!(compile(&compiler_fixture, &request(&shape), &mut selector).is_err());
    match selector.refusals().first().expect("a refusal").refusal() {
        KernelRefusal::UnsupportedKernel { reason, .. } => match reason {
            UnsupportedKernelReason::KernelDeclined(context) => {
                assert_eq!(context.field(), crate::key::KeyField::Layouts);
                assert_eq!(
                    context.reason(),
                    crate::support::UnsupportReason::ExceedsDeviceLimit
                );
            }
            other => panic!("{other:?}"),
        },
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_transform_a_kernel_requires_is_added_to_the_region_cost() {
    let compiler_fixture = CompilerFixture::new().expect("compiler fixture");
    let kernel_fixture = KernelFixture::new().expect("kernel fixture");
    let shape = class("decode");
    let empty = KernelRegistry::new();
    let keys = refused_keys(&compiler_fixture, &kernel_fixture, &empty, &shape);
    let key = keys.first().expect("one key").clone();

    let mut registry = KernelRegistry::new();
    registry
        .register(Arc::new(
            kernel_fixture
                .kernel(
                    key,
                    SupportResult::SupportedWithTransform(RequiredTransform::new(
                        TransformKind::LayoutRewrite,
                        KernelCostEstimate::zero()
                            .with(CostComponent::Conversion, CostUnits::new(37)),
                    )),
                    KernelCostEstimate::of_compute(CostUnits::new(10)),
                    ArtifactSourceClass::RuntimeEmitted,
                )
                .expect("kernel"),
        ))
        .expect("registration");
    let model = KernelCostModel::uniform();
    let mut selector = RegionKernelSelector::new(
        &registry,
        &compiler_fixture.registry,
        environment(&kernel_fixture),
        model,
    );
    // The pipeline stops on the second region, but the first was answered.
    let _ = compile(&compiler_fixture, &request(&shape), &mut selector);
    let record = selector.records().first().expect("one answered region");
    assert_eq!(
        record
            .account()
            .kernel()
            .component(CostComponent::Conversion),
        CostUnits::new(37),
        "the transform's cost was not added"
    );
    assert!(matches!(
        record.support(),
        SupportResult::SupportedWithTransform(_)
    ));
}

#[test]
fn a_selection_for_another_target_class_is_refused() {
    let compiler_fixture = CompilerFixture::new().expect("compiler fixture");
    let kernel_fixture = KernelFixture::new().expect("kernel fixture");
    let shape = class("decode");
    // The environment names a GPU target; the pipeline lowers to CPU vector. The selector refuses
    // rather than keying a GPU kernel for a CPU graph.
    let environment = SelectionEnvironment::new(
        TargetClass::new(
            TargetDialect::GpuSimt,
            AdapterPathKind::new("native-kfd", 1).expect("kind"),
        ),
        vec![kernel_fixture.layout(4096)],
        None,
        vec![kernel_fixture.access_profile("kv-in-use").expect("profile")],
        CapabilitySet::new(),
        CapabilitySet::new(),
    );
    let registry = KernelRegistry::new();
    let model = KernelCostModel::uniform();
    let mut selector =
        RegionKernelSelector::new(&registry, &compiler_fixture.registry, environment, model);
    assert!(compile(&compiler_fixture, &request(&shape), &mut selector).is_err());
    assert!(matches!(
        selector.refusals().first().expect("a refusal").refusal(),
        KernelRefusal::UnknownVariant {
            subject: crate::error::VariantSubject::Target
        }
    ));
}

/// A module holding exactly one operation, under the identity the kernel fixture registered.
///
/// Built by hand rather than through the compiler fixture, because the two cases below are about a
/// region that does **not** describe the module it arrived with, and the pipeline cannot produce
/// that pair — which is the point: the selector still has to refuse it, because a plan and a module
/// reach it as two values and nothing in the type system says they belong together.
fn one_op_module(kernel_fixture: &KernelFixture, operands: Vec<ValueId>) -> Module {
    let value_type = ValueType::new(
        TensorTypeDraft {
            shape: ShapeExpr::Static(Shape::new(vec![4])),
            element: kernel_fixture.fp32().expect("element"),
            logical_layout: LogicalLayout::new(vec![AxisName::new("row").expect("axis")])
                .expect("distinct names"),
            sparsity: None,
        },
        kernel_fixture.numeric(),
    )
    .expect("value type");
    let mut module = Module::empty(Dialect::Target(TargetDialect::CpuVector));
    module.body.ops.push(
        Op::new(
            OpId::new(1),
            kernel_fixture.rms_norm.clone(),
            OperationPayload::Target(TargetPayload {
                family: TargetDialect::CpuVector,
            }),
        )
        .with_operands(operands)
        .with_result(Value::new(ValueId::new(1), value_type)),
    );
    module
}

fn region_over(ops: &[u32]) -> PlanRegion {
    PlanRegion::new(
        RegionId::new(0),
        ops.iter().copied().map(OpId::new).collect(),
        FusionBoundary::Fusable,
        Materialization::Cache,
    )
    .expect("a non-empty region")
}

#[test]
fn a_region_naming_an_operation_the_module_lacks_is_refused() {
    // The refusal names the operation. A signature built by skipping what it could not find would
    // key a kernel on a graph that does not describe it, which is the failure the exact key exists
    // to prevent.
    let kernel_fixture = KernelFixture::new().expect("kernel fixture");
    let module = one_op_module(&kernel_fixture, Vec::new());
    let registry = KernelRegistry::new();
    let selector = RegionKernelSelector::new(
        &registry,
        &kernel_fixture.registry,
        environment(&kernel_fixture),
        KernelCostModel::uniform(),
    );
    let shape = ShapeClassId::new("decode").expect("class");
    assert!(
        selector
            .key_for(
                &region_over(&[1]),
                &module,
                true,
                &shape,
                tenta_quant::ExecutionMode::Deterministic,
            )
            .is_ok(),
        "the positive control: the same call over the region the module does hold"
    );
    assert!(matches!(
        selector.key_for(
            &region_over(&[9]),
            &module,
            true,
            &shape,
            tenta_quant::ExecutionMode::Deterministic,
        ),
        Err(KernelRefusal::OperationNotInModule { op: 9 })
    ));
}

#[test]
fn a_module_the_walk_refuses_is_a_region_not_in_module() {
    // `RegionSignature::read` reads the module through `walk_bounded(GraphLimits::STRICT)`, so a
    // graph outside the declared bounds — here an operation with more operands than `max_operands`
    // — never becomes a key. The bound is the IR's, not a second copy of it here.
    let kernel_fixture = KernelFixture::new().expect("kernel fixture");
    let too_many = (1..=1_025_u32).map(ValueId::new).collect::<Vec<_>>();
    assert!(too_many.len() > GraphLimits::STRICT.max_operands());
    let module = one_op_module(&kernel_fixture, too_many);
    let registry = KernelRegistry::new();
    let selector = RegionKernelSelector::new(
        &registry,
        &kernel_fixture.registry,
        environment(&kernel_fixture),
        KernelCostModel::uniform(),
    );
    assert!(matches!(
        selector.key_for(
            &region_over(&[1]),
            &module,
            true,
            &ShapeClassId::new("decode").expect("class"),
            tenta_quant::ExecutionMode::Deterministic,
        ),
        Err(KernelRefusal::RegionNotInModule { region: 0 })
    ));
}
