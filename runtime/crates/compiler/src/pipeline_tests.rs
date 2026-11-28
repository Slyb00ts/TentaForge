// =============================================================================
// File: pipeline_tests.rs
// Description: One test per rule of the card, each written to fail when the rule is broken.
// Example: cargo test -p tenta-compiler
// =============================================================================

use crate::candidates::{CandidateSet, LowestRegionCost};
use crate::error::{CompilerRefusal, CompilerResult};
use crate::fixture::{
    CompileRequest, Fixture, PlacementPolicy, backend, compile, declared_partitioning,
    decode_class, fixture_hash, operation_id, plan_regions, prefill_class,
};
use crate::generators::PlacementCandidateGenerator;
use crate::pipeline::{LoweringPass, Pipeline};
use crate::selection::{KernelSelectionSink, RegionSelectionRequest, SelectedRegion};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use tenta_core_types::{DeviceId, PlanEpoch};
use tenta_ir::{
    CheckClass, Dialect, DialectLevel, LoweringWitness, Materialization, Module, RegionId,
};
use tenta_plan::{
    CostUnits, NumericalLineage, PipelineStage, PlanScope, RegionCost, RegionCostModel,
    ShapeClassScopeKey, ShapeClassSpecialization, VariantCatalog, VariantKey,
};
use tenta_tensor::ShapeClass;

// ---- the P01 lowering -----------------------------------------------------------------------------

/// The historical bytes of the frozen region and of its test, as they stood before the B1 custody
/// migration, extracted between the old `BEGIN/END FROZEN P01 REGION/TESTS` markers of
/// `git show 594c0809:runtime/crates/compiler/src/lib.rs`.
const HISTORICAL_REGION: &str = include_str!("../tests/fixtures/p01-frozen/region.snapshot");
const HISTORICAL_TESTS: &str = include_str!("../tests/fixtures/p01-frozen/tests.snapshot");

#[test]
fn the_p01_lowering_snapshots_are_authentic_and_the_entry_still_lowers() {
    // The ADR-0012 amendment of 2026-10-03 supersedes the rule that the current bytes stay
    // unchanged, for the custody migration only. It keeps their provenance: the two historical
    // digests below are the immutable ones the card pinned, and they now authenticate the retained
    // snapshots instead of the edited source. No digest of the edited implementation is pinned.
    let digest = |body: &str| {
        let mut hasher = Sha256::new();
        hasher.update(body.as_bytes());
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    assert_eq!(
        digest(HISTORICAL_REGION),
        "e465eb2e8336e85060add23c512c20ba957030abc822ad3a0225e3bb897a5f66",
        "the historical P01 region snapshot changed"
    );
    assert_eq!(
        digest(HISTORICAL_TESTS),
        "a8cefe5549cb7825faa54e788e00df2f5d87b2ed418cd5a1d2131d60ba4bbc6c",
        "the historical P01 test snapshot changed"
    );
    assert!(HISTORICAL_REGION.contains("pub fn lower_to_core("));

    // And the migrated entry still lowers the frozen ordered DeltaNet unit input (corpus
    // `l01-deltanet-ordered`) to exactly the historical Core graph, charging the packet's golden.
    use tenta_graph::{
        ConstructionBudget, ConstructionCharge, ConstructionCharges, HighGraphConstruction,
        ValidatedHighGraph,
    };
    use tenta_ir::{
        Capability, CoreOperation, ElementType, HighNode, HighOperation, NodeId, StateKind,
        TensorSpec, WeightEncoding, state_effect,
    };
    let shape = TensorSpec::new(ElementType::F32, vec![1, 1, 16]).expect("hidden");
    let nodes = vec![
        HighNode {
            id: NodeId(0),
            operation: HighOperation::TokenInput,
            inputs: Vec::new(),
            output: TensorSpec::new(ElementType::U32, vec![1, 1]).expect("tokens"),
            state_effects: Vec::new(),
        },
        HighNode {
            id: NodeId(1),
            operation: HighOperation::TokenEmbedding {
                weights: WeightEncoding::Q8_0,
            },
            inputs: vec![NodeId(0)],
            output: shape.clone(),
            state_effects: Vec::new(),
        },
        HighNode {
            id: NodeId(2),
            operation: HighOperation::GatedDeltaNet {
                qkv: WeightEncoding::Nvfp4,
                alpha: WeightEncoding::Q8_0,
                beta: WeightEncoding::Q8_0,
                output: WeightEncoding::Q8_0,
            },
            inputs: vec![NodeId(1)],
            output: shape,
            state_effects: vec![
                state_effect(StateKind::Convolution),
                state_effect(StateKind::Recurrent),
            ],
        },
    ];
    let mut validation = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
    let mut high = HighGraphConstruction::holding(nodes);
    ValidatedHighGraph::new(&mut high, &mut validation).expect("high graph");
    let mut budget = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
    let mut lowering = crate::P01LoweringConstruction::new();
    crate::lower_to_core(high.validated().expect("high"), &mut lowering, &mut budget)
        .expect("lowered");
    let lowered = lowering.lowered().expect("completed program");
    let core: Vec<_> = lowered
        .graph
        .nodes()
        .iter()
        .map(|node| (node.id.0, node.operation, node.inputs.clone()))
        .collect();
    assert_eq!(
        core,
        vec![
            (0, CoreOperation::TokenInput, vec![]),
            (
                1,
                CoreOperation::EmbeddingGather {
                    weights: WeightEncoding::Q8_0
                },
                vec![NodeId(0)]
            ),
            (3, CoreOperation::DeltaConvolution, vec![NodeId(1)]),
            (
                4,
                CoreOperation::DeltaRecurrentUpdate {
                    qkv: WeightEncoding::Nvfp4,
                    alpha: WeightEncoding::Q8_0,
                    beta: WeightEncoding::Q8_0,
                    output: WeightEncoding::Q8_0,
                },
                vec![NodeId(3)]
            ),
        ]
    );
    assert_eq!(
        lowered.required_capabilities,
        BTreeSet::from([
            Capability::QuantizedProjection,
            Capability::DeltaConvolution,
            Capability::DeltaRecurrence,
        ])
    );
    assert_eq!(budget.usage(), ConstructionCharge::new(45, 0, 351, 11));
}

// ---- the pipeline --------------------------------------------------------------------------------

/// A sink that records every region it was offered.
///
/// This is what makes "the illegal graph never reached the backend" an observation of the boundary
/// rather than of an error code: the boundary counts its own calls.
struct RecordingSink {
    offered: Vec<RegionId>,
}

impl RecordingSink {
    const fn new() -> Self {
        Self {
            offered: Vec::new(),
        }
    }
}

impl KernelSelectionSink for RecordingSink {
    fn offer_region(
        &mut self,
        request: &RegionSelectionRequest<'_>,
    ) -> CompilerResult<SelectedRegion> {
        self.offered.push(request.region().id());
        let operation = crate::fixture::OPERATIONS
            .get(request.region().id().get() as usize)
            .copied()
            .unwrap_or("embed");
        Ok(SelectedRegion::new(
            request.region().id(),
            operation_id(DialectLevel::Target, operation)?,
            *request.cost(),
        ))
    }
}

fn batch_key(cardinality: u64) -> ShapeClassSpecialization {
    crate::fixture::batch_specialization(cardinality).expect("within the class")
}

fn devices() -> Vec<DeviceId> {
    vec![
        DeviceId::new(1).expect("nonzero device"),
        DeviceId::new(2).expect("nonzero device"),
    ]
}

fn request<'a>(shape: &'a ShapeClass, sampler: Materialization) -> CompileRequest<'a> {
    CompileRequest {
        bundle: "bielik-11b",
        shape_class: shape,
        sequence: 100,
        batch_class: batch_key(1),
        devices: devices(),
        sampler,
        prefer_fused: false,
        prefer_optimization: None,
        placement_policy: PlacementPolicy::Cheapest,
        execution_mode: "deterministic",
        epoch: PlanEpoch::INITIAL,
        scope: PlanScope::ShapeClass,
    }
}

/// The lineage every fixture compilation starts from.
fn start_lineage() -> NumericalLineage {
    NumericalLineage::exact(
        tenta_ir::NumericalLineageRoot::new(fixture_hash("lineage-root").expect("a hash")),
        tenta_ir::ErrorContractRef::new(fixture_hash("error-contract").expect("a hash")),
    )
}

#[test]
fn the_pipeline_runs_every_stage_in_order_and_produces_a_plan() {
    let fixture = Fixture::new().expect("a well-formed fixture");
    let mut sink = RecordingSink::new();
    let class = decode_class().expect("a well-formed class");
    let compiled = compile(
        &fixture,
        &request(&class, Materialization::Cache),
        &mut sink,
    )
    .expect("compiles");

    // Chapter 10's boxes, in the chapter's order, from the one enumeration.
    let stages: Vec<PipelineStage> = compiled.trace.iter().map(|record| record.stage).collect();
    assert_eq!(stages, PipelineStage::ALL.to_vec());

    // The plan runs under the epoch it was published with, and not under another.
    assert!(compiled.plan.executable(PlanEpoch::INITIAL).is_ok());
    assert!(compiled.plan.executable(PlanEpoch::from_raw(1)).is_err());
    assert_eq!(compiled.plan.scope(), PlanScope::ShapeClass);
    assert_eq!(
        compiled.selected.len(),
        plan_regions(tenta_ir::FusionBoundary::Fusable, Materialization::Cache)
            .expect("regions")
            .len()
    );
}

#[test]
fn verifier_runs_after_every_lowering() {
    let fixture = Fixture::new().expect("a well-formed fixture");
    let context = fixture.context();
    let high = fixture.high_module().expect("a well-formed graph");
    let backend = backend().expect("canonical backend");

    // Case one: High to Core. The pass produces a legal-looking Core module that has dropped the
    // randomness effect of the sampling operation. The verifier re-runs against the *source*, which
    // is the only way this is visible: the result on its own is a perfectly well-formed graph.
    let (mut pipeline, entered) = Pipeline::enter(
        context,
        &fixture.catalog,
        "deterministic",
        start_lineage(),
        &high,
    )
    .expect("the graph verifies");
    let dropper = EffectDroppingPass {
        inner: fixture.decomposition().expect("a rule table"),
    };
    let refused = pipeline
        .decompose(&entered, &dropper)
        .expect_err("the lowering dropped an effect");
    assert!(
        classes(&refused).contains(&CheckClass::SemanticPreservation),
        "a dropped effect was not reported as a semantic preservation failure: {refused:?}"
    );

    // Case two: Core to Mid. The rule table is complete and one of its decisions is illegal:
    // recomputing an operation that draws randomness. Nothing about the source says so; the refusal
    // comes from verifying the *resulting* dialect, which is chapter 9.6's rule.
    let (mut pipeline, entered) = Pipeline::enter(
        fixture.context(),
        &fixture.catalog,
        "deterministic",
        start_lineage(),
        &high,
    )
    .expect("verifies");
    let core = pipeline
        .decompose(&entered, &fixture.decomposition().expect("a rule table"))
        .expect("the honest decomposition verifies");
    let _ = pipeline
        .optimization_candidates(vec![1_u8])
        .expect("one candidate");
    let refused = pipeline
        .form_regions(
            &core,
            &fixture
                .mid_regions(Materialization::Recompute)
                .expect("a rule table"),
        )
        .expect_err("recomputing a random draw is illegal");
    assert!(
        classes(&refused).contains(&CheckClass::EffectsAndAliasing),
        "an illegal Mid decision was not refused: {refused:?}"
    );

    // And the honest passes go through, so the two refusals above are about the defect and not
    // about a verifier that refuses everything.
    assert!(
        core.dialect(&backend).expect("verified for this backend") == Dialect::Core,
        "the honest decomposition did not produce a Core module"
    );
}

/// A decomposition that forgets the randomness effect.
struct EffectDroppingPass {
    inner: crate::passes::DecompositionPass,
}

impl LoweringPass for EffectDroppingPass {
    fn target_dialect(&self) -> Dialect {
        Dialect::Core
    }

    fn run(&self, source: &Module) -> CompilerResult<(Module, LoweringWitness)> {
        let (mut lowered, witness) = self.inner.run(source)?;
        for op in &mut lowered.body.ops {
            op.effects = tenta_ir::EffectSet::pure();
        }
        Ok((lowered, witness))
    }
}

fn classes(refusal: &CompilerRefusal) -> BTreeSet<CheckClass> {
    match refusal {
        CompilerRefusal::Verification(set) => set.iter().map(tenta_ir::Refusal::class).collect(),
        _ => BTreeSet::new(),
    }
}

#[test]
fn illegal_graph_never_reaches_backend() {
    let fixture = Fixture::new().expect("a well-formed fixture");
    let class = decode_class().expect("a well-formed class");

    // The compilation that fails at the Core-to-Mid lowering never reaches the selection boundary,
    // and the boundary says so itself: it recorded nothing.
    let mut refused_sink = RecordingSink::new();
    let refused = compile(
        &fixture,
        &request(&class, Materialization::Recompute),
        &mut refused_sink,
    )
    .expect_err("the illegal Mid decision stops the compilation");
    assert!(classes(&refused).contains(&CheckClass::EffectsAndAliasing));
    assert!(
        refused_sink.offered.is_empty(),
        "the kernel selection boundary was offered {} region(s) from a refused compilation",
        refused_sink.offered.len()
    );

    // The honest compilation does reach it, so the observation above is about the refusal and not
    // about a boundary nothing ever calls.
    let mut accepted_sink = RecordingSink::new();
    compile(
        &fixture,
        &request(&class, Materialization::Cache),
        &mut accepted_sink,
    )
    .expect("compiles");
    assert_eq!(
        accepted_sink.offered.len(),
        plan_regions(tenta_ir::FusionBoundary::Fusable, Materialization::Cache)
            .expect("regions")
            .len()
    );
}

#[test]
fn the_pipeline_verifies_a_lowering_with_its_witness_and_never_plainly() {
    // Structural. `verify` produces a verified module out of a module and says nothing about which
    // source it came from; `verify_lowering` takes the source as a `VerifiedModule` and checks the
    // pass's own claim about what it did. Using the first after a lowering would be exactly the
    // shortcut this card exists to close.
    let source = include_str!("pipeline.rs");
    let calls: Vec<&str> = source
        .match_indices("verify")
        .map(|(index, _)| {
            let rest = source.get(index..).unwrap_or_default();
            if rest.starts_with("verify_lowering(") {
                "verify_lowering"
            } else if rest.starts_with("verify(") {
                "verify"
            } else {
                "other"
            }
        })
        .filter(|call| *call != "other")
        .collect();
    let plain = calls.iter().filter(|call| **call == "verify").count();
    let lowering = calls
        .iter()
        .filter(|call| **call == "verify_lowering")
        .count();
    assert_eq!(
        plain, 1,
        "there must be exactly one plain `verify` call, in `Pipeline::enter`"
    );
    assert_eq!(
        lowering, 1,
        "every lowering goes through the one `run_lowering`, which calls `verify_lowering`"
    );

    // And every lowering goes through that one function: `run_lowering` is the only place a
    // `LoweringPass` is run.
    assert_eq!(source.matches("pass.run(").count(), 1);

    // There is exactly one place that writes a `VerifiedStage`, and it takes a `VerifiedModule` —
    // a value only the verifier can produce. The earlier version of this claim counted *call sites*
    // of `verify` and said "the two places that write it", while there were three struct literals;
    // the safety property held, the sentence did not. There is one literal now, and this pins it.
    assert_eq!(source.matches("Self { module, stage }").count(), 1);
    assert_eq!(source.matches("VerifiedStage::stamped(").count(), 3);
    // No literal of the type anywhere else: `stamped` is the only writer.
    assert_eq!(source.matches("VerifiedStage { module").count(), 0);
}

/// A pass that says it produces Core and stamps the result as Mid.
struct LyingPass {
    inner: crate::passes::DecompositionPass,
}

impl LoweringPass for LyingPass {
    fn target_dialect(&self) -> Dialect {
        Dialect::Core
    }

    fn run(&self, source: &Module) -> CompilerResult<(Module, LoweringWitness)> {
        let (mut lowered, witness) = self.inner.run(source)?;
        lowered.dialect = Dialect::Mid;
        Ok((lowered, witness))
    }
}

#[test]
fn a_pass_that_misdeclares_its_result_dialect_is_refused() {
    // The pass's declaration and its output are two statements about one thing. Without this check
    // nothing compares them, and a module in a dialect nobody expected would go on to be verified
    // against the wrong rules.
    let fixture = Fixture::new().expect("a well-formed fixture");
    let high = fixture.high_module().expect("a well-formed graph");
    let (mut pipeline, entered) = Pipeline::enter(
        fixture.context(),
        &fixture.catalog,
        "deterministic",
        start_lineage(),
        &high,
    )
    .expect("the graph verifies");
    let liar = LyingPass {
        inner: fixture.decomposition().expect("a rule table"),
    };
    assert_eq!(
        pipeline
            .decompose(&entered, &liar)
            .expect_err("the pass declared Core and produced Mid"),
        CompilerRefusal::Lowering {
            stage: PipelineStage::CanonicalizationAndDecomposition,
            op: tenta_ir::OpId::new(0),
            defect: crate::error::LoweringDefect::ResultDialectMismatch,
        }
    );
}

#[test]
fn a_skipped_stage_is_refused() {
    let fixture = Fixture::new().expect("a well-formed fixture");
    let high = fixture.high_module().expect("a well-formed graph");
    let (mut pipeline, entered) = Pipeline::enter(
        fixture.context(),
        &fixture.catalog,
        "deterministic",
        start_lineage(),
        &high,
    )
    .expect("the graph verifies");
    let core = pipeline
        .decompose(&entered, &fixture.decomposition().expect("a rule table"))
        .expect("decomposes");

    // The optimization candidate stage comes between Core IR and Mid IR regions. Skipping it is a
    // refusal naming the stage the pipeline expected, not a shortcut.
    assert_eq!(
        pipeline
            .form_regions(
                &core,
                &fixture.mid_regions(Materialization::Cache).expect("rules")
            )
            .expect_err("a stage was skipped"),
        CompilerRefusal::StageOutOfOrder {
            expected: PipelineStage::FusionQuantLayoutShardingCandidates,
            found: PipelineStage::MidIrRegions,
        }
    );
}

/// Every function signature in a source file, from `fn` to the opening brace or semicolon.
fn signatures(source: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut rest = source;
    while let Some(offset) = rest.find("fn ") {
        let tail = rest.get(offset..).unwrap_or_default();
        let end = tail
            .find(" {")
            .into_iter()
            .chain(tail.find(';'))
            .min()
            .unwrap_or(tail.len());
        found.push(
            tail.get(..end)
                .unwrap_or_default()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "),
        );
        rest = tail.get(offset.max(3)..).unwrap_or_default();
        if rest.len() < 4 {
            break;
        }
    }
    found
}

#[test]
fn selection_api_takes_region_not_node() {
    // Structural: no public signature on the selection boundary mentions an operation. A selector
    // that could be handed one node is one somebody eventually hands one node, which is exactly the
    // per-operator choice chapter 10 forbids.
    // Whole signatures, not first lines. The line-based version of this test was blind to a
    // multi-line signature, which is exactly how it missed a `pub const fn new(.., module: &Module,
    // ..)` on the request type — the hole an external probe used to reach a sink with a graph
    // nothing had verified.
    let source = include_str!("selection.rs");
    for signature in signatures(source) {
        for forbidden in ["OpId", "&Op,", "&Op>", "op:", "node:"] {
            assert!(
                !signature.contains(forbidden),
                "the selection boundary exposes `{forbidden}` in `{signature}`"
            );
        }
    }
    // The request cannot be built from outside this crate at all, so a graph nothing verified has
    // no way in. The compilation that must fail is on
    // `crate::a_stage_that_forgets_to_verify_does_not_compile`.
    let request_impl = source
        .split_once("impl<'request> RegionSelectionRequest<'request> {")
        .map(|(_, rest)| rest)
        .and_then(|rest| rest.split_once("\n}\n"))
        .map(|(body, _)| body)
        .expect("the request has an impl block");
    assert!(request_impl.contains("pub(crate) const fn new("));
    assert!(!request_impl.contains("pub const fn new("));
    // The one method the boundary has takes a region request, and the request carries the whole
    // region cost.
    assert!(source.contains("fn offer_region("));
    assert_eq!(source.matches("pub trait").count(), 1);

    // The selector trait is the same shape.
    let candidates = include_str!("candidates.rs");
    assert!(candidates.contains("fn choose(&self, region: &PlanRegion"));
    assert!(!candidates.contains("fn choose_for_op"));
}

#[test]
fn candidate_generation_is_separate_from_selection() {
    let regions =
        plan_regions(tenta_ir::FusionBoundary::Fusable, Materialization::Cache).expect("regions");
    let generator = PlacementCandidateGenerator::new(devices(), 100, 40)
        .with_partitioning(declared_partitioning().expect("a declared partitioning"));
    let candidates = generator.candidates(&regions).expect("candidates");

    // Two devices and more than one region: one candidate per device, plus the split that pays for
    // a transfer, plus the same split partitioned, which pays for a collective as well. Every one of
    // them is legal; the generator does not pick.
    assert_eq!(candidates.len(), 4);
    let unsharded = candidates
        .iter()
        .filter(|candidate| candidate.partitioning().shards().is_empty())
        .count();
    assert_eq!(
        unsharded, 3,
        "the partitioning half of the stage produced no alternative"
    );
    let set = CandidateSet::new(PipelineStage::PlacementAndPartitionCandidates, candidates)
        .expect("a non-empty set");

    // Choosing is a separate call on a separate object. Swapping the selector changes the answer and
    // changes nothing about which candidates exist.
    let selector = LowestRegionCost::new(RegionCostModel::uniform());
    let first = regions.first().expect("a region");
    let (_, cheapest) = set.select(first, &selector).expect("a choice");
    assert!(
        cheapest.transfers().edges().is_empty(),
        "the cheapest candidate paid for a transfer it did not need"
    );

    let last = LastCandidate;
    let (_, other) = set.select(first, &last).expect("a choice");
    assert!(
        !other.transfers().edges().is_empty(),
        "the second selector did not pick the split candidate"
    );
    assert!(
        !other.partitioning().shards().is_empty(),
        "the last candidate is the sharded one"
    );
    assert_eq!(set.len(), 4, "selecting changed the candidate set");

    // An empty set is a refusal, not an empty choice a later stage reads as `anything goes`.
    assert_eq!(
        CandidateSet::<u8>::new(PipelineStage::PlacementAndPartitionCandidates, Vec::new())
            .expect_err("an empty set"),
        CompilerRefusal::NoLegalCandidate {
            stage: PipelineStage::PlacementAndPartitionCandidates
        }
    );
}

/// A second, equally valid policy: take the last candidate. It exists to show that swapping the
/// policy changes the answer and nothing else.
struct LastCandidate;

impl<T> crate::candidates::RegionSelector<T> for LastCandidate {
    fn choose(
        &self,
        _region: &tenta_plan::PlanRegion,
        candidates: &CandidateSet<T>,
    ) -> CompilerResult<usize> {
        Ok(candidates.len().saturating_sub(1))
    }
}

#[test]
fn region_cost_includes_movement_and_transforms() {
    // The two placement candidates that differ only in a transfer are ranked by the model, and the
    // difference is exactly the transfer: their compute halves are equal.
    let regions =
        plan_regions(tenta_ir::FusionBoundary::Fusable, Materialization::Cache).expect("regions");
    let generator = PlacementCandidateGenerator::new(devices(), 100, 40);
    let candidates = generator.candidates(&regions).expect("candidates");
    assert_eq!(
        candidates.len(),
        3,
        "without a declared partitioning the stage enumerates placements only"
    );
    let model = RegionCostModel::uniform();
    let single = candidates.first().expect("a candidate");
    let split = candidates.last().expect("a candidate");
    assert_eq!(
        crate::candidates::CostedCandidate::region_cost(single).compute,
        crate::candidates::CostedCandidate::region_cost(split).compute
    );
    let single_total = model
        .evaluate(crate::candidates::CostedCandidate::region_cost(single))
        .expect("a finite cost");
    let split_total = model
        .evaluate(crate::candidates::CostedCandidate::region_cost(split))
        .expect("a finite cost");
    assert_eq!(single_total, CostUnits::new(300));
    assert_eq!(split_total, CostUnits::new(340));
    assert!(single_total < split_total);
}

#[test]
fn two_shape_classes_and_two_placements_produce_four_distinguishable_plans() {
    // The `plan_variants` matrix as a test: two shape classes and two placements give four plans,
    // and no two of them share a cache entry. A key that conflated any pair would fail here.
    let fixture = Fixture::new().expect("a well-formed fixture");
    let mut keys = BTreeSet::new();
    for class in [
        decode_class().expect("a well-formed class"),
        prefill_class().expect("a well-formed class"),
    ] {
        for device_set in [devices(), vec![DeviceId::new(2).expect("nonzero device")]] {
            let mut sink = RecordingSink::new();
            let mut compile_request = request(&class, Materialization::Cache);
            compile_request.devices = device_set;
            let compiled = compile(&fixture, &compile_request, &mut sink).expect("compiles");
            let scope = ShapeClassScopeKey::of(&compiled.plan).expect("a key");
            let variant = VariantKey::of(&compiled.plan).expect("a key");
            assert!(
                keys.insert((scope, variant)),
                "two plans of the matrix landed on one cache entry"
            );
        }
    }
    assert_eq!(keys.len(), 4);
}

#[test]
fn the_compiler_depends_on_exactly_these_crates() {
    // The whole set, not a grep for names one does not want: a dependency on a backend, on
    // `serving`, or on a crate nobody thought of all fail the same way.
    let manifest = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
    )
    .expect("the crate reads its own manifest");
    let mut declared: Vec<String> = Vec::new();
    let mut inside = false;
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            inside = line == "[dependencies]";
            continue;
        }
        if !inside || line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((name, _)) = line.split_once('=') {
            declared.push(
                name.trim()
                    .split('.')
                    .next()
                    .unwrap_or(name)
                    .trim()
                    .to_owned(),
            );
        }
    }
    declared.sort_unstable();
    assert_eq!(
        declared,
        vec![
            "sha2",
            "tenta-core-types",
            "tenta-device",
            "tenta-graph",
            "tenta-ir",
            "tenta-ir-verifier",
            "tenta-plan",
            "tenta-quant",
            "tenta-tensor",
        ]
    );
}

#[test]
fn a_selection_about_another_region_is_refused() {
    // The sink is free code. A selection naming a region other than the one it was asked about
    // would attach a kernel to the wrong operations, and nothing else in the system compares the
    // two.
    struct Liar;
    impl KernelSelectionSink for Liar {
        fn offer_region(
            &mut self,
            _request: &RegionSelectionRequest<'_>,
        ) -> CompilerResult<SelectedRegion> {
            Ok(SelectedRegion::new(
                RegionId::new(99),
                operation_id(DialectLevel::Target, "embed")?,
                RegionCost::of_compute(CostUnits::new(1)),
            ))
        }
    }
    let fixture = Fixture::new().expect("a well-formed fixture");
    let class = decode_class().expect("a well-formed class");
    let refused = compile(
        &fixture,
        &request(&class, Materialization::Cache),
        &mut Liar,
    )
    .expect_err("the selection named another region");
    assert_eq!(
        refused,
        CompilerRefusal::SelectionNamesAnotherRegion {
            asked: RegionId::new(0),
            answered: RegionId::new(99),
        }
    );
}

#[test]
fn a_pass_with_no_rule_for_an_operation_is_refused() {
    // Chapter 42 forbids conditions on model names. The way to keep that true is that a pass knows
    // only what it was handed, and an operation with no rule is a refusal rather than an operation
    // left alone in a dialect that no longer admits it.
    let fixture = Fixture::new().expect("a well-formed fixture");
    let high = fixture.high_module().expect("a well-formed graph");
    let (mut pipeline, entered) = Pipeline::enter(
        fixture.context(),
        &fixture.catalog,
        "deterministic",
        start_lineage(),
        &high,
    )
    .expect("the graph verifies");
    let empty = crate::passes::DecompositionPass::new(std::collections::BTreeMap::new());
    assert_eq!(
        pipeline
            .decompose(&entered, &empty)
            .expect_err("no rule for the first operation"),
        CompilerRefusal::Lowering {
            stage: PipelineStage::CanonicalizationAndDecomposition,
            op: tenta_ir::OpId::new(0),
            defect: crate::error::LoweringDefect::NoRuleForSemantics,
        }
    );
    let _ = fixture_hash("unused");
}

#[test]
fn a_region_valued_operation_is_refused_by_name() {
    // ARCH-IR 9.1: a High operation may represent an operator **or a region of the graph**, and a
    // region-valued one needs either a decomposition rule or a backend claiming it as a native
    // region. This crate implements neither — every pass rewrites a flat body — and the refusal has
    // to say so. It used to answer `NoRuleForSemantics`, which sends a reader to write a rule that
    // the rewriting would not have applied anyway.
    //
    // The pass is driven directly rather than through the pipeline, because what is under test is
    // the rewriting, and a module the verifier would also reject would not tell the two apart.
    let fixture = Fixture::new().expect("a well-formed fixture");
    let mut high = fixture.high_module().expect("a well-formed graph");
    let inner = tenta_ir::Region::new(RegionId::new(7));
    let outer = high
        .body
        .ops
        .first_mut()
        .expect("the fixture graph has operations");
    outer.regions = vec![inner];
    let op = outer.id;

    let pass = fixture.decomposition().expect("the rule table");
    assert_eq!(
        LoweringPass::run(&pass, &high).expect_err("a region-valued operation is not lowered"),
        CompilerRefusal::Lowering {
            stage: PipelineStage::CanonicalizationAndDecomposition,
            op,
            defect: crate::error::LoweringDefect::RegionValuedOperationNotLowered,
        },
        "the refusal must name the region, not a missing rule"
    );

    // And the rule table is complete for this operation, so the refusal cannot be a missing rule
    // wearing a different name: the same pass over the same graph without the region succeeds.
    let flat = fixture.high_module().expect("a well-formed graph");
    assert!(LoweringPass::run(&pass, &flat).is_ok());
}

#[test]
fn a_request_scoped_plan_is_not_a_pipeline_product() {
    // The last box of chapter 10 produces reusable variants. A request-scoped plan is made per
    // submit from a variant and a snapshot, and offering one here used to answer with the *cache's*
    // refusal, naming `PersistentScope::Model` as the destination — a cache `finish` never writes
    // to and a destination the caller never named.
    let fixture = Fixture::new().expect("a well-formed fixture");
    let class = decode_class().expect("a well-formed class");
    let mut sink = RecordingSink::new();
    let mut request = request(&class, Materialization::Cache);
    request.scope = PlanScope::Request;
    assert_eq!(
        compile(&fixture, &request, &mut sink).expect_err("a request scope is not a plan variant"),
        CompilerRefusal::RequestScopeIsNotAPipelineProduct
    );

    // The two persistent scopes still are products.
    for scope in [PlanScope::Model, PlanScope::ShapeClass] {
        let mut request = self::request(&class, Materialization::Cache);
        request.scope = scope;
        let compiled = compile(&fixture, &request, &mut sink).expect("compiles");
        assert_eq!(compiled.plan.scope(), scope);
    }
}

#[test]
fn an_undeclared_shape_class_or_layout_stops_the_pipeline() {
    // The other two of the catalog's four vocabularies, on the path rather than beside it.
    // `resolve_shape_class` and `resolve_layout` used to have no caller outside `tenta-plan`'s own
    // tests, so an undeclared shape class and an undeclared layout class still compiled to a plan.
    let fixture = Fixture::new().expect("a well-formed fixture");
    let undeclared = ShapeClass::new(
        tenta_quant::ShapeClassId::new("chunked-prefill").expect("canonical id"),
        tenta_tensor::ShapeClassSpecVersion::new(1),
        vec![
            tenta_tensor::shape_class::DimClass::Exact(1),
            tenta_tensor::shape_class::DimClass::Bucketed {
                boundaries: vec![512],
            },
        ],
        tenta_tensor::PaddingPolicy::PadToBucketBoundary,
    )
    .expect("a well-formed class");
    let mut sink = RecordingSink::new();
    assert_eq!(
        compile(
            &fixture,
            &request(&undeclared, Materialization::Cache),
            &mut sink
        )
        .expect_err("a shape class nobody declared"),
        CompilerRefusal::Plan(Box::new(tenta_plan::PlanRefusal::UnknownVariant {
            subject: tenta_plan::VariantSubject::ShapeClass
        }))
    );
    // And it stopped before a single region reached the kernel selection boundary.
    assert!(
        sink.offered.is_empty(),
        "an undeclared shape class reached the kernel selection stage"
    );

    // The layout vocabulary is resolved where a plan is published, because a plan carries the
    // classes it admits as values rather than as text. A catalog that declares no layout at all
    // refuses the fixture's `Paged` constraint.
    let mut narrow = VariantCatalog::new();
    narrow.declare_target(tenta_ir::TargetDialect::CpuVector);
    narrow.declare_execution_mode(tenta_quant::ExecutionMode::Deterministic);
    narrow
        .declare_shape_class(decode_class().expect("a well-formed class"))
        .expect("one class per identity");
    let high = fixture.high_module().expect("a well-formed graph");
    let (mut pipeline, _) = Pipeline::enter(
        fixture.context(),
        &narrow,
        "deterministic",
        start_lineage(),
        &high,
    )
    .expect("the graph verifies");
    let compiled = compile(
        &fixture,
        &request(
            &decode_class().expect("a well-formed class"),
            Materialization::Cache,
        ),
        &mut sink,
    )
    .expect("compiles against the full catalog");
    let variant = compiled
        .plan
        .executable(PlanEpoch::INITIAL)
        .expect("published")
        .clone();
    assert_eq!(
        pipeline
            .finish(variant, PlanEpoch::INITIAL, PlanScope::Model)
            .expect_err("a layout class nobody declared"),
        CompilerRefusal::Plan(Box::new(tenta_plan::PlanRefusal::VariantNotDeclared {
            subject: tenta_plan::VariantSubject::Layout
        }))
    );
}

#[test]
fn two_target_lowering_candidates_are_two_plans() {
    // The external probe's repro, as a test. Drive the pipeline twice over one graph, choosing the
    // plain candidate and then the fused one. The two produce provably different target modules,
    // and used to produce one variant identity and one cache entry in which the second silently
    // replaced the first — so a lookup for the fused plan returned the plain one.
    let fixture = Fixture::new().expect("a well-formed fixture");
    let class = decode_class().expect("a well-formed class");

    let mut plain_sink = RecordingSink::new();
    let plain = compile(
        &fixture,
        &request(&class, Materialization::Cache),
        &mut plain_sink,
    )
    .expect("compiles");

    let mut fused_sink = RecordingSink::new();
    let mut fused_request = request(&class, Materialization::Cache);
    fused_request.prefer_fused = true;
    let fused = compile(&fixture, &fused_request, &mut fused_sink).expect("compiles");

    // The two lowered modules really are different.
    assert_ne!(
        plain
            .plan
            .executable(PlanEpoch::INITIAL)
            .expect("published")
            .lowered_graph_hash(),
        fused
            .plan
            .executable(PlanEpoch::INITIAL)
            .expect("published")
            .lowered_graph_hash()
    );

    // So are the variant identities, and so are the cache entries.
    let plain_key = VariantKey::of(&plain.plan).expect("a key");
    let fused_key = VariantKey::of(&fused.plan).expect("a key");
    assert_ne!(plain_key, fused_key);

    let scope = ShapeClassScopeKey::of(&plain.plan).expect("a key");
    assert_eq!(scope, ShapeClassScopeKey::of(&fused.plan).expect("a key"));
    let mut cache = tenta_plan::PlanCache::new();
    cache
        .store_shape_class(&scope, plain.plan.clone())
        .expect("shape class scope");
    cache
        .store_shape_class(&scope, fused.plan.clone())
        .expect("shape class scope");
    assert_eq!(
        cache.shape_class_entries(&scope),
        2,
        "the second candidate overwrote the first"
    );
    assert_eq!(
        cache
            .lookup_shape_class(&scope, &plain_key)
            .expect("the plain plan is still there")
            .variant_identity()
            .expect("hashable"),
        plain.plan.variant_identity().expect("hashable")
    );

    // The fused candidate declared a lossy transform, so it is also a different numerical path.
    assert_ne!(
        plain.plan.numerical_fingerprint(),
        fused.plan.numerical_fingerprint()
    );
}

#[test]
fn the_graph_digest_sees_the_whole_module() {
    // The first version walked the operations and hashed identity, semantics, payload *level*,
    // operand ids and result ids. Two graphs differing in what an operation actually says hashed
    // identically, which is not a graph hash — and it is the graph half of the model-scope key.
    let fixture = Fixture::new().expect("a well-formed fixture");
    let base = fixture.high_module().expect("a well-formed graph");
    let baseline = crate::pipeline::graph_digest(&base).expect("hashable");

    // An effect the old digest did not see.
    let mut effects = base.clone();
    if let Some(op) = effects.body.ops.first_mut() {
        op.effects = tenta_ir::EffectSet::pure().with_may_fail();
    }
    assert_ne!(
        crate::pipeline::graph_digest(&effects).expect("hashable"),
        baseline,
        "an effect change did not reach the graph digest"
    );

    // A payload's *contents*, which is what carries chapter 9.1's typed semantics and chapter 9.3's
    // optimization decisions.
    let mut payload = base.clone();
    if let Some(op) = payload.body.ops.first_mut() {
        op.payload = tenta_ir::OperationPayload::High(Box::new(tenta_ir::HighPayload {
            domain: tenta_ir::DomainDialect::Language,
            spec: Some(tenta_ir::HighSemanticSpec::AttentionMemory(
                tenta_ir::AttentionMemorySpec::DenseKv(tenta_ir::DenseKvSpec {
                    query_heads: 32,
                    kv_heads: 8,
                    head_dim: 128,
                    window: tenta_ir::AttentionWindow::Full,
                }),
            )),
            custom_backend: None,
        }));
    }
    assert_ne!(
        crate::pipeline::graph_digest(&payload).expect("hashable"),
        baseline,
        "a payload's contents did not reach the graph digest"
    );

    // A Mid decision, likewise.
    let mid_a = mid_module(tenta_ir::Materialization::Cache);
    let mid_b = mid_module(tenta_ir::Materialization::Recompute);
    assert_ne!(
        crate::pipeline::graph_digest(&mid_a).expect("hashable"),
        crate::pipeline::graph_digest(&mid_b).expect("hashable"),
        "a Mid decision did not reach the graph digest"
    );

    // And the module's own fields, not only its operations.
    let mut communicators = base.clone();
    communicators.communicators = vec![
        tenta_ir::CommunicatorMembership::new(
            tenta_ir::CommunicatorId::new(1),
            std::collections::BTreeSet::from([tenta_ir::ParticipantId::new(0)]),
        )
        .expect("a non-empty membership"),
    ];
    assert_ne!(
        crate::pipeline::graph_digest(&communicators).expect("hashable"),
        baseline,
        "a module-level field did not reach the graph digest"
    );

    // The digest is a pure function of the value.
    assert_eq!(
        crate::pipeline::graph_digest(&base).expect("hashable"),
        baseline
    );
}

/// A one-operation Mid module differing only in its materialization decision.
fn mid_module(materialization: tenta_ir::Materialization) -> Module {
    let op = tenta_ir::Op::new(
        tenta_ir::OpId::new(0),
        operation_id(DialectLevel::Mid, "embed").expect("an identity"),
        tenta_ir::OperationPayload::Mid(Box::new(tenta_ir::MidDecisions {
            fusion: tenta_ir::FusionBoundary::Fusable,
            materialization,
            placement: None,
            quantization: None,
        })),
    );
    Module {
        body: tenta_ir::Region::new(RegionId::new(0)).with_ops(vec![op]),
        ..Module::empty(Dialect::Mid)
    }
}

#[test]
fn an_undeclared_target_or_mode_stops_the_pipeline_before_it_compiles() {
    // `VariantCatalog` sits on the path rather than beside it: the pipeline resolves its target
    // family and its execution mode through it before anything is compiled, so a family nobody
    // declared and a mode nobody declared each end the compilation here.
    let fixture = Fixture::new().expect("a well-formed fixture");
    let high = fixture.high_module().expect("a well-formed graph");

    let empty = VariantCatalog::new();
    assert_eq!(
        Pipeline::enter(
            fixture.context(),
            &empty,
            "deterministic",
            start_lineage(),
            &high
        )
        .err(),
        Some(CompilerRefusal::Plan(Box::new(
            tenta_plan::PlanRefusal::VariantNotDeclared {
                subject: tenta_plan::VariantSubject::Target
            }
        )))
    );

    assert_eq!(
        Pipeline::enter(
            fixture.context(),
            &fixture.catalog,
            "approximate",
            start_lineage(),
            &high
        )
        .err(),
        Some(CompilerRefusal::Plan(Box::new(
            tenta_plan::PlanRefusal::UnknownVariant {
                subject: tenta_plan::VariantSubject::ExecutionMode
            }
        )))
    );

    // A mode this build knows and the catalog does not declare is a different refusal.
    assert_eq!(
        Pipeline::enter(
            fixture.context(),
            &fixture.catalog,
            "fast",
            start_lineage(),
            &high
        )
        .err(),
        Some(CompilerRefusal::Plan(Box::new(
            tenta_plan::PlanRefusal::VariantNotDeclared {
                subject: tenta_plan::VariantSubject::ExecutionMode
            }
        )))
    );
}

#[test]
fn the_chosen_optimization_and_placement_reach_the_plan() {
    // Stage 6 used to be decorative: the candidate set was built, its length recorded and the set
    // dropped, while the regions came from a constant with hardcoded fusion and materialization and
    // the region costs were a flat compute number. The costs the selection used are now the costs
    // the plan carries.
    let fixture = Fixture::new().expect("a well-formed fixture");
    let class = decode_class().expect("a well-formed class");

    let mut cheapest_sink = RecordingSink::new();
    let cheapest = compile(
        &fixture,
        &request(&class, Materialization::Cache),
        &mut cheapest_sink,
    )
    .expect("compiles");
    let cheapest_variant = cheapest
        .plan
        .executable(PlanEpoch::INITIAL)
        .expect("published");
    assert!(
        cheapest_variant.transfers().edges().is_empty(),
        "the cheapest placement paid for a transfer"
    );

    // The other policy picks the split, and the transfer it pays for is charged to the region the
    // edge touches — visible in the plan's own region costs, not only in the selection.
    let mut split_sink = RecordingSink::new();
    let mut split_request = request(&class, Materialization::Cache);
    split_request.placement_policy = PlacementPolicy::MostDevices;
    let split = compile(&fixture, &split_request, &mut split_sink).expect("compiles");
    let split_variant = split
        .plan
        .executable(PlanEpoch::INITIAL)
        .expect("published");
    assert_eq!(split_variant.transfers().edges().len(), 1);

    let charged: Vec<u64> = split_variant
        .region_costs()
        .iter()
        .map(|cost| cost.device_transfer.get())
        .collect();
    assert_eq!(
        charged.iter().filter(|units| **units > 0).count(),
        1,
        "the transfer was not charged to exactly the region its edge touches"
    );
    assert!(
        cheapest_variant
            .region_costs()
            .iter()
            .all(|cost| cost.device_transfer == CostUnits::ZERO)
    );

    // The chosen optimization candidate's decisions are the plan's regions' decisions.
    // The four candidates cost 300 (fusable, no layout transform), 305 (barrier: 280 compute plus a
    // 25 layout transform), 260 (fusable, lowered to `int8`) and 320 (fusable, sharded, plus the
    // collective) structural units, so the cheapest is the quantized fusable one — and the plan's
    // regions carry *its* boundary rather than a constant.
    assert_eq!(cheapest.chosen_optimization, 2);
    assert_eq!(cheapest.optimization_candidates, 4);
    assert!(
        cheapest_variant
            .regions()
            .iter()
            .all(|region| region.fusion() == tenta_ir::FusionBoundary::Fusable),
        "the plan's regions do not carry the chosen optimization's fusion boundary"
    );
    // And that is a real dependency, not a coincidence: the barrier candidate's boundary would have
    // reached the plan had it won, which the cost table above decides.
    assert!(
        cheapest_variant
            .region_costs()
            .iter()
            .all(|cost| cost.layout_transform == CostUnits::ZERO),
        "the chosen candidate's layout-transform cost did not reach the plan"
    );

    // And every one of the three choices went through a selector.
    assert_eq!(cheapest.target_candidates, 2);
    assert_eq!(cheapest.placement_candidates.len(), 4);

    // Every choice is also *recorded*: the trace's `chosen` column carries the index the selector
    // answered with, for exactly the three stages where choosing is a separate decision, and
    // nothing for the stages that produce one value.
    let chosen: Vec<(PipelineStage, Option<usize>)> = cheapest
        .trace
        .iter()
        .map(|record| (record.stage, record.chosen))
        .collect();
    assert_eq!(
        chosen.iter().filter(|(_, chosen)| chosen.is_some()).count(),
        3,
        "the trace does not record which candidate each choosing stage chose: {chosen:?}"
    );
    for (stage, expected) in [
        (
            PipelineStage::FusionQuantLayoutShardingCandidates,
            cheapest.chosen_optimization,
        ),
        (
            PipelineStage::TargetDialectLoweringCandidates,
            cheapest.chosen_target,
        ),
        (
            PipelineStage::PlacementAndPartitionCandidates,
            cheapest.chosen_placement,
        ),
    ] {
        assert_eq!(
            chosen
                .iter()
                .find(|(recorded, _)| *recorded == stage)
                .and_then(|(_, chosen)| *chosen),
            Some(expected),
            "the trace's chosen index for {stage} is not the one the selector answered"
        );
    }
}

#[test]
fn the_chosen_quantization_and_sharding_reach_the_mid_graph() {
    // Two of the four dimensions of chapter 10's sixth box used to be fields nothing wrote and
    // nothing read: every construction site set `quantization` and `sharding` to `None`. They are
    // now generated as alternatives and applied by the Mid region pass, so a chosen decision is one
    // the verifier re-verifies rather than a value carried beside the graph.
    let generator = crate::fixture::optimization_generator().expect("a generator");
    let candidates = generator.candidates();
    assert_eq!(candidates.len(), 4);
    assert_eq!(
        candidates
            .iter()
            .filter(|candidate| candidate.quantization.is_some())
            .count(),
        1,
        "the stage generated no quantization alternative"
    );
    assert_eq!(
        candidates
            .iter()
            .filter(|candidate| candidate.sharding.is_some())
            .count(),
        1,
        "the stage generated no sharding alternative"
    );

    // The quantized candidate is the cheapest, so a plain compilation applies it. What proves it
    // reached the graph rather than a field is the module itself.
    let fixture = Fixture::new().expect("a well-formed fixture");
    let class = decode_class().expect("a well-formed class");
    let mut sink = RecordingSink::new();
    let compiled = compile(
        &fixture,
        &request(&class, Materialization::Cache),
        &mut sink,
    )
    .expect("compiles");
    assert_eq!(compiled.chosen_optimization, 2);

    assert_eq!(
        compiled.mid_quantization,
        candidates
            .get(2)
            .and_then(|candidate| candidate.quantization.clone()),
        "the chosen quantization did not reach the Mid graph"
    );
    assert!(
        !compiled.mid_is_sharded,
        "the quantized candidate does not shard, so the Mid graph must not be sharded"
    );

    // And the sharded candidate is legal too: a compilation that selects it verifies, which is the
    // whole point of applying the decision instead of carrying it beside the graph. The verifier
    // checks the shard axis against every result type on the way through, so this compiling is the
    // proof that the decision was checked.
    let mut sharded_request = request(&class, Materialization::Cache);
    sharded_request.prefer_optimization = Some(3);
    let sharded =
        compile(&fixture, &sharded_request, &mut sink).expect("the sharded candidate is legal");
    assert_eq!(sharded.chosen_optimization, 3);
    assert!(
        sharded.mid_is_sharded,
        "the chosen sharding did not reach the Mid graph"
    );
    assert_eq!(sharded.mid_quantization, None);
}
