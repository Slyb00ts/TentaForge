// =============================================================================
// File: pipeline.rs
// Description: Chapter 10's pipeline as a sequence of stages, in which the only value a stage can
//              consume or produce is one the verifier has already granted.
// Example: let (mut pipeline, high) = Pipeline::enter(context, &module)?;
// =============================================================================

//! Invariant 16 says unverified IR does not reach a backend. `tenta-ir-verifier` made two thirds of
//! that a type rule: [`VerifiedModule`] has one producer, and the only way to the module inside it
//! is `take(backend)`, so getting it out *is* comparing what it was verified for against what will
//! run it.
//!
//! The third part is here, and it is about the pipeline rather than about the module. Chapter 9.6
//! validates the result of **every** lowering, which only means anything if the input to the pass
//! was validated too — so the value a stage passes to the next one is a [`VerifiedStage`], whose
//! fields are private and whose only producers are [`Pipeline::enter`], which calls `verify`, and
//! the internal lowering step, which calls `verify_lowering`. A pass that forgot to verify has
//! nothing of the right type to hand on, and the compilation fails rather than the review.
//!
//! Two smaller rules follow the same shape. The stage order is [`PipelineStage::ALL`] and nothing
//! else: every advance is to the *successor*, so a skipped stage is a refusal rather than a gap
//! nobody notices. And a lowering pass never sees a `Module` it did not get from a `VerifiedStage`,
//! because the pipeline takes it out with the backend in hand.

use crate::error::{CompilerRefusal, CompilerResult, LoweringDefect};
use crate::selection::{KernelSelectionSink, RegionSelectionRequest, SelectedRegion, check_answer};
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, PlanEpoch, SchemaId};
use tenta_ir::{Dialect, LoweringWitness, Module, TargetDialect};
use tenta_ir_verifier::{VerificationContext, VerifiedModule, verify, verify_lowering};
use tenta_plan::{
    AdmittedTransform, ExecutionPlan, NumericalLineage, PipelineStage, PlanRegion, PlanScope,
    PlanVariant, RegionCost, VariantCatalog,
};
use tenta_quant::{BackendId, ExecutionMode, ShapeClassId};

/// A module that has been through the gate, together with the stage that produced it.
///
/// The fields are private and this module is the only place that writes them. There is no
/// constructor, no `From<VerifiedModule>` and no `From<Module>`: a stage's output is a
/// `VerifiedStage` or it is not a stage's output.
#[derive(Clone, Debug)]
pub struct VerifiedStage {
    module: VerifiedModule,
    stage: PipelineStage,
}

impl VerifiedStage {
    /// The only place this type is written.
    ///
    /// It takes a [`VerifiedModule`], which only `tenta-ir-verifier` can produce, so the property
    /// this crate rests on is not "three literals are all in verifying functions" but "there is no
    /// value of this type whose module the verifier did not grant".
    const fn stamped(module: VerifiedModule, stage: PipelineStage) -> Self {
        Self { module, stage }
    }

    /// Which stage produced this.
    #[must_use]
    pub const fn stage(&self) -> PipelineStage {
        self.stage
    }

    /// Which backend's profile this module was verified against.
    #[must_use]
    pub fn verified_for(&self) -> &BackendId {
        self.module.verified_for()
    }

    /// The dialect the module is written in, for a backend it was verified for.
    ///
    /// It takes the backend because reading it goes through `VerifiedModule::take`, which is the
    /// only accessor there is. There is no cached copy of the dialect on this type, because a
    /// cached copy is a second claim about the module that nothing would compare.
    pub fn dialect(&self, backend: &BackendId) -> CompilerResult<Dialect> {
        Ok(self.take(backend)?.dialect)
    }

    /// A domain-separated digest of the whole graph, for the model-scope cache key.
    pub fn graph_hash(&self, backend: &BackendId) -> CompilerResult<ContentHash> {
        graph_digest(self.take(backend)?).map_err(CompilerRefusal::from)
    }

    pub(crate) const fn verified(&self) -> &VerifiedModule {
        &self.module
    }

    pub(crate) fn take(&self, backend: &BackendId) -> CompilerResult<&Module> {
        self.module.take(backend).map_err(CompilerRefusal::from)
    }
}

/// A domain-separated digest over a module's whole structure.
///
/// It is taken over the module's `Debug` rendering, which covers **every** field of every type the
/// module contains: the dialect, the inputs, the state representations, the communicators, and for
/// each operation its identity, semantics, payload *contents*, operands, result types, nested
/// regions, effects, awaits, completion, sharding, exactness and ragged metadata.
///
/// The first version of this function walked the operations and hashed identity, semantics, payload
/// *level*, operand ids and result ids. Two High graphs differing only in their
/// `HighSemanticSpec`, and two Mid graphs differing only in their `MidDecisions`, hashed
/// identically — which is not a graph hash, and chapter 10 defines the model-scope key as the hash
/// of the manifest and the graph.
///
/// What this is **not** is a stable wire format. `Debug` output is determined by the values but is
/// not a serialization contract, so a plan cache that outlives a build of this workspace needs a
/// canonical encoding of `tenta_ir::Module`, which `tenta-ir` does not yet provide. That is
/// recorded in the evidence rather than papered over here.
pub(crate) fn graph_digest(module: &Module) -> Result<ContentHash, tenta_ir::Refusal> {
    let domain = SchemaId::new("compiler-source-graph", 2).map_err(|_| {
        tenta_ir::Refusal::malformed_specification(tenta_ir::SpecificationDefect::ZeroLimit)
    })?;
    let rendered = format!("{module:?}");
    let mut hasher = Sha256::new();
    hasher.update(domain.canonical_prefix());
    hasher.update((rendered.len() as u64).to_be_bytes());
    hasher.update(rendered.as_bytes());
    let digest: [u8; 32] = hasher.finalize().into();
    Ok(ContentHash::new(domain, digest))
}

/// One pass of the pipeline.
///
/// A pass says which dialect it produces and produces it together with the witness chapter 9.6
/// requires. It never receives a bare `Module` from a caller: the pipeline takes it out of a
/// [`VerifiedStage`] with the backend in hand, so a pass cannot be run over a graph nothing verified.
pub trait LoweringPass {
    /// The dialect the result is written in. Compared against what the pass actually produced.
    fn target_dialect(&self) -> Dialect;

    /// What this pass does to the numerical lineage.
    ///
    /// A pass that only rewrites structure declares [`AdmittedTransform::Exact`] and the lineage is
    /// unchanged. A pass that loses precision declares the lossy edge with its error contract and
    /// its lineage, and the pipeline derives a **new** root — so a plan compiled through it cannot
    /// carry the fingerprint of the path that did not go through it.
    fn numerical_transform(&self) -> AdmittedTransform {
        AdmittedTransform::Exact
    }

    /// What a region of this pass's output costs, in structural units. Read by the selector that
    /// chooses between target lowering candidates; never a measurement.
    fn declared_cost(&self) -> RegionCost {
        RegionCost::default()
    }

    /// Runs the pass.
    fn run(&self, source: &Module) -> CompilerResult<(Module, LoweringWitness)>;
}

/// One target dialect lowering candidate: the verified result, the lineage it was reached along and
/// what a region of it costs.
///
/// The lineage is per candidate because the candidates are not numerically interchangeable: a fused
/// lowering that loses precision and an unfused one that does not are two different numerical
/// paths, and folding them into one lineage is exactly the "keep the old fingerprint after a loss"
/// pattern chapter 42 forbids.
#[derive(Clone, Debug)]
pub struct TargetLoweringCandidate {
    stage: VerifiedStage,
    lineage: NumericalLineage,
    cost: RegionCost,
}

impl TargetLoweringCandidate {
    #[must_use]
    pub const fn stage(&self) -> &VerifiedStage {
        &self.stage
    }

    #[must_use]
    pub const fn lineage(&self) -> &NumericalLineage {
        &self.lineage
    }
}

impl crate::candidates::CostedCandidate for TargetLoweringCandidate {
    fn region_cost(&self) -> &RegionCost {
        &self.cost
    }
}

/// What one stage did, for the evidence that reports the pipeline stage by stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageRecord {
    pub stage: PipelineStage,
    /// How many legal candidates the stage produced. One for a stage that produces a single value.
    pub candidates: usize,
    /// Which candidate was chosen, for the stages where choosing is a separate decision.
    pub chosen: Option<usize>,
    /// The dialect the stage left the module in, where it changed one.
    pub dialect: Option<Dialect>,
}

/// Chapter 10's pipeline.
///
/// It holds the verification context, the backend every stage's output is verified for, and how far
/// it has got. It does not hold a module: the module is the value passed from stage to stage, and it
/// is always a [`VerifiedStage`].
#[derive(Clone, Debug)]
pub struct Pipeline<'context> {
    context: VerificationContext<'context>,
    /// What this build has been told exists. It is held rather than borrowed once at the entrance
    /// because all four of its vocabularies are resolved at different stages: the target family and
    /// the execution mode at `enter`, the shape class at kernel selection, and the layout classes a
    /// plan admits at `finish`.
    catalog: &'context VariantCatalog,
    backend: BackendId,
    target: TargetDialect,
    execution_mode: ExecutionMode,
    lineage: NumericalLineage,
    at: Option<PipelineStage>,
    trace: Vec<StageRecord>,
}

impl<'context> Pipeline<'context> {
    /// Enters the pipeline with a High IR module, running the architecture builder, the High IR
    /// stage and the semantic verification of chapter 10's third box.
    ///
    /// This is the **only** call to `verify` in the crate. Everything after it goes through
    /// `verify_lowering`, which takes the source as a `VerifiedModule` and re-verifies the result in
    /// full — and a test reads this file and pins that.
    pub fn enter(
        context: VerificationContext<'context>,
        catalog: &'context VariantCatalog,
        execution_mode: &str,
        lineage: NumericalLineage,
        high: &Module,
    ) -> CompilerResult<(Self, VerifiedStage)> {
        let backend = context.target().backend().clone();
        // Fail closed before anything is compiled: a target family nobody declared and an execution
        // mode nobody declared each end the pipeline here rather than becoming a default further
        // down. This is where `VariantCatalog` sits on the path, rather than beside it.
        let target = catalog
            .resolve_target(context.target().dialect().as_str())
            .map_err(CompilerRefusal::from)?;
        let execution_mode = catalog
            .resolve_execution_mode(execution_mode)
            .map_err(CompilerRefusal::from)?;
        let mut pipeline = Self {
            context,
            catalog,
            backend,
            target,
            execution_mode,
            lineage,
            at: None,
            trace: Vec::new(),
        };
        pipeline.record(PipelineStage::ArchitectureBuilder, 1, None, None)?;
        pipeline.record(PipelineStage::HighIr, 1, None, Some(high.dialect))?;
        pipeline.advance(PipelineStage::SemanticVerification)?;
        let module = verify(high, &pipeline.context).map_err(CompilerRefusal::from)?;
        pipeline.trace.push(StageRecord {
            stage: PipelineStage::SemanticVerification,
            candidates: 1,
            chosen: None,
            dialect: Some(high.dialect),
        });
        let stage = VerifiedStage::stamped(module, PipelineStage::SemanticVerification);
        Ok((pipeline, stage))
    }

    /// Canonicalizes and decomposes the High IR into Core Tensor/State IR.
    pub fn decompose(
        &mut self,
        source: &VerifiedStage,
        pass: &dyn LoweringPass,
    ) -> CompilerResult<VerifiedStage> {
        let core = self.lower(
            PipelineStage::CanonicalizationAndDecomposition,
            source,
            pass,
        )?;
        let dialect = core.dialect(&self.backend)?;
        self.record(PipelineStage::CoreIr, 1, None, Some(dialect))?;
        Ok(VerifiedStage::stamped(core.module, PipelineStage::CoreIr))
    }

    /// Generates the fusion, quantization, layout and sharding candidates of chapter 10's sixth box.
    ///
    /// It generates and does not choose. The choice is [`crate::candidates::CandidateSet::select`],
    /// a separate call on a separate object.
    pub fn optimization_candidates<T>(
        &mut self,
        candidates: Vec<T>,
    ) -> CompilerResult<crate::candidates::CandidateSet<T>> {
        let stage = PipelineStage::FusionQuantLayoutShardingCandidates;
        let count = candidates.len();
        let set = crate::candidates::CandidateSet::new(stage, candidates)?;
        self.record(stage, count, None, None)?;
        Ok(set)
    }

    /// Forms the Mid IR regions.
    pub fn form_regions(
        &mut self,
        source: &VerifiedStage,
        pass: &dyn LoweringPass,
    ) -> CompilerResult<VerifiedStage> {
        self.lower(PipelineStage::MidIrRegions, source, pass)
    }

    /// Generates the target dialect lowering candidates.
    ///
    /// Each candidate is itself verified: the set is a set of [`VerifiedStage`]s, so choosing one
    /// cannot pick an unverified graph and the losers were legal too.
    pub fn target_candidates(
        &mut self,
        source: &VerifiedStage,
        passes: &[&dyn LoweringPass],
    ) -> CompilerResult<crate::candidates::CandidateSet<TargetLoweringCandidate>> {
        let stage = PipelineStage::TargetDialectLoweringCandidates;
        self.advance(stage)?;
        let mut lowered = Vec::with_capacity(passes.len());
        for pass in passes {
            let verified = self.run_lowering(stage, source, *pass)?;
            lowered.push(TargetLoweringCandidate {
                stage: verified,
                lineage: self
                    .lineage
                    .apply(&pass.numerical_transform())
                    .map_err(CompilerRefusal::from)?,
                cost: pass.declared_cost(),
            });
        }
        let count = lowered.len();
        let set = crate::candidates::CandidateSet::new(stage, lowered)?;
        let dialect = set.candidate(0)?.stage().dialect(&self.backend)?;
        self.trace.push(StageRecord {
            stage,
            candidates: count,
            chosen: None,
            dialect: Some(dialect),
        });
        Ok(set)
    }

    /// Generates the placement and partitioning candidates.
    pub fn placement_candidates<T>(
        &mut self,
        candidates: Vec<T>,
    ) -> CompilerResult<crate::candidates::CandidateSet<T>> {
        let stage = PipelineStage::PlacementAndPartitionCandidates;
        let count = candidates.len();
        let set = crate::candidates::CandidateSet::new(stage, candidates)?;
        self.record(stage, count, None, None)?;
        Ok(set)
    }

    /// Offers every region to the kernel selection stage.
    ///
    /// The module handed to the sink comes out of the verified stage by naming the backend, so an
    /// illegal graph cannot reach the boundary: a refused lowering means there is no
    /// [`VerifiedStage`] to call this with.
    pub fn select_kernels(
        &mut self,
        source: &VerifiedStage,
        regions: &[(PlanRegion, RegionCost)],
        shape_class: &ShapeClassId,
        execution_mode: ExecutionMode,
        sink: &mut dyn KernelSelectionSink,
    ) -> CompilerResult<Vec<SelectedRegion>> {
        let stage = PipelineStage::KernelSelectionAndAutotuning;
        self.advance(stage)?;
        // The third of the catalog's four vocabularies, resolved on the path rather than beside it.
        // A shape class nobody declared stops the compilation here, before a single region is
        // offered to a kernel registry that would then be asked to specialize for it.
        self.catalog
            .resolve_shape_class(shape_class)
            .map_err(CompilerRefusal::from)?;
        let module = source.take(&self.backend)?;
        let target = self.context.target().dialect();
        let mut selected = Vec::with_capacity(regions.len());
        for (region, cost) in regions {
            let request = RegionSelectionRequest::new(
                region,
                module,
                cost,
                target,
                shape_class,
                execution_mode,
            );
            let answer = sink.offer_region(&request)?;
            check_answer(region.id(), &answer)?;
            selected.push(answer);
        }
        let count = selected.len();
        self.trace.push(StageRecord {
            stage,
            candidates: count,
            chosen: None,
            dialect: None,
        });
        Ok(selected)
    }

    /// Publishes the reusable plan variant of chapter 10's last box.
    ///
    /// The scope may be model or shape class. A request-scoped plan is not the pipeline's product:
    /// it is made per submit from a variant and a snapshot, and offering one here is refused.
    pub fn finish(
        &mut self,
        variant: PlanVariant,
        epoch: PlanEpoch,
        scope: PlanScope,
    ) -> CompilerResult<ExecutionPlan> {
        let stage = PipelineStage::ExecutionPlanVariants;
        // The fourth vocabulary. A plan's state constraints carry the layout classes they admit as
        // values rather than as text, so this is the one door they pass through; a class nobody
        // declared cannot become part of a published plan.
        for class in variant.admitted_layout_classes() {
            self.catalog
                .resolve_layout_class(class)
                .map_err(CompilerRefusal::from)?;
        }
        let plan = match scope {
            PlanScope::Model => ExecutionPlan::model_scoped(variant, epoch),
            PlanScope::ShapeClass => ExecutionPlan::shape_class_scoped(variant, epoch),
            // Its own refusal, not the cache's. `finish` writes to no cache, and answering with
            // `RequestScopeNotPersistable { destination: Model }` would name an attempt nobody made.
            PlanScope::Request => return Err(CompilerRefusal::RequestScopeIsNotAPipelineProduct),
        };
        self.record(stage, 1, None, None)?;
        Ok(plan)
    }

    /// Applies a selector to a stage's candidate set and records which candidate it chose.
    ///
    /// This is the *only* public way to select, because the trace's `chosen` column is part of what
    /// the pipeline promises: chapter 10 separates generating candidates from choosing among them,
    /// and a trace that showed how many candidates existed but never which one ran could not show
    /// that a choice was made at all. The pipeline still does not choose — the selector does — it
    /// only writes down what the selector answered.
    ///
    /// The index goes onto the record of the set's own stage, so a candidate set carried from one
    /// stage and selected as if it belonged to another cannot write into the wrong row.
    pub fn choose<'set, T>(
        &mut self,
        candidates: &'set crate::candidates::CandidateSet<T>,
        region: &PlanRegion,
        selector: &dyn crate::candidates::RegionSelector<T>,
    ) -> CompilerResult<(usize, &'set T)> {
        let (index, chosen) = candidates.select(region, selector)?;
        self.record_choice(candidates.stage(), index)?;
        Ok((index, chosen))
    }

    /// Writes a chosen index onto the record of a stage that has already run.
    fn record_choice(&mut self, stage: PipelineStage, index: usize) -> CompilerResult<()> {
        let record = self
            .trace
            .iter_mut()
            .rev()
            .find(|record| record.stage == stage)
            .ok_or(CompilerRefusal::ChoiceWithoutStage { stage })?;
        if index >= record.candidates {
            return Err(CompilerRefusal::CandidateOutOfRange {
                stage,
                index,
                available: record.candidates,
            });
        }
        if record.chosen.is_some() {
            return Err(CompilerRefusal::ChoiceAlreadyRecorded { stage });
        }
        record.chosen = Some(index);
        Ok(())
    }

    /// What every stage did, in order.
    #[must_use]
    pub fn trace(&self) -> &[StageRecord] {
        &self.trace
    }

    /// How far the pipeline has got.
    #[must_use]
    pub const fn at(&self) -> Option<PipelineStage> {
        self.at
    }

    #[must_use]
    pub const fn backend(&self) -> &BackendId {
        &self.backend
    }

    /// The target family this pipeline resolved through the catalog.
    #[must_use]
    pub const fn target(&self) -> TargetDialect {
        self.target
    }

    /// The execution mode this pipeline resolved through the catalog.
    #[must_use]
    pub const fn execution_mode(&self) -> ExecutionMode {
        self.execution_mode
    }

    /// The numerical lineage as the pipeline has carried it so far.
    #[must_use]
    pub const fn lineage(&self) -> &NumericalLineage {
        &self.lineage
    }

    fn lower(
        &mut self,
        stage: PipelineStage,
        source: &VerifiedStage,
        pass: &dyn LoweringPass,
    ) -> CompilerResult<VerifiedStage> {
        self.advance(stage)?;
        let lowered = self.run_lowering(stage, source, pass)?;
        self.lineage = self
            .lineage
            .apply(&pass.numerical_transform())
            .map_err(CompilerRefusal::from)?;
        let dialect = lowered.dialect(&self.backend)?;
        self.trace.push(StageRecord {
            stage,
            candidates: 1,
            chosen: None,
            dialect: Some(dialect),
        });
        Ok(lowered)
    }

    /// One lowering: take the source out for this backend, run the pass, and verify the result
    /// against the source it came from.
    ///
    /// `verify_lowering` rather than `verify`, always. The difference is the witness: `verify` would
    /// check that the result is a legal graph and say nothing about whether it is a legal *lowering*
    /// of the source, which is the half chapter 9.6's "every pass must preserve the semantics it
    /// declared" lives in.
    fn run_lowering(
        &self,
        stage: PipelineStage,
        source: &VerifiedStage,
        pass: &dyn LoweringPass,
    ) -> CompilerResult<VerifiedStage> {
        let module = source.take(&self.backend)?;
        let (lowered, witness) = pass.run(module)?;
        if lowered.dialect != pass.target_dialect() {
            return Err(CompilerRefusal::Lowering {
                stage,
                op: tenta_ir::OpId::new(0),
                defect: LoweringDefect::ResultDialectMismatch,
            });
        }
        let verified = verify_lowering(source.verified(), &lowered, &witness, &self.context)
            .map_err(CompilerRefusal::from)?;
        Ok(VerifiedStage::stamped(verified, stage))
    }

    fn record(
        &mut self,
        stage: PipelineStage,
        candidates: usize,
        chosen: Option<usize>,
        dialect: Option<Dialect>,
    ) -> CompilerResult<()> {
        self.advance(stage)?;
        self.trace.push(StageRecord {
            stage,
            candidates,
            chosen,
            dialect,
        });
        Ok(())
    }

    /// Moves to the next stage, refusing anything but the successor.
    ///
    /// [`PipelineStage::ALL`] is the only source of what "next" means. A stage that ran twice, a
    /// stage that ran backwards and a stage that was skipped are all the same refusal, and all three
    /// stop the compilation.
    fn advance(&mut self, stage: PipelineStage) -> CompilerResult<()> {
        let expected = match self.at {
            None => PipelineStage::ALL.first().copied(),
            Some(current) => current.successor(),
        };
        match expected {
            Some(expected) if expected == stage => {
                self.at = Some(stage);
                Ok(())
            }
            Some(expected) => Err(CompilerRefusal::StageOutOfOrder {
                expected,
                found: stage,
            }),
            None => Err(CompilerRefusal::StageOutOfOrder {
                expected: PipelineStage::ExecutionPlanVariants,
                found: stage,
            }),
        }
    }
}
