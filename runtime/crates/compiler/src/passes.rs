// =============================================================================
// File: passes.rs
// Description: The three lowerings chapter 10 draws, each driven by a declared rule table rather
//              than by a condition on a model name.
// Example: DecompositionPass::new(rules).run(&module)?
// =============================================================================

//! Each pass here is a rewriting of one dialect into the next, driven by a table the architecture
//! builder declares. An operation with no rule is a refusal: chapter 42 forbids `if model == X`, and
//! the way to keep that true is that a pass knows nothing except what it was handed.
//!
//! None of these passes verifies anything. Verification is [`crate::pipeline::Pipeline`]'s, and it
//! happens to the result of every one of them.

use crate::error::{CompilerRefusal, CompilerResult, LoweringDefect};
use crate::generators::OptimizationCandidate;
use crate::pipeline::LoweringPass;
use std::collections::BTreeMap;
use tenta_ir::{
    CorePayload, Dialect, LoweringStep, LoweringWitness, MidDecisions, Module, Op,
    OperationPayload, PlanTransform, Region, ShardingSpec, TargetDialect, TargetPayload,
};
use tenta_plan::{AdmittedTransform, PipelineStage, RegionCost};
use tenta_quant::RegisteredSemanticId;

/// What one High operation becomes in the Core dialect.
#[derive(Clone, Debug, PartialEq)]
pub struct CoreRule {
    pub semantics: RegisteredSemanticId,
    pub payload: CorePayload,
}

/// What one Core operation becomes in the Mid dialect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MidRule {
    pub semantics: RegisteredSemanticId,
    pub decisions: MidDecisions,
}

/// What one Mid operation becomes in a target dialect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetRule {
    pub semantics: RegisteredSemanticId,
}

/// Canonicalization and decomposition: High IR into Core Tensor/State IR.
#[derive(Clone, Debug)]
pub struct DecompositionPass {
    rules: BTreeMap<RegisteredSemanticId, CoreRule>,
}

impl DecompositionPass {
    #[must_use]
    pub const fn new(rules: BTreeMap<RegisteredSemanticId, CoreRule>) -> Self {
        Self { rules }
    }
}

impl LoweringPass for DecompositionPass {
    fn target_dialect(&self) -> Dialect {
        Dialect::Core
    }

    fn run(&self, source: &Module) -> CompilerResult<(Module, LoweringWitness)> {
        rewrite(
            source,
            Dialect::Core,
            PipelineStage::CanonicalizationAndDecomposition,
            PlanTransform::Decomposition,
            None,
            |op| {
                self.rules.get(&op.semantics).map(|rule| {
                    (
                        rule.semantics.clone(),
                        OperationPayload::Core(Box::new(rule.payload.clone())),
                    )
                })
            },
        )
    }
}

/// Mid IR region formation: Core into Mid, where the optimization decisions become explicit.
///
/// Chapter 9.3 calls the Mid level the level at which layouts, sharding, placement hints and
/// quantization stop being implicit. This pass is where the chosen optimization candidate becomes
/// that: [`Self::applying`] writes the candidate's quantization into every operation's
/// [`MidDecisions`] and its sharding onto every operation, and the pipeline then re-verifies the
/// result, so a decision that was chosen is a decision the verifier has checked — an out-of-range
/// shard axis or an unregistered quantization format is a refusal here rather than a field nobody
/// reads.
#[derive(Clone, Debug)]
pub struct MidRegionPass {
    rules: BTreeMap<RegisteredSemanticId, MidRule>,
    quantization: Option<RegisteredSemanticId>,
    sharding: Option<ShardingSpec>,
}

impl MidRegionPass {
    #[must_use]
    pub const fn new(rules: BTreeMap<RegisteredSemanticId, MidRule>) -> Self {
        Self {
            rules,
            quantization: None,
            sharding: None,
        }
    }

    /// The same pass, applying the quantization and the sharding of a chosen optimization candidate.
    ///
    /// The fusion boundary and the materialization are not applied here: they are the region's
    /// shape, they reach the plan through its [`tenta_plan::PlanRegion`]s, and the rule table
    /// already decides them per operation — including the one illegal combination a test needs.
    #[must_use]
    pub fn applying(mut self, chosen: &OptimizationCandidate) -> Self {
        self.quantization.clone_from(&chosen.quantization);
        self.sharding = chosen.sharding;
        self
    }
}

impl LoweringPass for MidRegionPass {
    fn target_dialect(&self) -> Dialect {
        Dialect::Mid
    }

    fn run(&self, source: &Module) -> CompilerResult<(Module, LoweringWitness)> {
        rewrite(
            source,
            Dialect::Mid,
            PipelineStage::MidIrRegions,
            PlanTransform::Decomposition,
            self.sharding,
            |op| {
                self.rules.get(&op.semantics).map(|rule| {
                    let mut decisions = rule.decisions.clone();
                    decisions.quantization.clone_from(&self.quantization);
                    (
                        rule.semantics.clone(),
                        OperationPayload::Mid(Box::new(decisions)),
                    )
                })
            },
        )
    }
}

/// One target dialect lowering candidate.
///
/// A candidate rather than *the* lowering: chapter 10's box is plural, and several rule tables can
/// produce several legal target modules for one Mid module. Which one runs is somebody else's
/// decision.
#[derive(Clone, Debug)]
pub struct TargetLoweringPass {
    family: TargetDialect,
    transform: PlanTransform,
    numerical: AdmittedTransform,
    cost: RegionCost,
    rules: BTreeMap<RegisteredSemanticId, TargetRule>,
}

impl TargetLoweringPass {
    /// Builds a candidate pass.
    ///
    /// `numerical` is what this candidate does to the lineage. A fused lowering that accumulates
    /// differently is a lossy edge and says so; the pipeline then derives a new lineage root for
    /// this candidate alone, so choosing it cannot produce a plan carrying the unfused path's
    /// numerical fingerprint.
    #[must_use]
    pub const fn new(
        family: TargetDialect,
        transform: PlanTransform,
        numerical: AdmittedTransform,
        cost: RegionCost,
        rules: BTreeMap<RegisteredSemanticId, TargetRule>,
    ) -> Self {
        Self {
            family,
            transform,
            numerical,
            cost,
            rules,
        }
    }
}

impl LoweringPass for TargetLoweringPass {
    fn target_dialect(&self) -> Dialect {
        Dialect::Target(self.family)
    }

    fn numerical_transform(&self) -> AdmittedTransform {
        self.numerical.clone()
    }

    fn declared_cost(&self) -> RegionCost {
        self.cost
    }

    fn run(&self, source: &Module) -> CompilerResult<(Module, LoweringWitness)> {
        let family = self.family;
        rewrite(
            source,
            Dialect::Target(family),
            PipelineStage::TargetDialectLoweringCandidates,
            self.transform.clone(),
            None,
            |op| {
                self.rules.get(&op.semantics).map(|rule| {
                    (
                        rule.semantics.clone(),
                        OperationPayload::Target(TargetPayload { family }),
                    )
                })
            },
        )
    }
}

/// The shared rewriting.
///
/// Every operation keeps its identity, its operands, its results, its effects, its dependency tokens
/// and its sharding; only the semantics and the payload change. That is what makes the witness
/// checkable: an operation that kept its effects and became one operation of the level below is the
/// case chapter 9.6's semantic preservation check is written for.
///
/// A nested region is refused rather than skipped, and refused *by name*. A pass that silently left
/// a region alone would produce a module in the target dialect containing operations of another one.
/// Chapter 9.1 gives region-valued operations two legal endings — a decomposition rule, or a backend
/// that claims the region through `RealizationTarget::NativeRegion` — and this crate implements
/// neither, so the refusal says exactly that rather than borrowing the "no rule for these semantics"
/// answer, which would send a reader to write a rule that the rewriting could not apply anyway.
///
/// `sharding` is the one part of an operation other than its semantics and its payload that a pass
/// may rewrite, and only the Mid region pass passes anything but `None`: chapter 9.3 puts the shard
/// decision at that level. `None` keeps whatever the source operation declared.
fn rewrite(
    source: &Module,
    dialect: Dialect,
    stage: PipelineStage,
    transform: PlanTransform,
    sharding: Option<ShardingSpec>,
    rule: impl Fn(&Op) -> Option<(RegisteredSemanticId, OperationPayload)>,
) -> CompilerResult<(Module, LoweringWitness)> {
    let mut ops = Vec::with_capacity(source.body.ops.len());
    let mut steps = Vec::with_capacity(source.body.ops.len());
    for op in &source.body.ops {
        if !op.regions.is_empty() {
            return Err(CompilerRefusal::Lowering {
                stage,
                op: op.id,
                defect: LoweringDefect::RegionValuedOperationNotLowered,
            });
        }
        let Some((semantics, payload)) = rule(op) else {
            return Err(CompilerRefusal::Lowering {
                stage,
                op: op.id,
                defect: LoweringDefect::NoRuleForSemantics,
            });
        };
        let mut lowered = op.clone();
        lowered.semantics = semantics;
        lowered.payload = payload;
        if sharding.is_some() {
            lowered.sharding = sharding;
        }
        steps.push(LoweringStep {
            source: op.id,
            results: [op.id].into_iter().collect(),
            transform: transform.clone(),
        });
        ops.push(lowered);
    }
    let module = Module {
        dialect,
        inputs: source.inputs.clone(),
        body: Region {
            id: source.body.id,
            arguments: source.body.arguments.clone(),
            ops,
            results: source.body.results.clone(),
            result_tokens: source.body.result_tokens.clone(),
        },
        state: source.state.clone(),
        communicators: source.communicators.clone(),
    };
    let witness = LoweringWitness::new(steps).map_err(CompilerRefusal::from)?;
    Ok((module, witness))
}
