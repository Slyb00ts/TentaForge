// =============================================================================
// File: lib.rs
// Description: Chapter 10's compilation pipeline — every lowering verified against the source it
//              came from — beside the frozen P01 lowering it did not touch.
// Example: let (mut pipeline, high) = Pipeline::enter(context, &module)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! `compiler` turns a model graph into reusable plan variants. `tenta-plan` holds what it produces;
//! this holds how it gets there.
//!
//! Four rules shape the crate, and each of them is a test rather than a paragraph:
//!
//! - the value a stage passes to the next one is a [`pipeline::VerifiedStage`], whose fields are
//!   private and which is written in exactly one private constructor taking a `VerifiedModule` —
//!   a value only `tenta-ir-verifier` can produce. A stage that forgot to verify has nothing of the
//!   right type to hand on;
//! - after a lowering the pipeline calls `verify_lowering`, never `verify`. The difference is the
//!   witness: `verify` would say the result is a legal graph and nothing about whether it is a legal
//!   *lowering* of the source. There is exactly one `verify` call in the crate and a test pins it;
//! - the stage order is [`tenta_plan::PipelineStage::ALL`] and nothing else. Every advance is to the
//!   successor, so a skipped stage is a refusal;
//! - generating candidates and choosing among them are two types. A stage returns a
//!   [`candidates::CandidateSet`]; a [`candidates::RegionSelector`] reads one. The selector takes a
//!   region, and no function on the selection boundary takes an operation.
//!
//! **The P01 lowering.** [`lower_to_core`] keeps P01's lowering semantics. Its historical bytes
//! were frozen until the B1 custody migration (ADR-0012 amendment of 2026-10-03) moved its
//! intermediate values into a retained [`P01LoweringConstruction`] and charged every step to the
//! caller's construction budget; the historical region and its test are kept as authenticated
//! snapshots, and `the_p01_lowering_snapshots_are_authentic_and_the_entry_still_lowers` checks both
//! their digests and the migrated entry against independently frozen goldens.
//!
//! **Dependency direction.** `compiler -> {plan, ir-verifier, graph} -> ...`. No edge to any backend
//! and none to `serving`; a test reads the manifest and compares the whole dependency set.

pub mod candidates;
pub mod error;
/// The shared test and evidence fixture.
///
/// Gated: 615 lines of scaffolding have no business in the shipped library. It is compiled for the
/// crate's own tests and behind the `fixture` feature, which the `plan-variants` example requires.
#[cfg(any(test, feature = "fixture"))]
pub mod fixture;
pub mod generators;
pub mod passes;
pub mod pipeline;
pub mod selection;

pub use candidates::{CandidateSet, CostedCandidate, LowestRegionCost, RegionSelector};
pub use error::{CompilerRefusal, CompilerResult, LoweringDefect};
#[cfg(any(test, feature = "fixture"))]
pub use fixture::Fixture;
pub use generators::{OptimizationCandidate, PlacementCandidate, PlacementCandidateGenerator};
pub use passes::{
    CoreRule, DecompositionPass, MidRegionPass, MidRule, TargetLoweringPass, TargetRule,
};
pub use pipeline::{LoweringPass, Pipeline, StageRecord, TargetLoweringCandidate, VerifiedStage};
pub use selection::{KernelSelectionSink, RegionSelectionRequest, SelectedRegion};

/// Invariant 16 as a type rule at the level of the pipeline, with three compilations that must fail.
///
/// A stage's output is a [`VerifiedStage`]. Its fields are private and there is no constructor, so
/// even a caller holding a `VerifiedModule` — one the verifier really did produce — cannot label it
/// as the output of a stage the pipeline did not run.
///
/// ```compile_fail
/// use tenta_compiler::VerifiedStage;
/// use tenta_ir_verifier::VerifiedModule;
/// use tenta_plan::PipelineStage;
///
/// fn skip_the_verifier(module: VerifiedModule) -> VerifiedStage {
///     VerifiedStage {
///         module,
///         stage: PipelineStage::CoreIr,
///     }
/// }
/// ```
///
/// Nor is a `VerifiedModule` one: the verifier's own value is not a stage of this pipeline, and
/// there is no conversion, because entering the pipeline is what runs `verify`.
///
/// ```compile_fail
/// use tenta_compiler::VerifiedStage;
/// use tenta_ir_verifier::VerifiedModule;
///
/// fn promote(verified: VerifiedModule) -> VerifiedStage {
///     verified.into()
/// }
/// ```
///
/// And the module inside a stage cannot be read without naming the backend, so a caller cannot hand
/// a graph to something it was not verified for.
///
/// ```compile_fail
/// use tenta_compiler::VerifiedStage;
/// use tenta_ir::Module;
///
/// fn read(stage: &VerifiedStage) -> &Module {
///     stage.module()
/// }
/// ```
///
/// And the boundary a backend is written against cannot be handed a module either. A public
/// constructor taking `&Module` was a hole an external probe walked straight through: an empty
/// `Module::empty(Dialect::Target(GpuSimt))`, which the verifier rejects outright, reached a
/// `KernelSelectionSink` with no `VerifiedStage` anywhere in the call chain.
/// [`Pipeline::select_kernels`](pipeline::Pipeline::select_kernels) is the only producer, and it
/// takes the module out of a verified stage by naming the backend.
///
/// ```compile_fail
/// use tenta_compiler::selection::RegionSelectionRequest;
/// use tenta_ir::Module;
/// use tenta_plan::{PlanRegion, RegionCost};
///
/// fn unverified<'a>(
///     region: &'a PlanRegion,
///     module: &'a Module,
///     cost: &'a RegionCost,
///     class: &'a tenta_quant::ShapeClassId,
/// ) -> RegionSelectionRequest<'a> {
///     RegionSelectionRequest::new(
///         region,
///         module,
///         cost,
///         tenta_ir::TargetDialect::GpuSimt,
///         class,
///         tenta_quant::ExecutionMode::Fast,
///     )
/// }
/// ```
pub mod a_stage_that_forgets_to_verify_does_not_compile {}

// =================================================================================================
// The P01 lowering. Until the B1 custody migration (ADR-0012 amendment of 2026-10-03, original
// model-load stage ownership) these bytes were frozen; their historical bytes are retained as
// `tests/fixtures/p01-frozen/{region,tests}.snapshot` and authenticated by
// `the_p01_lowering_snapshots_are_authentic_and_the_entry_still_lowers`. Lowering semantics,
// node ids, order, encodings, capabilities and state effects are unchanged; what changed is that
// every intermediate value now lives in a retained `P01LoweringConstruction` and every step is
// charged to the caller's construction budget before it runs.
// =================================================================================================

// BEGIN P01 LOWERING
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use tenta_graph::{
    ChargeAmount, ConstructionChargeEvent, ConstructionChargeRequest, ConstructionChargeSite,
    ConstructionCharges, ConstructionInterrupted, ConstructionPhase, CoreGraphConstruction,
    GraphError, RetainedPanicView, ValidatedCoreGraph, ValidatedHighGraph, charge_at,
};
use tenta_ir::{
    Capability, CoreNode, CoreOperation, HighOperation, NodeId, StateKind, state_effect,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredProgram {
    pub graph: ValidatedCoreGraph,
    pub required_capabilities: BTreeSet<Capability>,
}

/// The retained destination of [`lower_to_core`]: output rewrites, `next_id` progress, required
/// capabilities, the raw emitted Core nodes, the pending rewritten inputs of the current node, the
/// nested Core validation child, the completed program and the first typed refusal or raw panic.
/// Neither `Clone` nor `Copy`; every field is private and read through borrow-only projections.
#[derive(Debug, Default)]
pub struct P01LoweringConstruction {
    lowering: LoweringProgress,
    validation: Option<CoreGraphConstruction>,
    completed: Option<LoweredProgram>,
    progress: Option<ConstructionChargeSite>,
    entered: bool,
    stop: Option<ConstructionInterrupted>,
    refusal: Option<CompilerError>,
    panic: Option<Box<dyn Any + Send>>,
}

#[derive(Debug, Default)]
struct LoweringProgress {
    rewrites: BTreeMap<NodeId, NodeId>,
    next_id: Option<u32>,
    required_capabilities: BTreeSet<Capability>,
    nodes: Vec<CoreNode>,
    pending_inputs: Vec<NodeId>,
}

impl P01LoweringConstruction {
    /// An initialized, empty destination.
    pub fn new() -> Self {
        Self::default()
    }

    /// High id → the Core id that now produces its value.
    pub fn rewrites(&self) -> &BTreeMap<NodeId, NodeId> {
        &self.lowering.rewrites
    }

    /// The next free Core id, once the initial `checked_add` has succeeded.
    pub fn next_id(&self) -> Option<u32> {
        self.lowering.next_id
    }

    /// The capabilities collected so far, or `None` once the completed program owns them.
    pub fn required_capabilities(&self) -> &BTreeSet<Capability> {
        match &self.completed {
            Some(program) => &program.required_capabilities,
            None => &self.lowering.required_capabilities,
        }
    }

    /// Every Core node emitted so far, wherever it is now held: here, in the validation child, or
    /// in the completed program.
    pub fn emitted(&self) -> &[CoreNode] {
        if let Some(program) = &self.completed {
            return program.graph.nodes();
        }
        match &self.validation {
            Some(validation) => validation.nodes(),
            None => &self.lowering.nodes,
        }
    }

    /// The rewritten inputs of the node being lowered.
    pub fn pending_inputs(&self) -> &[NodeId] {
        &self.lowering.pending_inputs
    }

    /// The nested Core validation child, once the emitted nodes were handed to it.
    pub fn validation(&self) -> Option<&CoreGraphConstruction> {
        self.validation.as_ref()
    }

    pub fn lowered(&self) -> Option<&LoweredProgram> {
        self.completed.as_ref()
    }

    /// The site of the last event this construction (not its validation child) requested.
    pub fn progress(&self) -> Option<ConstructionChargeSite> {
        self.progress
    }

    pub fn interruption(&self) -> Option<ConstructionInterrupted> {
        self.stop
    }

    /// The lowering's own original refusal (`NodeIdOverflow`). A refusal of the nested Core
    /// validation is not copied here; [`Self::invalid_lowered_graph`] borrows it from the child.
    pub fn refusal(&self) -> Option<&CompilerError> {
        self.refusal.as_ref()
    }

    /// The `GraphError` that makes the emitted graph an invalid lowered graph, borrowed from the
    /// validation child that holds it: one cause, one owner.
    pub fn invalid_lowered_graph(&self) -> Option<&GraphError> {
        self.validation
            .as_ref()
            .and_then(CoreGraphConstruction::refusal)
    }

    /// A raw panic payload caught while lowering; a panic inside Core validation stays in
    /// [`Self::validation`].
    pub fn panic_payload(&self) -> Option<RetainedPanicView<'_>> {
        self.panic.as_deref().map(RetainedPanicView::new)
    }

    /// Moves the completed program out, or returns the whole construction when there is none.
    #[expect(
        clippy::result_large_err,
        reason = "The whole original construction returns intact when there is no completed child."
    )]
    pub fn into_lowered(self) -> Result<LoweredProgram, Self> {
        match self.completed {
            Some(program) => Ok(program),
            None => Err(self),
        }
    }
}

enum LoweringHalt {
    Charge(ConstructionInterrupted),
    Refused(CompilerError),
}

/// Lowers `graph` into `original`, charging `charges` before every step and then validating the
/// emitted Core nodes with the same lender. Stops keep every emitted node and the cause.
pub fn lower_to_core(
    graph: &ValidatedHighGraph,
    original: &mut P01LoweringConstruction,
    charges: &mut dyn ConstructionCharges,
) -> Result<(), ConstructionInterrupted> {
    const PHASE: ConstructionPhase = ConstructionPhase::CoreLowering;
    if original.entered {
        return Err(ConstructionInterrupted::Protocol { phase: PHASE });
    }
    original.entered = true;
    let lowering = &mut original.lowering;
    let progress = &mut original.progress;
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        lower(graph, lowering, progress, &mut *charges)
    }));
    let stop = match outcome {
        Ok(Ok(())) => None,
        Ok(Err(LoweringHalt::Charge(stop))) => Some(stop),
        Ok(Err(LoweringHalt::Refused(error))) => {
            original.refusal = Some(error);
            Some(ConstructionInterrupted::Semantic { phase: PHASE })
        }
        Err(payload) => {
            original.panic = Some(payload);
            Some(ConstructionInterrupted::Panic { phase: PHASE })
        }
    };
    if let Some(stop) = stop {
        original.stop = Some(stop);
        return Err(stop);
    }

    validate_emitted(original, charges)
}

/// Hands the emitted Core nodes to the nested validation child and, when it validates, completes
/// the lowered program. A refusal stays in the child, where `invalid_lowered_graph` borrows it.
fn validate_emitted(
    original: &mut P01LoweringConstruction,
    charges: &mut dyn ConstructionCharges,
) -> Result<(), ConstructionInterrupted> {
    let nodes = std::mem::take(&mut original.lowering.nodes);
    let validation = original
        .validation
        .insert(CoreGraphConstruction::holding(nodes));
    if let Err(stop) = ValidatedCoreGraph::new(validation, charges) {
        original.stop = Some(stop);
        return Err(stop);
    }
    let Some(validation) = original.validation.take() else {
        let stop = ConstructionInterrupted::Protocol {
            phase: ConstructionPhase::CoreValidation,
        };
        original.stop = Some(stop);
        return Err(stop);
    };
    match validation.into_validated() {
        Ok(graph) => {
            original.completed = Some(LoweredProgram {
                graph,
                required_capabilities: std::mem::take(&mut original.lowering.required_capabilities),
            });
            Ok(())
        }
        Err(validation) => {
            original.validation = Some(validation);
            let stop = ConstructionInterrupted::Protocol {
                phase: ConstructionPhase::CoreValidation,
            };
            original.stop = Some(stop);
            Err(stop)
        }
    }
}

/// The original lowering loop, with its three original `checked_add` sites in their original
/// places: the initial one, the convolution's and the recurrence's.
fn lower(
    graph: &ValidatedHighGraph,
    lowering: &mut LoweringProgress,
    progress: &mut Option<ConstructionChargeSite>,
    charges: &mut dyn ConstructionCharges,
) -> Result<(), LoweringHalt> {
    use ConstructionChargeEvent as Event;
    let mut event = |event: ConstructionChargeEvent,
                     item: u64,
                     objects: ChargeAmount,
                     work: ChargeAmount,
                     shape_slots: ChargeAmount|
     -> Result<(), LoweringHalt> {
        charge_at(
            progress,
            charges,
            ConstructionChargeSite::new(ConstructionPhase::CoreLowering, event, item),
            ConstructionChargeRequest::bundle(objects, ChargeAmount::ZERO, work, shape_slots),
        )
        .map_err(LoweringHalt::Charge)
    };
    let high = graph.nodes();
    let n = ChargeAmount::count(high.len());
    let p = ChargeAmount::probe(n);

    event(
        Event::LoweringStart,
        0,
        ChargeAmount::ZERO,
        n + 1,
        ChargeAmount::ZERO,
    )?;
    let mut next_id = high
        .iter()
        .map(|node| node.id.0)
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or(LoweringHalt::Refused(CompilerError::NodeIdOverflow))?;
    lowering.next_id = Some(next_id);

    for (position, node) in high.iter().enumerate() {
        let item = u64::try_from(position).unwrap_or(u64::MAX);
        let capabilities = node.operation.required_capabilities();
        let c = ChargeAmount::count(capabilities.len());
        let k = ChargeAmount::count(node.inputs.len());
        let r = ChargeAmount::count(node.output.dimensions.len());
        event(
            Event::LowerNode,
            item,
            c + k,
            c * 4 + k * (p + 1) + 1,
            ChargeAmount::ZERO,
        )?;
        lowering.required_capabilities.extend(capabilities);
        lowering.pending_inputs.clear();
        for input in &node.inputs {
            let rewritten = lowering.rewrites.get(input).copied().unwrap_or(*input);
            lowering.pending_inputs.push(rewritten);
        }
        let lowered = match node.operation {
            HighOperation::TokenInput => CoreOperation::TokenInput,
            HighOperation::TokenEmbedding { weights } => CoreOperation::EmbeddingGather { weights },
            HighOperation::RmsNorm => CoreOperation::RmsNorm,
            HighOperation::Projection { role, weights } => {
                CoreOperation::QuantizedProjection { role, weights }
            }
            HighOperation::Rotary { encoding } => CoreOperation::Rotary { encoding },
            HighOperation::CausalAttention { gate } => CoreOperation::KvCausalAttention { gate },
            HighOperation::ResidualAdd => CoreOperation::Add,
            HighOperation::GatedSiluMlp { gate, up, down } => {
                CoreOperation::GatedSilu { gate, up, down }
            }
            HighOperation::LogitsProjection { weights } => {
                CoreOperation::LogitsProjection { weights }
            }
            HighOperation::GatedDeltaNet {
                qkv,
                alpha,
                beta,
                output,
            } => {
                event(Event::EmitConvolution, item, ChargeAmount::of(2), r + 3, r)?;
                let convolution_id = NodeId(next_id);
                next_id = next_id
                    .checked_add(1)
                    .ok_or(LoweringHalt::Refused(CompilerError::NodeIdOverflow))?;
                lowering.next_id = Some(next_id);
                lowering.nodes.push(CoreNode {
                    id: convolution_id,
                    operation: CoreOperation::DeltaConvolution,
                    inputs: std::mem::take(&mut lowering.pending_inputs),
                    output: node.output.clone(),
                    state_effects: vec![state_effect(StateKind::Convolution)],
                });
                event(
                    Event::EmitRecurrence,
                    item,
                    ChargeAmount::of(4),
                    r + p + 4,
                    r,
                )?;
                let recurrent_id = NodeId(next_id);
                next_id = next_id
                    .checked_add(1)
                    .ok_or(LoweringHalt::Refused(CompilerError::NodeIdOverflow))?;
                lowering.next_id = Some(next_id);
                lowering.nodes.push(CoreNode {
                    id: recurrent_id,
                    operation: CoreOperation::DeltaRecurrentUpdate {
                        qkv,
                        alpha,
                        beta,
                        output,
                    },
                    inputs: vec![convolution_id],
                    output: node.output.clone(),
                    state_effects: vec![state_effect(StateKind::Recurrent)],
                });
                lowering.rewrites.insert(node.id, recurrent_id);
                continue;
            }
        };
        let e = ChargeAmount::count(node.state_effects.len());
        event(Event::EmitNode, item, e + 2, r + e + p + 1, r)?;
        lowering.nodes.push(CoreNode {
            id: node.id,
            operation: lowered,
            inputs: std::mem::take(&mut lowering.pending_inputs),
            output: node.output.clone(),
            state_effects: node.state_effects.clone(),
        });
        lowering.rewrites.insert(node.id, node.id);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompilerError {
    NodeIdOverflow,
}

impl fmt::Display for CompilerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for CompilerError {}
// END P01 LOWERING

// BEGIN P01 LOWERING TESTS
#[cfg(test)]
mod tests {
    use super::*;
    use tenta_graph::{ConstructionBudget, HighGraphConstruction};
    use tenta_ir::{ElementType, HighNode, StateKind, TensorSpec, WeightEncoding, state_effect};

    #[test]
    fn deltanet_lowers_to_ordered_convolution_and_recurrence() {
        let tokens = HighNode {
            id: NodeId(0),
            operation: HighOperation::TokenInput,
            inputs: Vec::new(),
            output: TensorSpec::new(ElementType::U32, vec![1, 1]).expect("tokens"),
            state_effects: Vec::new(),
        };
        let embedding = HighNode {
            id: NodeId(1),
            operation: HighOperation::TokenEmbedding {
                weights: WeightEncoding::Q8_0,
            },
            inputs: vec![NodeId(0)],
            output: TensorSpec::new(ElementType::F32, vec![1, 1, 16]).expect("embedding"),
            state_effects: Vec::new(),
        };
        let delta = HighNode {
            id: NodeId(2),
            operation: HighOperation::GatedDeltaNet {
                qkv: WeightEncoding::Nvfp4,
                alpha: WeightEncoding::Q8_0,
                beta: WeightEncoding::Q8_0,
                output: WeightEncoding::Q8_0,
            },
            inputs: vec![NodeId(1)],
            output: embedding.output.clone(),
            state_effects: vec![
                state_effect(StateKind::Convolution),
                state_effect(StateKind::Recurrent),
            ],
        };
        let mut budget = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        let mut high = HighGraphConstruction::holding(vec![tokens, embedding, delta]);
        ValidatedHighGraph::new(&mut high, &mut budget).expect("high graph");
        let high = high.validated().expect("high graph");
        let mut original = P01LoweringConstruction::new();
        lower_to_core(high, &mut original, &mut budget).expect("lowered graph");
        let lowered = original.lowered().expect("lowered graph");
        let operations: Vec<_> = lowered
            .graph
            .nodes()
            .iter()
            .map(|node| node.operation)
            .collect();
        assert_eq!(
            operations,
            vec![
                CoreOperation::TokenInput,
                CoreOperation::EmbeddingGather {
                    weights: WeightEncoding::Q8_0
                },
                CoreOperation::DeltaConvolution,
                CoreOperation::DeltaRecurrentUpdate {
                    qkv: WeightEncoding::Nvfp4,
                    alpha: WeightEncoding::Q8_0,
                    beta: WeightEncoding::Q8_0,
                    output: WeightEncoding::Q8_0,
                },
            ]
        );
        assert!(
            lowered
                .required_capabilities
                .contains(&Capability::DeltaRecurrence)
        );
    }
}
// END P01 LOWERING TESTS

#[cfg(test)]
mod nested_validation_tests {
    use super::*;
    use tenta_graph::ConstructionBudget;
    use tenta_ir::{ElementType, TensorSpec, WeightEncoding};

    /// Corpus `c02-core-recurrence-wrong-effect`: a recurrence carrying a Convolution effect.
    fn emitted_with_wrong_effect() -> Vec<CoreNode> {
        let hidden = TensorSpec::new(ElementType::F32, vec![1, 1, 16]).expect("hidden");
        vec![
            CoreNode {
                id: NodeId(0),
                operation: CoreOperation::TokenInput,
                inputs: Vec::new(),
                output: TensorSpec::new(ElementType::U32, vec![1, 1]).expect("tokens"),
                state_effects: Vec::new(),
            },
            CoreNode {
                id: NodeId(1),
                operation: CoreOperation::EmbeddingGather {
                    weights: WeightEncoding::Q8_0,
                },
                inputs: vec![NodeId(0)],
                output: hidden.clone(),
                state_effects: Vec::new(),
            },
            CoreNode {
                id: NodeId(2),
                operation: CoreOperation::DeltaConvolution,
                inputs: vec![NodeId(1)],
                output: hidden.clone(),
                state_effects: vec![state_effect(StateKind::Convolution)],
            },
            CoreNode {
                id: NodeId(3),
                operation: CoreOperation::DeltaRecurrentUpdate {
                    qkv: WeightEncoding::Nvfp4,
                    alpha: WeightEncoding::Q8_0,
                    beta: WeightEncoding::Q8_0,
                    output: WeightEncoding::Q8_0,
                },
                inputs: vec![NodeId(2)],
                output: hidden,
                state_effects: vec![state_effect(StateKind::Convolution)],
            },
        ]
    }

    /// Review L2: a Core validation refusal has one owner, the child. The parent stores no copy and
    /// its projection borrows the child's value at the child's address. The real lowering cannot
    /// emit an invalid graph, so the emitted nodes are placed directly before the real step.
    #[test]
    fn a_nested_validation_refusal_is_borrowed_from_the_child_not_copied() {
        let mut original = P01LoweringConstruction::new();
        original.entered = true;
        original.lowering.nodes = emitted_with_wrong_effect();
        let mut budget = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        assert_eq!(
            validate_emitted(&mut original, &mut budget),
            Err(ConstructionInterrupted::Semantic {
                phase: ConstructionPhase::CoreValidation
            })
        );
        assert_eq!(original.refusal(), None, "the parent holds no copy");
        let child = original
            .validation()
            .and_then(CoreGraphConstruction::refusal)
            .expect("the child keeps the refusal");
        let borrowed = original.invalid_lowered_graph().expect("borrowed refusal");
        assert!(std::ptr::eq(borrowed, child));
        assert_eq!(borrowed, &GraphError::IllegalStateEffects(NodeId(3)));
        assert_eq!(original.emitted().len(), 4);
        assert!(original.lowered().is_none());
    }
}

#[cfg(test)]
mod pipeline_tests;
