// =============================================================================
// File: selection.rs
// Description: The implementation of the compiler's kernel-selection boundary: one region at a
//              time, one exact key, one whole-region cost account, and no fallback.
// Example: pipeline.select_kernels(&stage, &regions, &class, mode, &mut selector)?
// =============================================================================

//! This is the far side of `TF-P02-008`'s boundary. What arrives is a
//! [`tenta_compiler::RegionSelectionRequest`] — a region, the verified module, the whole-region
//! cost, the target dialect, the shape class and the execution mode. What is answered is a
//! [`tenta_compiler::SelectedRegion`] or a refusal.
//!
//! The request does not carry four of the ten key fields, and it cannot: physical layouts, the
//! weight quant spec, the state access profiles and the capability set a kernel requires are
//! decisions of the placement and of the device, not facts of the graph. They come from a
//! [`SelectionEnvironment`] the selector is constructed with — which is also where the *live*
//! device's declared capabilities come from, kept deliberately separate from the ones the key
//! requires, because those two being the same value is how a detected capability turns into an
//! assumed execution path.
//!
//! There is exactly one path from a request to an answer and it is [`RegionKernelSelector::decide`].
//! Every branch in it either returns an exact hit or returns a refusal; a test parses this file and
//! fails if a second `Ok(SelectedRegion` appears.

use crate::cost::{KernelCostModel, RegionCostAccount};
use crate::error::{KernelRefusal, KernelResult, UnsupportedKernelReason};
use crate::kernel::KernelContext;
use crate::key::{KernelKey, KernelKeyDraft, RegionOperation, StateKernelAccessProfileId};
use crate::registry::KernelRegistry;
use crate::support::SupportResult;
use crate::target::TargetClass;
use std::collections::{BTreeMap, BTreeSet};
use tenta_compiler::{
    CompilerRefusal, CompilerResult, KernelSelectionSink, RegionSelectionRequest, SelectedRegion,
};
use tenta_core_types::CapabilitySet;
use tenta_ir::{GraphLimits, IrRegistry, Module, OpId, RegionId, ValueId};
use tenta_memory::PhysicalLayout;
use tenta_plan::{PipelineStage, PlanRegion, RegionCost};
use tenta_quant::{ElementType, QuantSpecId};

/// The facts a selection needs that a graph does not contain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionEnvironment {
    target: TargetClass,
    layouts: Vec<PhysicalLayout>,
    quant: Option<QuantSpecId>,
    state_access: Vec<StateKernelAccessProfileId>,
    required_capabilities: CapabilitySet,
    device_capabilities: CapabilitySet,
}

impl SelectionEnvironment {
    /// Builds the environment.
    ///
    /// `required_capabilities` is part of the *key* — the mask a kernel of this class declares.
    /// `device_capabilities` is what the live adapter declared. They are two parameters rather than
    /// one because folding them would make "the device says it can" mean "the kernel is chosen",
    /// which is the forbidden pattern in chapter 42's list.
    #[must_use]
    pub const fn new(
        target: TargetClass,
        layouts: Vec<PhysicalLayout>,
        quant: Option<QuantSpecId>,
        state_access: Vec<StateKernelAccessProfileId>,
        required_capabilities: CapabilitySet,
        device_capabilities: CapabilitySet,
    ) -> Self {
        Self {
            target,
            layouts,
            quant,
            state_access,
            required_capabilities,
            device_capabilities,
        }
    }

    #[must_use]
    pub const fn target(&self) -> &TargetClass {
        &self.target
    }

    #[must_use]
    pub const fn device_capabilities(&self) -> &CapabilitySet {
        &self.device_capabilities
    }
}

/// What the selector recorded about one region it answered.
#[derive(Clone, Debug)]
pub struct SelectionRecord {
    region: RegionId,
    key: KernelKey,
    account: RegionCostAccount,
    support: SupportResult,
}

impl SelectionRecord {
    #[must_use]
    pub const fn region(&self) -> RegionId {
        self.region
    }

    #[must_use]
    pub const fn key(&self) -> &KernelKey {
        &self.key
    }

    /// Both halves of the cost: the neighbourhood the compiler computed and the kernel's own
    /// thirteen components. A report that prints one without the other is printing half a decision.
    #[must_use]
    pub const fn account(&self) -> &RegionCostAccount {
        &self.account
    }

    #[must_use]
    pub const fn support(&self) -> &SupportResult {
        &self.support
    }
}

/// What the selector recorded about one region it refused.
///
/// The compiler's refusal enum has no kernel variant, so only the *class* of the refusal crosses
/// the boundary. The reason is kept here, whole, because a planner that has to act on it needs the
/// field and the cause and not "no legal candidate at this stage".
#[derive(Clone, Debug)]
pub struct SelectionRefusalRecord {
    region: RegionId,
    refusal: KernelRefusal,
}

impl SelectionRefusalRecord {
    #[must_use]
    pub const fn region(&self) -> RegionId {
        self.region
    }

    #[must_use]
    pub const fn refusal(&self) -> &KernelRefusal {
        &self.refusal
    }
}

/// The kernel selection stage.
pub struct RegionKernelSelector<'selector> {
    registry: &'selector KernelRegistry,
    registry_of_operations: &'selector IrRegistry,
    environment: SelectionEnvironment,
    model: KernelCostModel,
    records: Vec<SelectionRecord>,
    refusals: Vec<SelectionRefusalRecord>,
}

impl<'selector> RegionKernelSelector<'selector> {
    #[must_use]
    pub fn new(
        registry: &'selector KernelRegistry,
        registry_of_operations: &'selector IrRegistry,
        environment: SelectionEnvironment,
        model: KernelCostModel,
    ) -> Self {
        Self {
            registry,
            registry_of_operations,
            environment,
            model,
            records: Vec::new(),
            refusals: Vec::new(),
        }
    }

    /// Every region answered, in the order they were offered.
    #[must_use]
    pub fn records(&self) -> &[SelectionRecord] {
        &self.records
    }

    /// Every region refused, with the whole reason.
    #[must_use]
    pub fn refusals(&self) -> &[SelectionRefusalRecord] {
        &self.refusals
    }

    /// Derives the exact key a region needs.
    ///
    /// Six fields come from the request and four from the environment. Nothing is guessed and
    /// nothing is defaulted: an operand whose type the module does not contain is a refusal, not an
    /// element type chosen because it is common.
    pub(crate) fn key_for(
        &self,
        region: &PlanRegion,
        module: &Module,
        request_target_matches: bool,
        shape_class: &tenta_quant::ShapeClassId,
        execution_mode: tenta_quant::ExecutionMode,
    ) -> KernelResult<KernelKey> {
        if !request_target_matches {
            return Err(KernelRefusal::UnknownVariant {
                subject: crate::error::VariantSubject::Target,
            });
        }
        let signature = RegionSignature::read(region, module)?;
        let draft = KernelKeyDraft {
            op: RegionOperation::new(signature.semantics, self.registry_of_operations)?,
            input_types: signature.inputs,
            output_types: signature.outputs,
            layouts: self.environment.layouts.clone(),
            quant: self.environment.quant.clone(),
            state_access: self.environment.state_access.clone(),
            target: self.environment.target.clone(),
            required_capabilities: self.environment.required_capabilities.clone(),
            shape_class: shape_class.clone(),
            execution_mode,
        };
        KernelKey::new(draft, self.registry_of_operations)
    }

    /// The one path from a request to an answer.
    pub(crate) fn decide(
        &mut self,
        region: &PlanRegion,
        module: &Module,
        neighbourhood: &RegionCost,
        request_target_matches: bool,
        shape_class: &tenta_quant::ShapeClassId,
        execution_mode: tenta_quant::ExecutionMode,
    ) -> KernelResult<SelectedRegion> {
        let key = self.key_for(
            region,
            module,
            request_target_matches,
            shape_class,
            execution_mode,
        )?;
        let entry = self.registry.select(&key)?;

        // A declared capability is not an execution path. Every capability the key requires must
        // also be one the live adapter declared, and the answer is the capability answer rather
        // than a boolean, so a planner can lower to a declared version instead of rediscovering
        // the fact by scanning the set.
        let undeclared = key.required_capabilities().iter().find_map(|capability| {
            self.environment
                .device_capabilities
                .require(capability)
                .err()
        });
        if let Some(unsupported) = undeclared {
            return Err(KernelRefusal::UnsupportedKernel {
                key: Box::new(key),
                reason: UnsupportedKernelReason::CapabilityNotDeclared(unsupported),
            });
        }

        let context = KernelContext::new(
            &key,
            region,
            module,
            neighbourhood,
            &self.environment.device_capabilities,
        );
        let support = entry.kernel().supports(&context);
        if let Some(refusal) = support.refusal() {
            return Err(KernelRefusal::UnsupportedKernel {
                key: Box::new(key),
                reason: UnsupportedKernelReason::KernelDeclined(Box::new(refusal)),
            });
        }
        let mut estimate = entry.kernel().estimate_cost(&context)?;
        if let Some(transform) = support.transform() {
            estimate = estimate.add(transform.cost())?;
        }
        let identity = entry.descriptor().identity().clone();
        let account = RegionCostAccount::new(*neighbourhood, estimate);
        // Evaluated, not merely stored: a selection that never totalled the account would be
        // choosing without the layout, transfer and neighbouring-region costs it was handed.
        let _total = self.model.evaluate_account(&account)?;
        let projected = account.projected()?;
        self.records.push(SelectionRecord {
            region: region.id(),
            key,
            account,
            support,
        });
        Ok(SelectedRegion::new(region.id(), identity, projected))
    }
}

impl KernelSelectionSink for RegionKernelSelector<'_> {
    fn offer_region(
        &mut self,
        request: &RegionSelectionRequest<'_>,
    ) -> CompilerResult<SelectedRegion> {
        let target_matches = request.target() == self.environment.target.dialect();
        let region = request.region().id();
        match self.decide(
            request.region(),
            request.module(),
            request.cost(),
            target_matches,
            request.shape_class(),
            request.execution_mode(),
        ) {
            Ok(selected) => Ok(selected),
            Err(refusal) => {
                self.refusals
                    .push(SelectionRefusalRecord { region, refusal });
                Err(CompilerRefusal::NoLegalCandidate {
                    stage: PipelineStage::KernelSelectionAndAutotuning,
                })
            }
        }
    }
}

/// What a region's operations say about the kernel it needs.
struct RegionSignature {
    semantics: Vec<tenta_quant::RegisteredSemanticId>,
    inputs: Vec<ElementType>,
    outputs: Vec<ElementType>,
}

impl RegionSignature {
    /// Reads a region's signature out of the module.
    ///
    /// Inputs are the operands the region consumes and does not produce; outputs are the results it
    /// produces and does not consume. An operand whose definition is nowhere in the module is a
    /// refusal naming it: a signature built by skipping what it could not find would key a kernel
    /// on a graph it does not describe.
    fn read(region: &PlanRegion, module: &Module) -> KernelResult<Self> {
        let entries = module.walk_bounded(GraphLimits::STRICT).map_err(|_| {
            KernelRefusal::RegionNotInModule {
                region: region.id().get(),
            }
        })?;

        let mut types: BTreeMap<ValueId, ElementType> = BTreeMap::new();
        for value in &module.inputs {
            types.insert(value.id, value.value_type.element().clone());
        }
        let mut ops: BTreeMap<OpId, &tenta_ir::Op> = BTreeMap::new();
        for entry in &entries {
            ops.insert(entry.op.id, entry.op);
            for result in &entry.op.results {
                types.insert(result.id, result.value_type.element().clone());
            }
        }

        let mut produced: BTreeSet<ValueId> = BTreeSet::new();
        let mut consumed: BTreeSet<ValueId> = BTreeSet::new();
        let mut semantics = Vec::with_capacity(region.ops().len());
        for id in region.ops() {
            let op = ops
                .get(id)
                .ok_or(KernelRefusal::OperationNotInModule { op: id.get() })?;
            semantics.push(op.semantics.clone());
            for result in &op.results {
                produced.insert(result.id);
            }
            for operand in &op.operands {
                consumed.insert(*operand);
            }
        }

        let mut inputs = Vec::new();
        let mut seen_inputs = BTreeSet::new();
        for id in region.ops() {
            let op = ops
                .get(id)
                .ok_or(KernelRefusal::OperationNotInModule { op: id.get() })?;
            for operand in &op.operands {
                if produced.contains(operand) || !seen_inputs.insert(*operand) {
                    continue;
                }
                let element = types
                    .get(operand)
                    .ok_or(KernelRefusal::OperationNotInModule { op: id.get() })?;
                inputs.push(element.clone());
            }
        }

        let mut outputs = Vec::new();
        for id in region.ops() {
            let op = ops
                .get(id)
                .ok_or(KernelRefusal::OperationNotInModule { op: id.get() })?;
            for result in &op.results {
                if consumed.contains(&result.id) {
                    continue;
                }
                outputs.push(result.value_type.element().clone());
            }
        }

        Ok(Self {
            semantics,
            inputs,
            outputs,
        })
    }
}
