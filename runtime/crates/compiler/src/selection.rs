// =============================================================================
// File: selection.rs
// Description: The boundary to TF-P02-010: what the kernel selection stage is handed and what it
//              must answer, with no way to ask about a single operation.
// Example: sink.offer_region(&request)?
// =============================================================================

//! This file is a boundary, not an implementation. TF-P02-010 owns the kernel registry, the
//! three-valued support answer, the JIT and the autotuning cache; what is owned here is the shape
//! of the question and the shape of the answer, and one prohibition.
//!
//! The prohibition is chapter 10's: *"one does not choose the fastest kernel for each operation in
//! isolation"*. It is structural rather than documented. Every function in this file takes a
//! [`RegionSelectionRequest`], which names a region; there is no variant taking an `OpId`, an `&Op`
//! or an operation's semantics, and a test parses this file's public signatures and fails if one
//! appears.

use crate::error::{CompilerRefusal, CompilerResult};
use tenta_ir::{Module, RegionId, TargetDialect};
use tenta_plan::{PlanRegion, RegionCost};
use tenta_quant::{ExecutionMode, RegisteredSemanticId, ShapeClassId};

/// What the selection stage is asked about one region.
///
/// The module is here because a region is a set of operation identities and a selector has to be
/// able to read what they are. It arrives having been taken out of a verified module for the right
/// backend — see [`crate::pipeline::Pipeline::select_kernels`] — so a selector cannot be handed a
/// graph that was never verified.
#[derive(Clone, Copy, Debug)]
pub struct RegionSelectionRequest<'request> {
    region: &'request PlanRegion,
    module: &'request Module,
    cost: &'request RegionCost,
    target: TargetDialect,
    shape_class: &'request ShapeClassId,
    execution_mode: ExecutionMode,
}

impl<'request> RegionSelectionRequest<'request> {
    /// Builds a request.
    ///
    /// **Not public.** The module in a request is one the pipeline pulled out of a
    /// [`crate::pipeline::VerifiedStage`] by naming the backend, and a public constructor taking a
    /// bare `&Module` would let a caller hand this boundary a graph nothing verified — which is
    /// exactly what invariant 16 forbids and exactly what a public signature invites the card
    /// behind this boundary to do. [`crate::pipeline::Pipeline::select_kernels`] is the only
    /// producer.
    pub(crate) const fn new(
        region: &'request PlanRegion,
        module: &'request Module,
        cost: &'request RegionCost,
        target: TargetDialect,
        shape_class: &'request ShapeClassId,
        execution_mode: ExecutionMode,
    ) -> Self {
        Self {
            region,
            module,
            cost,
            target,
            shape_class,
            execution_mode,
        }
    }

    #[must_use]
    pub const fn region(&self) -> &'request PlanRegion {
        self.region
    }

    #[must_use]
    pub const fn module(&self) -> &'request Module {
        self.module
    }

    /// The whole-region cost, including layout transforms, memory movement and transfers. A
    /// selector that ignores it is making the choice chapter 10 forbids; a selector that never
    /// received it could not do otherwise.
    #[must_use]
    pub const fn cost(&self) -> &'request RegionCost {
        self.cost
    }

    #[must_use]
    pub const fn target(&self) -> TargetDialect {
        self.target
    }

    #[must_use]
    pub const fn shape_class(&self) -> &'request ShapeClassId {
        self.shape_class
    }

    #[must_use]
    pub const fn execution_mode(&self) -> ExecutionMode {
        self.execution_mode
    }
}

/// What the selection stage answers for one region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedRegion {
    region: RegionId,
    kernel: RegisteredSemanticId,
    cost: RegionCost,
}

impl SelectedRegion {
    #[must_use]
    pub const fn new(region: RegionId, kernel: RegisteredSemanticId, cost: RegionCost) -> Self {
        Self {
            region,
            kernel,
            cost,
        }
    }

    #[must_use]
    pub const fn region(&self) -> RegionId {
        self.region
    }

    #[must_use]
    pub const fn kernel(&self) -> &RegisteredSemanticId {
        &self.kernel
    }

    #[must_use]
    pub const fn cost(&self) -> &RegionCost {
        &self.cost
    }
}

/// The kernel selection and autotuning stage, as the pipeline sees it.
///
/// One method, one region at a time, and a refusal that names the region. TF-P02-010 implements it;
/// nothing in this crate does, and nothing in this crate falls back when it refuses.
pub trait KernelSelectionSink {
    fn offer_region(
        &mut self,
        request: &RegionSelectionRequest<'_>,
    ) -> CompilerResult<SelectedRegion>;
}

/// Checks that a selection answers about the region it was asked about.
///
/// A pair of values nothing else would compare: the sink is free code and a selection naming
/// another region would attach a kernel to the wrong operations.
pub(crate) fn check_answer(asked: RegionId, selected: &SelectedRegion) -> CompilerResult<()> {
    if selected.region() == asked {
        Ok(())
    } else {
        Err(CompilerRefusal::SelectionNamesAnotherRegion {
            asked,
            answered: selected.region(),
        })
    }
}
