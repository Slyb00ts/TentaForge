// =============================================================================
// File: catalog.rs
// Description: The four closed vocabularies a plan resolves names against, and the refusals that
//              replace their defaults.
// Example: catalog.resolve_target("gpu-simt")?
// =============================================================================

//! Four things arrive at a planner as text: a shape class, a target, a layout and an execution
//! mode. Each of them has an obvious default — the only class, the only target, `Contiguous`,
//! `Fast` — and each of those defaults is a way for a configuration typo to become a silently
//! different plan.
//!
//! So each of them is resolved here against something that was declared, and neither a spelling
//! this build does not know nor a member nobody declared has an answer. The refusal never echoes
//! the spelling: an error that repeats untrusted bytes into a log moves them somewhere they are
//! trusted.

use crate::error::{PlanRefusal, PlanResult, VariantSubject};
use std::collections::{BTreeMap, BTreeSet};
use tenta_device::state::StateLayoutClass;
use tenta_ir::TargetDialect;
use tenta_quant::{ExecutionMode, ShapeClassId};
use tenta_tensor::ShapeClass;

/// What this build has been told exists.
#[derive(Clone, Debug, Default)]
pub struct VariantCatalog {
    shape_classes: BTreeMap<ShapeClassId, ShapeClass>,
    targets: BTreeSet<TargetDialect>,
    layouts: BTreeSet<StateLayoutClass>,
    execution_modes: BTreeSet<ExecutionMode>,
}

impl VariantCatalog {
    /// An empty catalog. Every resolution against it refuses, which is the correct behaviour for a
    /// planner nobody has configured yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares a shape class, refusing a second class under one identity.
    ///
    /// The refusal is `DuplicateDeclaration`, not `UnknownVariant`: a duplicate is the opposite of
    /// an unknown, and answering with the wrong reason is how a caller retries the wrong fix.
    pub fn declare_shape_class(&mut self, class: ShapeClass) -> PlanResult<()> {
        let id = class.id().clone();
        if self.shape_classes.insert(id, class).is_some() {
            return Err(PlanRefusal::DuplicateDeclaration {
                subject: VariantSubject::ShapeClass,
            });
        }
        Ok(())
    }

    pub fn declare_target(&mut self, target: TargetDialect) {
        self.targets.insert(target);
    }

    pub fn declare_layout(&mut self, layout: StateLayoutClass) {
        self.layouts.insert(layout);
    }

    pub fn declare_execution_mode(&mut self, mode: ExecutionMode) {
        self.execution_modes.insert(mode);
    }

    /// Resolves a shape class by identity.
    pub fn resolve_shape_class(&self, id: &ShapeClassId) -> PlanResult<&ShapeClass> {
        self.shape_classes
            .get(id)
            .ok_or(PlanRefusal::UnknownVariant {
                subject: VariantSubject::ShapeClass,
            })
    }

    /// Resolves a target dialect from its canonical spelling.
    ///
    /// The list of families is written out here — `tenta_ir::TargetDialect` has no iterator — but
    /// the *spellings* are not: each candidate is compared through its own `as_str`, so this file
    /// cannot spell a family differently from the enum. What it can do is miss a family added
    /// upstream, which `every_declared_target_resolves_by_its_own_spelling` catches for every
    /// family listed and `TargetDialect`'s own closedness catches at the compiler for one added.
    pub fn resolve_target(&self, text: &str) -> PlanResult<TargetDialect> {
        let parsed = [
            TargetDialect::CpuVector,
            TargetDialect::GpuSimt,
            TargetDialect::NpuGraph,
            TargetDialect::Transport,
            TargetDialect::Collective,
        ]
        .into_iter()
        .find(|dialect| dialect.as_str() == text)
        .ok_or(PlanRefusal::UnknownVariant {
            subject: VariantSubject::Target,
        })?;
        self.declared(
            self.targets.contains(&parsed),
            VariantSubject::Target,
            parsed,
        )
    }

    /// Resolves a state layout class from its canonical spelling.
    pub fn resolve_layout(&self, text: &str) -> PlanResult<StateLayoutClass> {
        let parsed = match text {
            "blocked" => StateLayoutClass::Blocked,
            "contiguous" => StateLayoutClass::Contiguous,
            "paged" => StateLayoutClass::Paged,
            _ => {
                return Err(PlanRefusal::UnknownVariant {
                    subject: VariantSubject::Layout,
                });
            }
        };
        self.resolve_layout_class(parsed)
    }

    /// Resolves a layout class a caller already holds as a value, refusing one nobody declared.
    ///
    /// The text door parses and then arrives here, so the two doors answer with one rule rather
    /// than two. It exists because the layout vocabulary does not only arrive as text: a plan's
    /// [`crate::StateRepresentationConstraint`] carries the classes it admits as values, and until
    /// this existed those classes reached a published plan without ever meeting the catalog.
    pub fn resolve_layout_class(&self, class: StateLayoutClass) -> PlanResult<StateLayoutClass> {
        self.declared(self.layouts.contains(&class), VariantSubject::Layout, class)
    }

    /// Resolves an execution mode from its canonical spelling.
    pub fn resolve_execution_mode(&self, text: &str) -> PlanResult<ExecutionMode> {
        let parsed = match text {
            "fast" => ExecutionMode::Fast,
            "deterministic" => ExecutionMode::Deterministic,
            "reference" => ExecutionMode::Reference,
            _ => {
                return Err(PlanRefusal::UnknownVariant {
                    subject: VariantSubject::ExecutionMode,
                });
            }
        };
        self.declared(
            self.execution_modes.contains(&parsed),
            VariantSubject::ExecutionMode,
            parsed,
        )
    }

    fn declared<T>(&self, present: bool, subject: VariantSubject, value: T) -> PlanResult<T> {
        if present {
            Ok(value)
        } else {
            Err(PlanRefusal::VariantNotDeclared { subject })
        }
    }
}
