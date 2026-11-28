// =============================================================================
// File: plan.rs
// Description: The plan itself: its three durability scopes, the epoch it cannot exist without,
//              and the one accessor that hands the variant out.
// Example: plan.executable(published_epoch)?
// =============================================================================

use crate::constraint::StateRepresentationConstraint;
use crate::error::{PlanRefusal, PlanResult};
use crate::fingerprint::{NumericalLineage, StatefulVariantFingerprint};
use crate::snapshot::ExecutionSnapshot;
use crate::variant::{PlanVariant, PlanVariantDraft};
use std::collections::BTreeMap;
use tenta_core_types::{ContentHash, PlanEpoch};
use tenta_ir::StateSlot;
use tenta_quant::ElementType;
use tenta_tensor::ShapeClassCacheKey;

/// The three durability scopes of chapter 10's table.
///
/// Closed and without a `Default`: which scope a plan has decides whether it may outlive the request
/// that produced it, and a default would decide that by accident.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlanScope {
    /// Constant regions and the weight mapping. Keyed by manifest and graph hash.
    Model,
    /// A specialization: decode `M=1`, prefill 1–8k. Keyed by shape class, batch class and dtype.
    ShapeClass,
    /// One request's residency and deadline. **Not** globally persisted.
    Request,
}

impl PlanScope {
    /// Whether a cache that outlives the request may hold a plan of this scope.
    #[must_use]
    pub const fn is_persistable(self) -> bool {
        match self {
            Self::Model | Self::ShapeClass => true,
            Self::Request => false,
        }
    }
}

/// A plan, with the epoch it runs under.
///
/// There is no constructor that omits the epoch, no `Option<PlanEpoch>` field and no `Default`.
/// Invariant 26 says an executor runs exactly one published epoch; a plan that could be built
/// without one would be a plan an executor has to guess about.
///
/// There is also no plain accessor for the variant. [`Self::executable`] is the only way to it and
/// it takes the published epoch, so comparing the plan's epoch against the published one **is**
/// getting the plan out — the same shape `VerifiedModule::take` uses for invariant 16, and for the
/// same reason: a check a caller has to remember is a check a caller eventually forgets.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionPlan {
    variant: PlanVariant,
    epoch: PlanEpoch,
    scope: PlanScope,
    snapshot: Option<ExecutionSnapshot>,
}

impl ExecutionPlan {
    /// A model-scoped plan: the part that does not depend on shape class or request.
    #[must_use]
    pub const fn model_scoped(variant: PlanVariant, epoch: PlanEpoch) -> Self {
        Self {
            variant,
            epoch,
            scope: PlanScope::Model,
            snapshot: None,
        }
    }

    /// A shape-class-scoped plan.
    #[must_use]
    pub const fn shape_class_scoped(variant: PlanVariant, epoch: PlanEpoch) -> Self {
        Self {
            variant,
            epoch,
            scope: PlanScope::ShapeClass,
            snapshot: None,
        }
    }

    /// A request-scoped plan, which is the only scope that carries a snapshot.
    ///
    /// The snapshot is a constructor argument rather than a field somebody sets afterwards, so the
    /// scope and the presence of per-request data cannot disagree: there is no way to build a
    /// model-scoped plan holding a residency, and no way to build a request-scoped one without.
    #[must_use]
    pub const fn request_scoped(
        variant: PlanVariant,
        epoch: PlanEpoch,
        snapshot: ExecutionSnapshot,
    ) -> Self {
        Self {
            variant,
            epoch,
            scope: PlanScope::Request,
            snapshot: Some(snapshot),
        }
    }

    #[must_use]
    pub const fn scope(&self) -> PlanScope {
        self.scope
    }

    /// The per-request snapshot, present exactly for a request-scoped plan.
    #[must_use]
    pub const fn snapshot(&self) -> Option<&ExecutionSnapshot> {
        self.snapshot.as_ref()
    }

    /// The semantic fingerprint. Reading it is not running the plan, so it needs no epoch.
    #[must_use]
    pub const fn fingerprint(&self) -> &StatefulVariantFingerprint {
        self.variant.fingerprint()
    }

    #[must_use]
    pub const fn numerical_fingerprint(&self) -> &ContentHash {
        self.variant.numerical_fingerprint()
    }

    #[must_use]
    pub const fn source_graph_hash(&self) -> &ContentHash {
        self.variant.source_graph_hash()
    }

    /// The element type the shape class is specialized for. It is read off the plan so that the
    /// shape-class cache key can be derived rather than taken from whoever is filing the plan.
    #[must_use]
    pub const fn element_type(&self) -> &ElementType {
        self.variant.element_type()
    }

    /// The shape-class half of the cache key.
    #[must_use]
    pub fn shape_class_key(&self) -> ShapeClassCacheKey {
        self.variant.shape_class_key()
    }

    /// The batch-class half of the cache key.
    #[must_use]
    pub fn batch_class_key(&self) -> ShapeClassCacheKey {
        self.variant.batch_class_key()
    }

    /// The identity of the variant this plan runs.
    pub fn variant_identity(&self) -> PlanResult<ContentHash> {
        self.variant.identity()
    }

    /// The variant, for an executor that has named the published epoch.
    ///
    /// A plan whose epoch is not the published one is refused. That is invariant 26's second half:
    /// the epoch is not a label the plan carries, it is the thing the executor checks it against.
    ///
    /// There is deliberately **no** `epoch()` accessor. With one, `plan.executable(plan.epoch())`
    /// succeeds without anybody knowing what is published, and the check answers a question with
    /// itself. The published epoch has to come from whatever publishes it, which is TF-P02-017.
    pub fn executable(&self, published: PlanEpoch) -> PlanResult<&PlanVariant> {
        if self.epoch == published {
            Ok(&self.variant)
        } else {
            Err(PlanRefusal::PlanEpochNotPublished {
                published: published.get(),
                plan: self.epoch.get(),
            })
        }
    }
}

/// Assembles a plan variant.
///
/// Its whole contribution over calling [`PlanVariant::new`] is the state map: constraints go in one
/// at a time, a duplicate slot is a refusal rather than a silent replacement, and there is no method
/// that takes an [`ExactStateRequirement`](crate::constraint::ExactStateRequirement) — invariant 77
/// as a missing function rather than a check.
#[derive(Clone, Debug)]
pub struct PlanBuilder {
    constraints: BTreeMap<StateSlot, StateRepresentationConstraint>,
}

impl PlanBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            constraints: BTreeMap::new(),
        }
    }

    /// Declares the stable constraint for one slot, refusing a second declaration for it.
    pub fn with_state_constraint(
        mut self,
        constraint: StateRepresentationConstraint,
    ) -> PlanResult<Self> {
        let slot = constraint.slot();
        if self.constraints.insert(slot, constraint).is_some() {
            return Err(PlanRefusal::DuplicateStateSlot { slot });
        }
        Ok(self)
    }

    /// Builds the variant from a draft and the lineage the compilation ran along.
    pub fn build(
        self,
        draft: PlanVariantDraft,
        lineage: &NumericalLineage,
    ) -> PlanResult<PlanVariant> {
        PlanVariant::new(draft, lineage, self.constraints)
    }
}

impl Default for PlanBuilder {
    fn default() -> Self {
        Self::new()
    }
}
