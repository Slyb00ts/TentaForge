// =============================================================================
// File: change.rs
// Description: Every way a running plan can change, what each one costs in counters, and the ledger
//              that refuses to advance from a stale observation.
// Example: ledger.advance(observed, &change)?
// =============================================================================

//! Chapter 22 states the rule twice, once as a bullet list and once as invariant 26, and both times
//! it is a *partition*: a change of shape class, variant, placement, partitioning or transfer
//! topology publishes a new [`PlanEpoch`]; a change of batch composition advances only the
//! [`BindingGeneration`]; and an exact replica or tier relocation inside an unchanged constraint
//! advances neither.
//!
//! The card asks for two consequences. The architecture names three, and the third is not a
//! rounding error: classifying an exact relocation as a binding change would force a rebind on every
//! writeback, which is precisely what invariant 77 exists to prevent. So there are three, the third
//! is spelled out, and the decision is recorded in the evidence rather than hidden in a match arm.
//!
//! Every variant's payload is a newtype with private fields. Enum struct-variant fields are public
//! in Rust, so `PlanChange::Placement { from, to }` written as a literal would bypass every check
//! the constructors make — including the one that refuses a change that changes nothing, and the one
//! that refuses two content hashes from different domains. A payload nobody outside this module can
//! build is what makes the constructors the only door.
//!
//! The classification is a `match` with no wildcard arm over a closed enum, and a test walks
//! [`PlanChangeKind::ALL`] and reads this file's source to check that the two lists are the same
//! list. Adding a variant without classifying it does not compile; adding one without listing its
//! kind fails that test.

use crate::error::{ConstraintDefect, CounterSubject, PlanRefusal, PlanResult};
use crate::plan::ExecutionPlan;
use crate::snapshot::StateResidency;
use crate::variant::{BatchComposition, PartitioningPlan, PlacementPlan, TransferTopology};
use std::fmt;
use tenta_core_types::{BindingGeneration, ContentHash, PlanEpoch};
use tenta_ir::StateSlot;
use tenta_tensor::ShapeClassCacheKey;

macro_rules! change_kinds {
    ($($name:ident => $text:literal),+ $(,)?) => {
        /// The kind of a change, without its payload.
        ///
        /// Its only reason to exist is the completeness test: a set of kinds is comparable to the
        /// set of variants, and a payload is not.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum PlanChangeKind {
            $($name,)+
        }

        impl PlanChangeKind {
            /// Every kind of change. The completeness test walks this.
            pub const ALL: &'static [Self] = &[$(Self::$name,)+];

            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$name => $text,)+
                }
            }
        }
    };
}

change_kinds! {
    ShapeClass => "shape-class",
    Variant => "variant",
    Placement => "placement",
    Partitioning => "partitioning",
    TransferTopology => "transfer-topology",
    BatchComposition => "batch-composition",
    ExactStateRelocation => "exact-state-relocation",
}

impl fmt::Display for PlanChangeKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Generates a two-sided change payload whose fields are private.
macro_rules! sided_change {
    ($name:ident, $ty:ty, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Private fields and no public constructor: the only way to one is the matching
        /// constructor on [`PlanChange`], which refuses a change whose two sides are equal.
        #[derive(Clone, Debug, PartialEq)]
        pub struct $name {
            from: $ty,
            to: $ty,
        }

        impl $name {
            #[must_use]
            pub const fn from(&self) -> &$ty {
                &self.from
            }

            #[must_use]
            pub const fn to(&self) -> &$ty {
                &self.to
            }
        }
    };
}

sided_change!(
    ShapeClassChange,
    ShapeClassCacheKey,
    "A move from one shape class to another."
);
sided_change!(
    VariantChange,
    ContentHash,
    "A move from one plan variant to another, named by variant identity."
);
sided_change!(
    PlacementChange,
    PlacementPlan,
    "A move from one placement to another."
);
sided_change!(
    PartitioningChange,
    PartitioningPlan,
    "A move from one partitioning to another."
);
sided_change!(
    TransferTopologyChange,
    TransferTopology,
    "A move from one transfer topology to another."
);
sided_change!(
    BatchCompositionChange,
    BatchComposition,
    "A move from one batch composition to another, inside one variant."
);

/// An exact relocation of one state slot inside an unchanged constraint.
///
/// The fields are private and the only constructor takes the **plan** and the published epoch, not
/// a constraint. Taking a constraint from the caller would make "within an unchanged constraint" a
/// claim the caller makes about itself: the reviewer's probe passed an invented constraint and got
/// the cheap answer. The constraint now comes from the plan the relocation is a relocation *of*.
///
/// And "exact" is checked, not assumed. A relocation may change where the bytes are — the space, the
/// tier, the address, the generations. It may **not** change what they mean: the encoding profile,
/// the encoding phase and the layout class must be identical on both sides. Changing any of those is
/// a transcode, and invariant 69 says a transcode becomes visible only through a transition-only
/// maintenance commit with a new lineage — never as a relocation nobody counted.
#[derive(Clone, Debug, PartialEq)]
pub struct ExactStateRelocation {
    slot: StateSlot,
    from: StateResidency,
    to: StateResidency,
}

impl ExactStateRelocation {
    /// Builds a relocation, refusing one that leaves the plan's constraint, changes what the bytes
    /// mean, or moves nothing.
    pub fn new(
        plan: &ExecutionPlan,
        published: PlanEpoch,
        from: StateResidency,
        to: StateResidency,
    ) -> PlanResult<Self> {
        if from.slot() != to.slot() {
            return Err(PlanRefusal::ConstraintViolated {
                slot: from.slot(),
                defect: ConstraintDefect::SlotMismatch,
            });
        }
        let slot = from.slot();
        let constraint = plan.executable(published)?.state_constraint(slot)?;
        constraint.admits(&from)?;
        constraint.admits(&to)?;

        let violated = |defect| PlanRefusal::ConstraintViolated { slot, defect };
        if from.profile() != to.profile() {
            return Err(violated(ConstraintDefect::EncodingProfileChanged));
        }
        if from.phase() != to.phase() {
            return Err(violated(ConstraintDefect::PhaseChanged));
        }
        if from.layout().class != to.layout().class {
            return Err(violated(ConstraintDefect::LayoutClassChanged));
        }
        if from == to {
            return Err(PlanRefusal::ChangeIsNotAChange {
                kind: PlanChangeKind::ExactStateRelocation,
            });
        }
        Ok(Self { slot, from, to })
    }

    #[must_use]
    pub const fn slot(&self) -> StateSlot {
        self.slot
    }

    #[must_use]
    pub const fn from(&self) -> &StateResidency {
        &self.from
    }

    #[must_use]
    pub const fn to(&self) -> &StateResidency {
        &self.to
    }
}

/// Every way a running plan can change.
///
/// Deliberately **not** `#[non_exhaustive]`. A downstream wildcard arm is exactly how a new kind of
/// change acquires the cheaper consequence by default, and the cheaper consequence is the one that
/// skips the rebind.
///
/// Every payload is a newtype this module alone can build, so every constructor's check is
/// mandatory rather than optional.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanChange {
    ShapeClass(Box<ShapeClassChange>),
    Variant(Box<VariantChange>),
    Placement(Box<PlacementChange>),
    Partitioning(Box<PartitioningChange>),
    TransferTopology(Box<TransferTopologyChange>),
    BatchComposition(Box<BatchCompositionChange>),
    ExactStateRelocation(Box<ExactStateRelocation>),
}

impl PlanChange {
    pub fn shape_class(from: ShapeClassCacheKey, to: ShapeClassCacheKey) -> PlanResult<Self> {
        Self::refuse_unchanged(PlanChangeKind::ShapeClass, from == to)?;
        Ok(Self::ShapeClass(Box::new(ShapeClassChange { from, to })))
    }

    /// A change of variant, taking both identities.
    ///
    /// The two hashes are compared with [`ContentHash::try_equals`], so two identities taken under
    /// different schemas are a refusal rather than an inequality that reads as "different variant".
    pub fn variant(from: ContentHash, to: ContentHash) -> PlanResult<Self> {
        let same = from.try_equals(&to)?;
        Self::refuse_unchanged(PlanChangeKind::Variant, same)?;
        Ok(Self::Variant(Box::new(VariantChange { from, to })))
    }

    pub fn placement(from: PlacementPlan, to: PlacementPlan) -> PlanResult<Self> {
        Self::refuse_unchanged(PlanChangeKind::Placement, from == to)?;
        Ok(Self::Placement(Box::new(PlacementChange { from, to })))
    }

    pub fn partitioning(from: PartitioningPlan, to: PartitioningPlan) -> PlanResult<Self> {
        Self::refuse_unchanged(PlanChangeKind::Partitioning, from == to)?;
        Ok(Self::Partitioning(Box::new(PartitioningChange {
            from,
            to,
        })))
    }

    pub fn transfer_topology(from: TransferTopology, to: TransferTopology) -> PlanResult<Self> {
        Self::refuse_unchanged(PlanChangeKind::TransferTopology, from == to)?;
        Ok(Self::TransferTopology(Box::new(TransferTopologyChange {
            from,
            to,
        })))
    }

    pub fn batch_composition(from: BatchComposition, to: BatchComposition) -> PlanResult<Self> {
        Self::refuse_unchanged(PlanChangeKind::BatchComposition, from == to)?;
        Ok(Self::BatchComposition(Box::new(BatchCompositionChange {
            from,
            to,
        })))
    }

    #[must_use]
    pub fn exact_state_relocation(relocation: ExactStateRelocation) -> Self {
        Self::ExactStateRelocation(Box::new(relocation))
    }

    fn refuse_unchanged(kind: PlanChangeKind, unchanged: bool) -> PlanResult<()> {
        if unchanged {
            return Err(PlanRefusal::ChangeIsNotAChange { kind });
        }
        Ok(())
    }

    /// The kind of this change.
    ///
    /// Exhaustive, no wildcard. If a variant is added and this is not extended, the crate does not
    /// compile.
    #[must_use]
    pub const fn kind(&self) -> PlanChangeKind {
        match self {
            Self::ShapeClass(_) => PlanChangeKind::ShapeClass,
            Self::Variant(_) => PlanChangeKind::Variant,
            Self::Placement(_) => PlanChangeKind::Placement,
            Self::Partitioning(_) => PlanChangeKind::Partitioning,
            Self::TransferTopology(_) => PlanChangeKind::TransferTopology,
            Self::BatchComposition(_) => PlanChangeKind::BatchComposition,
            Self::ExactStateRelocation(_) => PlanChangeKind::ExactStateRelocation,
        }
    }
}

/// What a change costs in counters.
///
/// Three answers, not two, and the third is the one chapter 22 spells out for exact relocation.
/// There is no fourth and no default: a consequence nobody has decided is a compilation error at
/// [`classify`], not a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlanChangeConsequence {
    /// A new epoch, and with it a full rebind starting from the initial binding generation.
    PublishNewPlanEpoch,
    /// The binding generation advances and the epoch does not.
    AdvanceBindingGenerationOnly,
    /// Neither counter moves. Reserved for what invariant 77 calls an exact relocation inside an
    /// unchanged `StateRepresentationConstraint`: the resolver picks it per submit, and it is not a
    /// change of the plan or of the binding.
    AdvanceNeitherCounter,
}

/// The classification. Total over [`PlanChange`], with no wildcard arm.
#[must_use]
pub const fn classify(change: &PlanChange) -> PlanChangeConsequence {
    match change {
        PlanChange::ShapeClass(_)
        | PlanChange::Variant(_)
        | PlanChange::Placement(_)
        | PlanChange::Partitioning(_)
        | PlanChange::TransferTopology(_) => PlanChangeConsequence::PublishNewPlanEpoch,
        PlanChange::BatchComposition(_) => PlanChangeConsequence::AdvanceBindingGenerationOnly,
        PlanChange::ExactStateRelocation(_) => PlanChangeConsequence::AdvanceNeitherCounter,
    }
}

/// The pair of counters a running plan is identified by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlanCounters {
    epoch: PlanEpoch,
    generation: BindingGeneration,
}

impl PlanCounters {
    #[must_use]
    pub const fn new(epoch: PlanEpoch, generation: BindingGeneration) -> Self {
        Self { epoch, generation }
    }

    #[must_use]
    pub const fn initial() -> Self {
        Self {
            epoch: PlanEpoch::INITIAL,
            generation: BindingGeneration::INITIAL,
        }
    }

    #[must_use]
    pub const fn epoch(self) -> PlanEpoch {
        self.epoch
    }

    #[must_use]
    pub const fn generation(self) -> BindingGeneration {
        self.generation
    }
}

/// The counters of one running plan, advanced only from a current observation.
///
/// Deliberately **neither `Copy` nor `Clone`**. A compare-and-set anyone can fork is not one: two
/// writers holding two copies of one ledger both observe the same value, both advance, and both
/// believe they published — which is precisely the race the comparison exists to lose. There is one
/// ledger per running plan and it moves rather than being duplicated.
///
/// This is not the publication protocol: there is no `CommittedSafePoint` here, no drain and no
/// `BoundExecutableSlot`. Those are TF-P02-017's. What is here is the part that has to be true
/// before any of them.
#[derive(Debug, PartialEq, Eq)]
pub struct PlanCounterLedger {
    current: PlanCounters,
}

impl PlanCounterLedger {
    #[must_use]
    pub const fn new(current: PlanCounters) -> Self {
        Self { current }
    }

    #[must_use]
    pub const fn initial() -> Self {
        Self {
            current: PlanCounters::initial(),
        }
    }

    #[must_use]
    pub const fn observe(&self) -> PlanCounters {
        self.current
    }

    /// Advances the counters for one change, refusing a stale observation.
    ///
    /// A new epoch resets the binding generation to its initial value, which is chapter 22's
    /// sentence "publishes a new `PlanEpoch` and implies a full rebind with a new initial
    /// `BindingGeneration`" — not a rule a caller applies afterwards.
    pub fn advance(
        &mut self,
        observed: PlanCounters,
        change: &PlanChange,
    ) -> PlanResult<PlanCounters> {
        if observed.epoch != self.current.epoch {
            return Err(PlanRefusal::StaleObservation {
                subject: CounterSubject::PlanEpoch,
                observed: observed.epoch.get(),
                current: self.current.epoch.get(),
            });
        }
        if observed.generation != self.current.generation {
            return Err(PlanRefusal::StaleObservation {
                subject: CounterSubject::BindingGeneration,
                observed: observed.generation.get(),
                current: self.current.generation.get(),
            });
        }
        let next = match classify(change) {
            PlanChangeConsequence::PublishNewPlanEpoch => PlanCounters {
                epoch: self.current.epoch.successor()?,
                generation: BindingGeneration::INITIAL,
            },
            PlanChangeConsequence::AdvanceBindingGenerationOnly => PlanCounters {
                epoch: self.current.epoch,
                generation: self.current.generation.successor()?,
            },
            PlanChangeConsequence::AdvanceNeitherCounter => self.current,
        };
        self.current = next;
        Ok(next)
    }
}
