// =============================================================================
// File: grouping.rs
// Description: The five dimensions two requests must agree on before they may share one batch, each
//              with its own refusal.
// Example: left.compatible_with(&right)?
// =============================================================================

//! Chapter 23: *grouping is allowed only for compatible model versions, types, adapters, state
//! semantics and numerical plan.*
//!
//! Five dimensions, five refusals. A predicate that answered `false` would be a scheduler that knew
//! two requests could not be batched and could not say why — and chapter 32 requires the opposite:
//! the scheduler reports which condition constrained the decision.
//!
//! The key is assembled from a draft with named fields rather than from five positional arguments.
//! Three of the five are content hashes, and three positional hashes is a call site where two can
//! be swapped in silence. On top of that, every hash comparison goes through
//! [`ContentHash::try_equals`], so two identities taken under different schemas are a refusal
//! rather than an inequality that reads as "different model" — the same protection
//! `tenta_plan::PlanChange::variant` uses, for the same reason.

use crate::error::{SchedulerRefusal, SchedulerResult};
use std::fmt;
use tenta_core_types::{ContentHash, CoreError};
use tenta_device::state::StateEncodingPhase;
use tenta_quant::ElementType;
use tenta_state::{StateKind, StateLayout};

/// Which of the five dimensions a refusal is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GroupingDimension {
    ModelVersion,
    Types,
    Adapters,
    StateSemantics,
    NumericalPlan,
}

impl GroupingDimension {
    pub const ALL: &'static [Self] = &[
        Self::ModelVersion,
        Self::Types,
        Self::Adapters,
        Self::StateSemantics,
        Self::NumericalPlan,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ModelVersion => "model-version",
            Self::Types => "types",
            Self::Adapters => "adapters",
            Self::StateSemantics => "state-semantics",
            Self::NumericalPlan => "numerical-plan",
        }
    }
}

impl fmt::Display for GroupingDimension {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Why two requests may not share a batch.
///
/// One variant per dimension, each carrying what disagreed. A shared "incompatible" variant would
/// make the five dimensions indistinguishable at the point a report is written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GroupingIncompatibility {
    /// Two pinned model versions.
    ModelVersion {
        left: ContentHash,
        right: ContentHash,
    },
    /// Two element types. Batching a `bf16` plan with an `fp8` one is one kernel reading the wrong
    /// bytes, not a slower batch.
    Types {
        left: Box<ElementType>,
        right: Box<ElementType>,
    },
    /// Two adapter sets.
    Adapters {
        left: ContentHash,
        right: ContentHash,
    },
    /// Two state semantics: the kind of state, the phase it is in, or the layout it is in.
    StateSemantics {
        left: StateSemanticsKey,
        right: StateSemanticsKey,
    },
    /// Two numerical plans. Two requests whose numerics differ produce two answers to one prompt,
    /// which is the defect a shared batch would hide behind a shared kernel.
    NumericalPlan {
        left: ContentHash,
        right: ContentHash,
    },
}

impl GroupingIncompatibility {
    /// Which dimension disagreed. Exhaustive, no wildcard.
    #[must_use]
    pub const fn dimension(&self) -> GroupingDimension {
        match self {
            Self::ModelVersion { .. } => GroupingDimension::ModelVersion,
            Self::Types { .. } => GroupingDimension::Types,
            Self::Adapters { .. } => GroupingDimension::Adapters,
            Self::StateSemantics { .. } => GroupingDimension::StateSemantics,
            Self::NumericalPlan { .. } => GroupingDimension::NumericalPlan,
        }
    }
}

impl fmt::Display for GroupingIncompatibility {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} differs", self.dimension())
    }
}

/// What a batch has to agree about the state its members hold.
///
/// The kind, the phase and the layout, because two of the three being equal is not agreement: a
/// kernel that appends to an in-use paged key/value cache cannot append to an at-rest blocked one
/// of the same kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateSemanticsKey {
    kind: StateKind,
    phase: StateEncodingPhase,
    layout: StateLayout,
}

impl StateSemanticsKey {
    #[must_use]
    pub const fn of(kind: StateKind, phase: StateEncodingPhase, layout: StateLayout) -> Self {
        Self {
            kind,
            phase,
            layout,
        }
    }

    #[must_use]
    pub const fn kind(self) -> StateKind {
        self.kind
    }

    #[must_use]
    pub const fn phase(self) -> StateEncodingPhase {
        self.phase
    }

    #[must_use]
    pub const fn layout(self) -> StateLayout {
        self.layout
    }
}

impl fmt::Display for StateSemanticsKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            // The phase is `tenta-device`'s and is `#[non_exhaustive]` with no `Display`, so it is
            // written through `Debug` — the same way `StateEncodingNode` writes it.
            "{}/{:?}/{}",
            self.kind.as_str(),
            self.phase,
            self.layout
        )
    }
}

/// Everything a caller supplies to build a grouping key.
///
/// A struct rather than five positional arguments, three of which are content hashes.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupingKeyDraft {
    /// The model version the request was pinned to.
    pub model_version: ContentHash,
    /// The element type the plan is specialized for.
    pub element_type: ElementType,
    /// The identity of the adapter set. Adapter identity is not this card's; the digest is carried
    /// and compared, never interpreted.
    pub adapter_set: ContentHash,
    pub state_semantics: StateSemanticsKey,
    /// The plan's numerical fingerprint, as `tenta_plan::PlanVariant::numerical_fingerprint`
    /// produces it.
    pub numerical_plan: ContentHash,
}

/// What two requests must agree on before one batch may hold both.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupingKey {
    model_version: ContentHash,
    element_type: ElementType,
    adapter_set: ContentHash,
    state_semantics: StateSemanticsKey,
    numerical_plan: ContentHash,
}

impl GroupingKey {
    #[must_use]
    pub fn assembled(draft: GroupingKeyDraft) -> Self {
        Self {
            model_version: draft.model_version,
            element_type: draft.element_type,
            adapter_set: draft.adapter_set,
            state_semantics: draft.state_semantics,
            numerical_plan: draft.numerical_plan,
        }
    }

    #[must_use]
    pub const fn model_version(&self) -> &ContentHash {
        &self.model_version
    }

    #[must_use]
    pub const fn element_type(&self) -> &ElementType {
        &self.element_type
    }

    #[must_use]
    pub const fn adapter_set(&self) -> &ContentHash {
        &self.adapter_set
    }

    #[must_use]
    pub const fn state_semantics(&self) -> StateSemanticsKey {
        self.state_semantics
    }

    #[must_use]
    pub const fn numerical_plan(&self) -> &ContentHash {
        &self.numerical_plan
    }

    /// Whether these two may share one batch.
    ///
    /// The dimensions are checked in chapter 23's order, so the refusal a caller gets is the first
    /// disagreement the chapter lists rather than the first one a map iteration reached.
    pub fn compatible_with(&self, other: &Self) -> SchedulerResult<()> {
        if !Self::same_hash(&self.model_version, &other.model_version, "model_version")? {
            return Err(SchedulerRefusal::GroupingIncompatible {
                incompatibility: Box::new(GroupingIncompatibility::ModelVersion {
                    left: self.model_version.clone(),
                    right: other.model_version.clone(),
                }),
            });
        }
        if self.element_type != other.element_type {
            return Err(SchedulerRefusal::GroupingIncompatible {
                incompatibility: Box::new(GroupingIncompatibility::Types {
                    left: Box::new(self.element_type.clone()),
                    right: Box::new(other.element_type.clone()),
                }),
            });
        }
        if !Self::same_hash(&self.adapter_set, &other.adapter_set, "adapter_set")? {
            return Err(SchedulerRefusal::GroupingIncompatible {
                incompatibility: Box::new(GroupingIncompatibility::Adapters {
                    left: self.adapter_set.clone(),
                    right: other.adapter_set.clone(),
                }),
            });
        }
        if self.state_semantics != other.state_semantics {
            return Err(SchedulerRefusal::GroupingIncompatible {
                incompatibility: Box::new(GroupingIncompatibility::StateSemantics {
                    left: self.state_semantics,
                    right: other.state_semantics,
                }),
            });
        }
        if !Self::same_hash(
            &self.numerical_plan,
            &other.numerical_plan,
            "numerical_plan",
        )? {
            return Err(SchedulerRefusal::GroupingIncompatible {
                incompatibility: Box::new(GroupingIncompatibility::NumericalPlan {
                    left: self.numerical_plan.clone(),
                    right: other.numerical_plan.clone(),
                }),
            });
        }
        Ok(())
    }

    /// Compares two hashes, turning a domain mismatch into a refusal that names the field.
    ///
    /// Inequality across domains is not evidence about the content, so it must not be read as
    /// "different model": a hash of the adapter set where the model version belongs is a mistake
    /// at the call site, and it says so.
    fn same_hash(
        left: &ContentHash,
        right: &ContentHash,
        field: &'static str,
    ) -> SchedulerResult<bool> {
        match left.try_equals(right) {
            Ok(equal) => Ok(equal),
            Err(CoreError::HashDomainMismatch { .. }) => {
                Err(SchedulerRefusal::GroupingKeyDomainMismatch { field })
            }
            Err(error) => Err(SchedulerRefusal::Core(error)),
        }
    }
}
