// =============================================================================
// File: support.rs
// Description: The three-valued answer a kernel gives about a context, with the reason carried as
//              data rather than as a boolean.
// Example: SupportResult::Unsupported(UnsupportedContext::new(KeyField::Layouts, reason))
// =============================================================================

//! Invariant 9: lack of support is explicit, local, and handleable by a planner. A planner that
//! receives `false` can only give up; a planner that receives "the layout is wrong, here is what
//! would have to change and what that would cost" can insert the transform, choose another
//! placement, or refuse for a reason it can print.
//!
//! There are three answers and no fourth. `Supported` means the kernel runs on the context as it
//! stands. `SupportedWithTransform` means it runs once something named has been done to the
//! context, and it carries the cost of doing it so the region cost model can price the choice.
//! `Unsupported` names the field and the reason.

use crate::cost::KernelCostEstimate;
use crate::key::KeyField;
use std::fmt;

/// What would have to change for a kernel that answers `SupportedWithTransform` to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum TransformKind {
    /// The value has to be rewritten into another physical layout.
    LayoutRewrite,
    /// An operand has to be converted to another element type.
    ElementConversion,
    /// A state slot has to be transcoded into the phase or encoding the kernel reads.
    ///
    /// Invariant 57 forbids the *implicit* form: a kernel may not read `AtRest` as `InUse`. Saying
    /// so here is what makes the transcode explicit, planned and paid for.
    StateTranscode,
    /// The operands have to be materialised contiguously first.
    Materialization,
}

impl TransformKind {
    pub const ALL: [Self; 4] = [
        Self::LayoutRewrite,
        Self::ElementConversion,
        Self::StateTranscode,
        Self::Materialization,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LayoutRewrite => "layout-rewrite",
            Self::ElementConversion => "element-conversion",
            Self::StateTranscode => "state-transcode",
            Self::Materialization => "materialization",
        }
    }
}

impl fmt::Display for TransformKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A transform a kernel needs, and what it costs.
///
/// The cost is mandatory. A transform quoted without one is a change a cost model cannot see, and
/// a selection that cannot see it is the per-operator choice chapter 10 forbids wearing a hat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequiredTransform {
    kind: TransformKind,
    cost: KernelCostEstimate,
}

impl RequiredTransform {
    #[must_use]
    pub const fn new(kind: TransformKind, cost: KernelCostEstimate) -> Self {
        Self { kind, cost }
    }

    #[must_use]
    pub const fn kind(&self) -> TransformKind {
        self.kind
    }

    #[must_use]
    pub const fn cost(&self) -> &KernelCostEstimate {
        &self.cost
    }
}

/// Why a kernel cannot run on a context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum UnsupportReason {
    /// The context's value is one this kernel does not implement, and no transform reaches it.
    OutsideImplementedSet,
    /// The device did not declare something the kernel needs for this field.
    CapabilityNotDeclared,
    /// A limit of the device — workgroup size, shared memory, queue depth — is below what the
    /// kernel needs for this context.
    ExceedsDeviceLimit,
    /// A transform would reach it and this kernel's numeric contract forbids the transform.
    TransformForbiddenByContract,
}

impl UnsupportReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OutsideImplementedSet => "outside-implemented-set",
            Self::CapabilityNotDeclared => "capability-not-declared",
            Self::ExceedsDeviceLimit => "exceeds-device-limit",
            Self::TransformForbiddenByContract => "transform-forbidden-by-contract",
        }
    }
}

impl fmt::Display for UnsupportReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A kernel's refusal of a context: which field, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UnsupportedContext {
    field: KeyField,
    reason: UnsupportReason,
}

impl UnsupportedContext {
    #[must_use]
    pub const fn new(field: KeyField, reason: UnsupportReason) -> Self {
        Self { field, reason }
    }

    #[must_use]
    pub const fn field(&self) -> KeyField {
        self.field
    }

    #[must_use]
    pub const fn reason(&self) -> UnsupportReason {
        self.reason
    }
}

impl fmt::Display for UnsupportedContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.field, self.reason)
    }
}

/// The three-valued answer.
///
/// No `Default`: a kernel that was never asked must not read as one that said yes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SupportResult {
    /// Runs on the context as it stands.
    Supported,
    /// Runs once the named transform has been applied, at the cost the transform carries.
    SupportedWithTransform(RequiredTransform),
    /// Does not run, and here is which field and why.
    Unsupported(UnsupportedContext),
}

impl SupportResult {
    /// Whether the answer is yes at all — with or without a transform.
    ///
    /// Deliberately *not* named `is_supported`: the two yeses are not interchangeable and a caller
    /// that wants to know which one has to match. This is for the places that only need to know
    /// whether to keep looking.
    #[must_use]
    pub const fn admits(&self) -> bool {
        match self {
            Self::Supported | Self::SupportedWithTransform(_) => true,
            Self::Unsupported(_) => false,
        }
    }

    /// The transform this answer requires, if it requires one.
    #[must_use]
    pub const fn transform(&self) -> Option<&RequiredTransform> {
        match self {
            Self::SupportedWithTransform(transform) => Some(transform),
            Self::Supported | Self::Unsupported(_) => None,
        }
    }

    /// The reason, if the answer is no.
    #[must_use]
    pub const fn refusal(&self) -> Option<UnsupportedContext> {
        match self {
            Self::Unsupported(context) => Some(*context),
            Self::Supported | Self::SupportedWithTransform(_) => None,
        }
    }
}
