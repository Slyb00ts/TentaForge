// =============================================================================
// File: error.rs
// Description: Every way an adapter is refused: outside the signed DAG, busy, absent, or grouped
//              into a batch no kernel said it could execute.
// =============================================================================

use std::fmt;
use tenta_model_runtime::ModelRuntimeRefusal;

pub type AdapterResult<T> = Result<T, AdapterRefusal>;

/// Where an adapter's residency is in its lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AdapterResidencyState {
    /// Loaded, leasable, in use.
    Resident,
    /// Unload has been asked for. Existing leases keep working; new ones are refused; the bytes go
    /// when the last lease is released.
    Draining,
}

impl AdapterResidencyState {
    pub const ALL: &'static [Self] = &[Self::Resident, Self::Draining];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Draining => "draining",
        }
    }

    /// Whether a new lease may be taken.
    #[must_use]
    pub const fn admits_new_leases(self) -> bool {
        matches!(self, Self::Resident)
    }
}

impl fmt::Display for AdapterResidencyState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Everything this crate refuses.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum AdapterRefusal {
    /// A refusal from the bundle layer, carried rather than flattened.
    Bundle(Box<ModelRuntimeRefusal>),

    /// The adapter is not a component of the verified bundle at all.
    NotInSignedBundle { component: String },
    /// The adapter is a component of the bundle but does not hold the adapter role.
    NotAnAdapterComponent { component: String },
    /// The bundle's signed DAG has no `AdaptsWeights` edge from the target to this component, so
    /// nothing in the signature says this adapter modifies this model.
    NotAdaptingTheTarget { component: String },
    /// The weights offered are not the weights the signed component names.
    WeightsDoNotMatchSignature { component: String },

    /// Two adapters in one composition under one component identity.
    DuplicateInComposition { component: String },
    /// A composition with nothing in it. An empty composition is the absence of a composition, and
    /// giving it a fingerprint would make "no adapters" collide with a real one.
    EmptyComposition,
    /// A scaling a rank of zero, or an alpha that is not a finite number.
    MalformedScaling { rank: u32 },

    /// The adapter is not loaded.
    NotResident { component: String },
    /// The adapter is loaded and draining, so no new lease may be taken.
    Draining { component: String },
    /// A second load under one component identity.
    AlreadyResident { component: String },
    /// A lease presented to a cache that does not hold it, or presented twice.
    UnknownLease { lease: u64 },
    /// The payload's lock was poisoned by a panicking thread, so what is in it is unknown.
    PayloadPoisoned,

    /// A batch mixing adapter sets, offered to a kernel that declared neither grouped nor fused
    /// execution. This is a refusal to group, not a silent split of the batch.
    GroupedExecutionNotDeclared { distinct: usize },
}

impl From<ModelRuntimeRefusal> for AdapterRefusal {
    fn from(refusal: ModelRuntimeRefusal) -> Self {
        Self::Bundle(Box::new(refusal))
    }
}

impl fmt::Display for AdapterRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for AdapterRefusal {}
