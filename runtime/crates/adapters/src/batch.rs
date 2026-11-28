// =============================================================================
// File: batch.rs
// Description: Whether one batch may carry different adapter sets, which depends on what the chosen
//              kernel declared and on nothing else.
// Example: admit_batch(&fingerprints, KernelAdapterExecution::Grouped)?
// =============================================================================

//! > A batch may contain different adapter sets, provided the chosen kernel declares support for
//! > grouped/fused execution.
//!
//! Two things this module is deliberately not. It is not the scheduler's decision about which
//! requests to batch — that is `TF-P02-020`'s, and this only answers the question it asks. And it is
//! not a fallback: a kernel that declared neither grouped nor fused execution gets a **refusal**,
//! not a batch quietly split into single-adapter pieces. Splitting silently would turn a kernel's
//! missing declaration into a performance mystery instead of an error.

use crate::adapter::AdapterFingerprint;
use crate::error::{AdapterRefusal, AdapterResult};
use std::collections::BTreeSet;
use std::fmt;

/// What a kernel says it can do with adapters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KernelAdapterExecution {
    /// One adapter set per launch. A batch that mixes sets cannot use this kernel.
    Single,
    /// Several adapter sets in one launch, applied per row.
    Grouped,
    /// The base matrix multiply and the adapter delta in one launch, several sets per launch.
    Fused,
}

impl KernelAdapterExecution {
    pub const ALL: &'static [Self] = &[Self::Single, Self::Grouped, Self::Fused];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Grouped => "grouped",
            Self::Fused => "fused",
        }
    }

    /// Whether one launch may carry more than one adapter set.
    #[must_use]
    pub const fn admits_mixed_sets(self) -> bool {
        matches!(self, Self::Grouped | Self::Fused)
    }
}

impl fmt::Display for KernelAdapterExecution {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How a batch's adapter sets map onto its rows.
///
/// `groups` is in the order the distinct sets first appear, and `row_group` gives each row its index
/// into it. That is what a grouped kernel needs, and it is derived here rather than being declared
/// by a caller who could get the two out of step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchAdapterGrouping {
    execution: KernelAdapterExecution,
    groups: Vec<AdapterFingerprint>,
    row_group: Vec<usize>,
}

impl BatchAdapterGrouping {
    #[must_use]
    pub const fn execution(&self) -> KernelAdapterExecution {
        self.execution
    }

    /// The distinct adapter sets, in first-appearance order.
    #[must_use]
    pub fn groups(&self) -> &[AdapterFingerprint] {
        &self.groups
    }

    /// For each row of the batch, which group it belongs to.
    #[must_use]
    pub fn row_group(&self) -> &[usize] {
        &self.row_group
    }

    /// How many rows the batch has.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.row_group.len()
    }
}

/// Whether this batch may run on this kernel, and how its rows group if it may.
///
/// An empty batch is admitted with no groups: there is nothing to mix, and refusing it would make
/// the caller special-case a batch that has not been filled yet.
pub fn admit_batch(
    rows: &[AdapterFingerprint],
    execution: KernelAdapterExecution,
) -> AdapterResult<BatchAdapterGrouping> {
    let distinct: BTreeSet<&AdapterFingerprint> = rows.iter().collect();
    if distinct.len() > 1 && !execution.admits_mixed_sets() {
        return Err(AdapterRefusal::GroupedExecutionNotDeclared {
            distinct: distinct.len(),
        });
    }
    let mut groups: Vec<AdapterFingerprint> = Vec::new();
    let mut row_group = Vec::with_capacity(rows.len());
    for fingerprint in rows {
        let index = match groups.iter().position(|group| group == fingerprint) {
            Some(index) => index,
            None => {
                groups.push(fingerprint.clone());
                groups.len() - 1
            }
        };
        row_group.push(index);
    }
    Ok(BatchAdapterGrouping {
        execution,
        groups,
        row_group,
    })
}
