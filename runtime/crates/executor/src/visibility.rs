// =============================================================================
// File: visibility.rs
// Description: The memory visibility model a backend declares, and the fences the executor is
//              then allowed to insert. The executor inserts what was declared and nothing else.
// Example: MemoryVisibilityModel::declare(requirements)?
// =============================================================================

use crate::error::{ExecutorRefusal, ExecutorResult, VariantSubject};
use crate::site::EdgeClass;
use std::collections::BTreeMap;
use std::fmt;

/// One fence a backend can require.
///
/// The list is the closed set this contract knows. No `Default` and no `None` variant: "no fence
/// is needed here" is an empty requirement, which a model states, not a fence kind that does
/// nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum FenceKind {
    /// Writes before it are visible to the agent that acquires after it, within the device.
    Release,
    /// Reads after it see writes released before it, within the device.
    Acquire,
    /// The same, at a scope that includes agents outside the device.
    SystemScopeRelease,
    /// The same, at a scope that includes agents outside the device.
    SystemScopeAcquire,
    /// Dirty lines are pushed to the point of coherence.
    CacheWriteback,
    /// Stale lines are dropped so a later read does not answer from them.
    CacheInvalidate,
}

impl FenceKind {
    /// Every fence kind, so a table over them can be checked for completeness.
    pub const ALL: [Self; 6] = [
        Self::Release,
        Self::Acquire,
        Self::SystemScopeRelease,
        Self::SystemScopeAcquire,
        Self::CacheWriteback,
        Self::CacheInvalidate,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Release => "release",
            Self::Acquire => "acquire",
            Self::SystemScopeRelease => "system-release",
            Self::SystemScopeAcquire => "system-acquire",
            Self::CacheWriteback => "cache-writeback",
            Self::CacheInvalidate => "cache-invalidate",
        }
    }

    /// Reads a fence kind out of text, refusing one this build does not know.
    pub fn parse(text: &str) -> ExecutorResult<Self> {
        match text {
            "release" => Ok(Self::Release),
            "acquire" => Ok(Self::Acquire),
            "system-release" => Ok(Self::SystemScopeRelease),
            "system-acquire" => Ok(Self::SystemScopeAcquire),
            "cache-writeback" => Ok(Self::CacheWriteback),
            "cache-invalidate" => Ok(Self::CacheInvalidate),
            _ => Err(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::FenceKind,
            }),
        }
    }
}

impl fmt::Display for FenceKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which end of an edge a fence belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum FenceSide {
    /// On the site whose work the dependent work waits for.
    Produce,
    /// On the site where the dependent work runs.
    Consume,
}

impl FenceSide {
    pub const ALL: [Self; 2] = [Self::Produce, Self::Consume];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Produce => "produce",
            Self::Consume => "consume",
        }
    }

    pub fn parse(text: &str) -> ExecutorResult<Self> {
        match text {
            "produce" => Ok(Self::Produce),
            "consume" => Ok(Self::Consume),
            _ => Err(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::FenceSide,
            }),
        }
    }
}

impl fmt::Display for FenceSide {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What one edge class costs in fences, on each side of it.
///
/// Both lists may be empty, and an empty list is a statement: this backend needs nothing here.
/// That is different from a class the model does not mention at all, which is refused.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct FenceRequirement {
    produce: Vec<FenceKind>,
    consume: Vec<FenceKind>,
}

impl FenceRequirement {
    /// Declares the two sides, refusing a repeated fence on either.
    ///
    /// A repeat would make "the executor emitted exactly what was declared" unfalsifiable: any
    /// duplicate emission could be blamed on the declaration.
    pub fn new(produce: Vec<FenceKind>, consume: Vec<FenceKind>) -> ExecutorResult<Self> {
        for side in [&produce, &consume] {
            let mut seen = Vec::new();
            for fence in side {
                if seen.contains(fence) {
                    return Err(ExecutorRefusal::UnknownVariant {
                        subject: VariantSubject::FenceKind,
                    });
                }
                seen.push(*fence);
            }
        }
        Ok(Self { produce, consume })
    }

    /// Nothing is required on either side.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn produce(&self) -> &[FenceKind] {
        &self.produce
    }

    #[must_use]
    pub fn consume(&self) -> &[FenceKind] {
        &self.consume
    }
}

/// What a backend says about when a write becomes visible, expressed as the fences it needs.
///
/// The map is total over [`EdgeClass::ALL`] by construction. That is the whole point of the type:
/// the executor never assumes a fence and never assumes the absence of one, so a class the backend
/// forgot cannot silently become "no fence needed".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryVisibilityModel {
    requirements: BTreeMap<EdgeClass, FenceRequirement>,
}

impl MemoryVisibilityModel {
    /// Takes a declaration, refusing one that leaves an edge class unstated.
    pub fn declare(requirements: BTreeMap<EdgeClass, FenceRequirement>) -> ExecutorResult<Self> {
        for edge in EdgeClass::ALL {
            if !requirements.contains_key(&edge) {
                return Err(ExecutorRefusal::VisibilityModelIncomplete { edge });
            }
        }
        Ok(Self { requirements })
    }

    /// A backend that needs no fence anywhere, stated for every class rather than left out.
    #[must_use]
    pub fn coherent() -> Self {
        let mut requirements = BTreeMap::new();
        for edge in EdgeClass::ALL {
            requirements.insert(edge, FenceRequirement::none());
        }
        Self { requirements }
    }

    /// What this model requires on an edge of that class.
    ///
    /// Total by construction, and still a `Result`: the alternative is an `unwrap` on a map, and a
    /// crate that unwraps "because the constructor checked" is one edit away from a panic.
    pub fn requirement(&self, edge: EdgeClass) -> ExecutorResult<&FenceRequirement> {
        self.requirements
            .get(&edge)
            .ok_or(ExecutorRefusal::VisibilityModelIncomplete { edge })
    }
}
