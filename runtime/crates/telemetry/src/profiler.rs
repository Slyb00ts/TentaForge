// =============================================================================
// File: profiler.rs
// Description: The profiler levels of `ARCH-OBSERVABILITY` as disjoint scopes, each naming what it
//              observes, rather than as one scale of detail.
// Example: assert_eq!(ProfilerLevel::Kernel.subject(), ProfiledSubject::OneKernelLaunch);
// =============================================================================

use std::fmt;

/// What a profiler level observes.
///
/// A subject per level is what makes the levels disjoint: a kernel launch and a collective are not
/// two magnifications of the same thing, they are different things that happen to be timed by the
/// same profiler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ProfiledSubject {
    OneRequest,
    OneModelLayer,
    OneIrRegion,
    OneKernelLaunch,
    OneMemoryTransfer,
    OneCollectiveOperation,
    OneDevice,
}

impl ProfiledSubject {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OneRequest => "one-request",
            Self::OneModelLayer => "one-model-layer",
            Self::OneIrRegion => "one-ir-region",
            Self::OneKernelLaunch => "one-kernel-launch",
            Self::OneMemoryTransfer => "one-memory-transfer",
            Self::OneCollectiveOperation => "one-collective-operation",
            Self::OneDevice => "one-device",
        }
    }
}

impl fmt::Display for ProfiledSubject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A profiler level.
///
/// The type deliberately derives neither `PartialOrd` nor `Ord`. These are seven disjoint scopes,
/// not seven settings of a verbosity dial, and an ordering would invite exactly the reading the
/// architecture section does not have: that turning the profiler "up" from request to kernel is
/// the same measurement in more detail.
///
/// ```compile_fail
/// use tenta_telemetry::profiler::ProfilerLevel;
///
/// let finer = ProfilerLevel::Kernel > ProfilerLevel::Request;
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ProfilerLevel {
    Request,
    Layer,
    IrRegion,
    Kernel,
    Transfer,
    Collective,
    Device,
}

impl ProfilerLevel {
    pub const ALL: [Self; 7] = [
        Self::Request,
        Self::Layer,
        Self::IrRegion,
        Self::Kernel,
        Self::Transfer,
        Self::Collective,
        Self::Device,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Layer => "layer",
            Self::IrRegion => "ir-region",
            Self::Kernel => "kernel",
            Self::Transfer => "transfer",
            Self::Collective => "collective",
            Self::Device => "device",
        }
    }

    /// What this level observes. Distinct for every level, which is the disjointness.
    #[must_use]
    pub const fn subject(self) -> ProfiledSubject {
        match self {
            Self::Request => ProfiledSubject::OneRequest,
            Self::Layer => ProfiledSubject::OneModelLayer,
            Self::IrRegion => ProfiledSubject::OneIrRegion,
            Self::Kernel => ProfiledSubject::OneKernelLaunch,
            Self::Transfer => ProfiledSubject::OneMemoryTransfer,
            Self::Collective => ProfiledSubject::OneCollectiveOperation,
            Self::Device => ProfiledSubject::OneDevice,
        }
    }
}

impl fmt::Display for ProfilerLevel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}
