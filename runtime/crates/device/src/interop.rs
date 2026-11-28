// =============================================================================
// File: interop.rs
// Description: What two paths can do with each other's memory, and what it costs when they cannot.
// Example: interop.transfer_route()  // host staging is a route, not a failure
// =============================================================================

use crate::identity::AdapterPathId;
use crate::naming::canonical_ref;

canonical_ref!(
    TransferRouteId,
    "A route a transfer takes when the two paths cannot share memory directly."
);

/// What one path can do with another path's allocations and fences.
///
/// Absence of `memory_import` or `peer_access` does **not** make a multi-vendor plan illegal. It
/// means the transfer goes through host staging, and the cost of that staging belongs in the cost
/// model of the region. Mixing vendors is a first-class function; interop is what is negotiated,
/// not whether the plan is allowed to exist.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InteropCapability {
    pub source: AdapterPathId,
    pub target: AdapterPathId,
    pub memory_import: bool,
    pub semaphore_import: bool,
    pub peer_access: bool,
    /// The staging route to use when the direct capabilities are absent. Its absence with no
    /// direct capability either is what makes a pair genuinely unusable together.
    pub staging_route: Option<TransferRouteId>,
}

impl InteropCapability {
    /// Two paths that share nothing but the host.
    #[must_use]
    pub const fn host_staged(
        source: AdapterPathId,
        target: AdapterPathId,
        staging_route: TransferRouteId,
    ) -> Self {
        Self {
            source,
            target,
            memory_import: false,
            semaphore_import: false,
            peer_access: false,
            staging_route: Some(staging_route),
        }
    }

    /// Whether a transfer between these paths can be planned at all.
    #[must_use]
    pub const fn is_transferable(&self) -> bool {
        self.memory_import || self.peer_access || self.staging_route.is_some()
    }

    /// Whether a transfer avoids the host.
    #[must_use]
    pub const fn is_direct(&self) -> bool {
        self.memory_import || self.peer_access
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::{AdapterInstanceId, AdapterPathKind};
    use tenta_core_types::PhysicalDeviceId;

    fn path(device: u64, kind: &str) -> AdapterPathId {
        AdapterPathId::new(
            PhysicalDeviceId::new(device).expect("nonzero"),
            AdapterPathKind::new(kind, 1).expect("canonical"),
            AdapterInstanceId::new(device).expect("nonzero"),
        )
    }

    #[test]
    fn missing_interop_means_staging_rather_than_an_illegal_plan() {
        let staged = InteropCapability::host_staged(
            path(1, "native-kfd"),
            path(2, "external-xrt"),
            TransferRouteId::new("host-staging", 1).expect("canonical"),
        );
        assert!(staged.is_transferable());
        assert!(!staged.is_direct());

        // With nothing at all — no import, no peer access, no route — the pair is not usable, and
        // that is a fact about the pair rather than about mixing vendors.
        let nothing = InteropCapability {
            staging_route: None,
            ..staged
        };
        assert!(!nothing.is_transferable());
    }
}
