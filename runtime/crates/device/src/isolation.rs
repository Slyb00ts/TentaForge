// =============================================================================
// File: isolation.rs
// Description: The security half of an execution declaration: what one batch may contain, and what
//              a slot must guarantee before it may contain two tenants.
// Example: ExecutionIsolationCapabilities::single_context()
// =============================================================================

use crate::error::{DeviceError, DeviceResult, VariantSubject};
use std::fmt;

/// What may share one execution.
///
/// No `Default`: an adapter that did not state its isolation mode has not stated it, and defaulting
/// to either answer is wrong in a different way — `PerSlot` would grant a guarantee nobody made,
/// `SingleSecurityContext` would silently forbid batching a device supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ExecutionIsolationMode {
    /// One execution carries slots of exactly one `SecurityContextId`.
    SingleSecurityContext,
    /// Slots of different contexts may coexist, which is a claim about addressing, contexts, fault
    /// containment and zeroization — all four, or the mode is not this one.
    PerSlot,
}

impl ExecutionIsolationMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleSecurityContext => "single-security-context",
            Self::PerSlot => "per-slot",
        }
    }

    pub fn parse(text: &str) -> DeviceResult<Self> {
        match text {
            "single-security-context" => Ok(Self::SingleSecurityContext),
            "per-slot" => Ok(Self::PerSlot),
            _ => Err(DeviceError::UnknownVariant {
                subject: VariantSubject::IsolationMode,
            }),
        }
    }
}

impl fmt::Display for ExecutionIsolationMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How a slot's memory is cleared before it is handed to the next request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroizationCapabilities {
    /// The device clears a slot's memory on release.
    pub on_release: bool,
    /// The clearing is *proven*, not scheduled: reuse waits on the proof. Without this, a slot can
    /// be handed over while the previous tenant's bytes are still there.
    pub proof_on_reuse: bool,
}

impl ZeroizationCapabilities {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            on_release: false,
            proof_on_reuse: false,
        }
    }

    #[must_use]
    pub const fn proven() -> Self {
        Self {
            on_release: true,
            proof_on_reuse: true,
        }
    }

    #[must_use]
    pub const fn is_proven(self) -> bool {
        self.on_release && self.proof_on_reuse
    }
}

/// One of the four guarantees `PerSlot` is made of, named so a refusal can say which is missing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IsolationGuarantee {
    SlotAddressIsolation,
    SlotContextSeparation,
    SlotFaultContainment,
    ProvenZeroization,
}

impl fmt::Display for IsolationGuarantee {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::SlotAddressIsolation => "slot address isolation",
            Self::SlotContextSeparation => "slot context separation",
            Self::SlotFaultContainment => "slot fault containment",
            Self::ProvenZeroization => "proven zeroization on reuse",
        })
    }
}

/// The isolation contract of one adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionIsolationCapabilities {
    pub mode: ExecutionIsolationMode,
    pub slot_address_isolation: bool,
    pub slot_context_separation: bool,
    pub slot_fault_containment: bool,
    pub zeroization: ZeroizationCapabilities,
    /// Slots of different tenants in one execution. Legal only under `PerSlot` with all four
    /// guarantees — and still subject to a policy that may forbid it anyway.
    pub cross_tenant_batching: bool,
}

impl ExecutionIsolationCapabilities {
    /// The honest declaration of a device that batches one context at a time.
    #[must_use]
    pub const fn single_context() -> Self {
        Self {
            mode: ExecutionIsolationMode::SingleSecurityContext,
            slot_address_isolation: false,
            slot_context_separation: false,
            slot_fault_containment: false,
            zeroization: ZeroizationCapabilities::none(),
            cross_tenant_batching: false,
        }
    }

    /// A fully isolated per-slot device, cross-tenant batching still off until somebody says so.
    #[must_use]
    pub const fn per_slot() -> Self {
        Self {
            mode: ExecutionIsolationMode::PerSlot,
            slot_address_isolation: true,
            slot_context_separation: true,
            slot_fault_containment: true,
            zeroization: ZeroizationCapabilities::proven(),
            cross_tenant_batching: false,
        }
    }

    /// The guarantees `PerSlot` requires and this declaration does not make.
    #[must_use]
    pub fn missing_guarantees(&self) -> Vec<IsolationGuarantee> {
        let mut missing = Vec::new();
        if !self.slot_address_isolation {
            missing.push(IsolationGuarantee::SlotAddressIsolation);
        }
        if !self.slot_context_separation {
            missing.push(IsolationGuarantee::SlotContextSeparation);
        }
        if !self.slot_fault_containment {
            missing.push(IsolationGuarantee::SlotFaultContainment);
        }
        if !self.zeroization.is_proven() {
            missing.push(IsolationGuarantee::ProvenZeroization);
        }
        missing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_slot_names_every_missing_guarantee() {
        let partial = ExecutionIsolationCapabilities {
            slot_fault_containment: false,
            zeroization: ZeroizationCapabilities {
                on_release: true,
                proof_on_reuse: false,
            },
            ..ExecutionIsolationCapabilities::per_slot()
        };
        assert_eq!(
            partial.missing_guarantees(),
            vec![
                IsolationGuarantee::SlotFaultContainment,
                IsolationGuarantee::ProvenZeroization
            ]
        );
        assert!(
            ExecutionIsolationCapabilities::per_slot()
                .missing_guarantees()
                .is_empty()
        );
    }

    #[test]
    fn zeroization_scheduled_is_not_zeroization_proven() {
        let scheduled = ZeroizationCapabilities {
            on_release: true,
            proof_on_reuse: false,
        };
        assert!(!scheduled.is_proven());
        assert!(ZeroizationCapabilities::proven().is_proven());
    }

    #[test]
    fn unknown_isolation_mode_is_refused() {
        assert_eq!(
            ExecutionIsolationMode::parse("per-tenant"),
            Err(DeviceError::UnknownVariant {
                subject: VariantSubject::IsolationMode
            })
        );
    }
}
