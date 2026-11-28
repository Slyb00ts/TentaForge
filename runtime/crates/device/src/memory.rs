// =============================================================================
// File: memory.rs
// Description: The memory capabilities that are routinely collapsed into one "unified memory"
//              flag, kept apart at the level of types.
// Example: SharedMemoryCapabilities::none().with_shared_virtual_address_space(true)
// =============================================================================

use crate::error::{DeviceError, DeviceResult, VariantSubject};
use std::fmt;

/// How two agents see each other's writes.
///
/// There is no `Default`. A device whose coherence nobody stated is not "probably coherent"; it is
/// a device whose declaration is incomplete, and the verifier says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CoherenceKind {
    /// No coherence between the agents at all: the transfer is a copy, not a view.
    None,
    /// Coherent only across explicit fences and cache maintenance. Cheap to mistake for hardware
    /// coherence, and the mistake is silent data corruption rather than a failure.
    RequiresFenceAndCacheMaintenance,
    /// Hardware coherence with no maintenance required by the caller.
    Hardware,
}

impl CoherenceKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::RequiresFenceAndCacheMaintenance => "fence-and-cache-maintenance",
            Self::Hardware => "hardware",
        }
    }

    /// Reads a coherence kind out of untrusted text. Unknown is a refusal, never a default.
    pub fn parse(text: &str) -> DeviceResult<Self> {
        match text {
            "none" => Ok(Self::None),
            "fence-and-cache-maintenance" => Ok(Self::RequiresFenceAndCacheMaintenance),
            "hardware" => Ok(Self::Hardware),
            _ => Err(DeviceError::UnknownVariant {
                subject: VariantSubject::CoherenceKind,
            }),
        }
    }
}

impl fmt::Display for CoherenceKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A kind of allocation that can be imported from another path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ExternalMemoryKind {
    DmaBuf,
    OpaqueFd,
    NtHandle,
    HostPointer,
}

impl ExternalMemoryKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DmaBuf => "dma-buf",
            Self::OpaqueFd => "opaque-fd",
            Self::NtHandle => "nt-handle",
            Self::HostPointer => "host-pointer",
        }
    }

    pub fn parse(text: &str) -> DeviceResult<Self> {
        match text {
            "dma-buf" => Ok(Self::DmaBuf),
            "opaque-fd" => Ok(Self::OpaqueFd),
            "nt-handle" => Ok(Self::NtHandle),
            "host-pointer" => Ok(Self::HostPointer),
            _ => Err(DeviceError::UnknownVariant {
                subject: VariantSubject::ExternalMemoryKind,
            }),
        }
    }
}

impl fmt::Display for ExternalMemoryKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The six properties an "SoC with unified memory" gets described with, kept separate.
///
/// Each is a fact somebody has to confirm on its own. A shared virtual address space does not give
/// zero-copy, zero-copy does not give coherence, coherence does not give importability, and none of
/// them says anything about bandwidth available without contention — that lives in the topology,
/// where the contention model is.
///
/// **This is the only place any device states them, NPU paths included.** An earlier draft had a
/// second NPU-specific group repeating the same six facts; nothing reconciled the two, so a
/// declaration could say `host_zero_copy` in one and `zero_copy: false` in the other and verify
/// clean. Two places that have to agree by hand is the pattern this crate exists to remove, and
/// removing the second place is the only fix that does not add a third rule to check it.
///
/// Non-derivability is a *structural* property: there is no method here that computes one field
/// from another and none that reduces the struct to a boolean. No runtime assertion can witness
/// the absence of a function, so nothing below pretends to; the tests assert the behaviour that
/// does exist, which is that each field is stated and answers on its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedMemoryCapabilities {
    /// The agents draw on one physical DRAM. On its own this is a *cost* statement, not an access
    /// one: it is why bandwidth is contended, and it grants nothing.
    pub shared_physical_dram: bool,
    /// One virtual address space: a pointer means the same thing on both sides.
    pub shared_virtual_address_space: bool,
    /// What a write on one side means for a read on the other.
    pub coherence: CoherenceKind,
    /// The same bytes are read without a copy.
    pub zero_copy: bool,
    /// The kinds of allocation this device can import from another path. Empty means none, which
    /// is what an undeclared import capability means.
    pub importable_memory: Vec<ExternalMemoryKind>,
    /// Local SRAM or tile memory, which is not shared with anybody and is not implied by any of
    /// the above.
    pub local_scratch: Option<LocalScratchMemory>,
}

impl SharedMemoryCapabilities {
    /// A device sharing nothing. Every field is stated, not omitted.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            shared_physical_dram: false,
            shared_virtual_address_space: false,
            coherence: CoherenceKind::None,
            zero_copy: false,
            importable_memory: Vec::new(),
            local_scratch: None,
        }
    }

    #[must_use]
    pub fn can_import(&self, kind: ExternalMemoryKind) -> bool {
        self.importable_memory.contains(&kind)
    }
}

/// Memory private to the device: NPU tile memory, GPU LDS, a scratchpad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalScratchMemory {
    pub bytes: u64,
    pub kind: LocalScratchKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LocalScratchKind {
    Sram,
    TileMemory,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_capabilities_are_not_collapsible() {
        // The four confusions that actually get made, each stated as behaviour of a legal value of
        // the type. Non-derivability itself is structural — no method derives one field from
        // another — and has no runtime witness, so it is asserted by the shape of the type rather
        // than by a test that could pass for any struct with five fields.
        let shared_address_only = SharedMemoryCapabilities {
            shared_virtual_address_space: true,
            ..SharedMemoryCapabilities::none()
        };
        assert!(shared_address_only.shared_virtual_address_space);
        assert!(!shared_address_only.zero_copy);
        assert_eq!(shared_address_only.coherence, CoherenceKind::None);
        assert!(!shared_address_only.can_import(ExternalMemoryKind::DmaBuf));
        assert!(shared_address_only.local_scratch.is_none());

        // Zero-copy without hardware coherence is a real configuration, not a contradiction: the
        // bytes are shared and a fence is still required before they mean anything.
        let fenced = SharedMemoryCapabilities {
            shared_virtual_address_space: true,
            zero_copy: true,
            coherence: CoherenceKind::RequiresFenceAndCacheMaintenance,
            ..SharedMemoryCapabilities::none()
        };
        assert!(fenced.zero_copy);
        assert_ne!(fenced.coherence, CoherenceKind::Hardware);

        // A device with local SRAM shares nothing by having it.
        let scratch_only = SharedMemoryCapabilities {
            local_scratch: Some(LocalScratchMemory {
                bytes: 64 * 1024,
                kind: LocalScratchKind::Sram,
            }),
            ..SharedMemoryCapabilities::none()
        };
        assert!(!scratch_only.shared_physical_dram);
        assert!(!scratch_only.zero_copy);
        assert!(!scratch_only.shared_virtual_address_space);

        // And sharing the physical DRAM grants no access of any kind — it is a statement about
        // cost, which is why the bandwidth question lives in the topology and not here.
        let one_dram = SharedMemoryCapabilities {
            shared_physical_dram: true,
            ..SharedMemoryCapabilities::none()
        };
        assert!(!one_dram.shared_virtual_address_space);
        assert!(!one_dram.zero_copy);
        assert_eq!(one_dram.coherence, CoherenceKind::None);
        assert!(one_dram.importable_memory.is_empty());
    }

    #[test]
    fn unknown_memory_variant_is_refused() {
        assert_eq!(
            CoherenceKind::parse("coherent"),
            Err(DeviceError::UnknownVariant {
                subject: VariantSubject::CoherenceKind
            })
        );
        assert_eq!(
            ExternalMemoryKind::parse("dmabuf"),
            Err(DeviceError::UnknownVariant {
                subject: VariantSubject::ExternalMemoryKind
            })
        );
        assert_eq!(
            CoherenceKind::parse("hardware"),
            Ok(CoherenceKind::Hardware)
        );
    }
}
