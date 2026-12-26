// =============================================================================
// File: aql.rs
// Description: Typed AQL kernel-dispatch packet layout and queue-contract validation.
// Example: KernelDispatchPacket::new([256, 1, 1], [1024, 1, 1], descriptor, args, signal)
// =============================================================================

use crate::uapi::{KFD_MAX_QUEUE_PERCENTAGE, KFD_MAX_QUEUE_PRIORITY, KFD_MIN_QUEUE_RING_SIZE};

const PACKET_TYPE_KERNEL_DISPATCH: u16 = 2;
const PACKET_TYPE_BARRIER_AND: u16 = 3;
const HEADER_BARRIER: u16 = 1 << 8;
const HEADER_ACQUIRE_MASK: u16 = 3 << 9;
const HEADER_RELEASE_MASK: u16 = 3 << 11;
const SETUP_DIMENSIONS_3D: u16 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum FenceScope {
    None = 0,
    Agent = 1,
    System = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AqlContractError {
    ZeroDimension,
    DescriptorAlignment,
    KernargAlignment,
    MissingCompletionSignal,
    InvalidRingSize,
    InvalidQueuePercentage,
    InvalidQueuePriority,
    PointerAlignment,
    InvalidMemoryType,
    InvalidMemorySize,
    InvalidMemoryFlags,
    InvalidEventCount,
    InvalidBooleanField,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelDispatchPacket {
    header: u16,
    pub setup: u16,
    pub workgroup_size_x: u16,
    pub workgroup_size_y: u16,
    pub workgroup_size_z: u16,
    reserved0: u16,
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub private_segment_size: u32,
    pub group_segment_size: u32,
    pub kernel_object: u64,
    pub kernarg_address: u64,
    reserved2: u64,
    pub completion_signal: u64,
}

impl KernelDispatchPacket {
    pub fn new(
        workgroup: [u16; 3],
        grid: [u32; 3],
        kernel_object: u64,
        kernarg_address: u64,
        completion_signal: u64,
    ) -> Result<Self, AqlContractError> {
        if workgroup.contains(&0) || grid.contains(&0) {
            return Err(AqlContractError::ZeroDimension);
        }
        if kernel_object == 0 || !kernel_object.is_multiple_of(64) {
            return Err(AqlContractError::DescriptorAlignment);
        }
        if kernarg_address == 0 || !kernarg_address.is_multiple_of(16) {
            return Err(AqlContractError::KernargAlignment);
        }
        if completion_signal != 0 && !completion_signal.is_multiple_of(8) {
            return Err(AqlContractError::MissingCompletionSignal);
        }
        Ok(Self {
            header: PACKET_TYPE_KERNEL_DISPATCH
                | HEADER_BARRIER
                | ((FenceScope::System as u16) << 9)
                | ((FenceScope::System as u16) << 11),
            setup: SETUP_DIMENSIONS_3D,
            workgroup_size_x: workgroup[0],
            workgroup_size_y: workgroup[1],
            workgroup_size_z: workgroup[2],
            reserved0: 0,
            grid_size_x: grid[0],
            grid_size_y: grid[1],
            grid_size_z: grid[2],
            private_segment_size: 0,
            group_segment_size: 0,
            kernel_object,
            kernarg_address,
            reserved2: 0,
            completion_signal,
        })
    }

    /// **The packet runs beside the ones in front of it**: no barrier bit, so the packet processor may launch it while
    /// they still run, and therefore no acquire. An acquire drops the caches every unit of the card reads and writes
    /// through, the running dispatches' too: on the R9700, one beside a running stage sent a 64-byte line of it to a
    /// wrong address about once in 30,000 stages (`evidence/TF-P02-142/amd-acquire-beside-20261224.md`).
    ///
    /// What covers its reads is the acquire of the packet in front that waited: it ran with nothing running, and
    /// dispatches beside one another read nothing the others write. [`crate::kernels::fences`] asks that acquire for
    /// every packet of the group.
    #[must_use]
    pub const fn beside(mut self, release: FenceScope) -> Self {
        self.header &= !(HEADER_BARRIER | HEADER_ACQUIRE_MASK | HEADER_RELEASE_MASK);
        self.header |= (release as u16) << 11;
        self
    }

    /// **The packet waits for every one in front of it**, then acquires at `acquire`, and releases at `release` once
    /// it has completed.
    #[must_use]
    pub const fn with_fence_scopes(mut self, acquire: FenceScope, release: FenceScope) -> Self {
        self.header = (self.header & !(HEADER_ACQUIRE_MASK | HEADER_RELEASE_MASK))
            | HEADER_BARRIER
            | ((acquire as u16) << 9)
            | ((release as u16) << 11);
        self
    }

    /// **The packet lowers `signal` itself** once it has completed and what it wrote has left the card's caches,
    /// whatever still runs beside it.
    pub const fn lowering(mut self, signal: u64) -> Result<Self, AqlContractError> {
        if signal == 0 || !signal.is_multiple_of(8) || self.completion_signal != 0 {
            return Err(AqlContractError::MissingCompletionSignal);
        }
        self.header = (self.header & !HEADER_RELEASE_MASK) | ((FenceScope::System as u16) << 11);
        self.completion_signal = signal;
        Ok(self)
    }

    pub fn unpublished_bytes(self) -> [u8; 64] {
        let mut bytes = [0; 64];
        bytes[4..6].copy_from_slice(&self.workgroup_size_x.to_le_bytes());
        bytes[6..8].copy_from_slice(&self.workgroup_size_y.to_le_bytes());
        bytes[8..10].copy_from_slice(&self.workgroup_size_z.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.grid_size_x.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.grid_size_y.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.grid_size_z.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.private_segment_size.to_le_bytes());
        bytes[28..32].copy_from_slice(&self.group_segment_size.to_le_bytes());
        bytes[32..40].copy_from_slice(&self.kernel_object.to_le_bytes());
        bytes[40..48].copy_from_slice(&self.kernarg_address.to_le_bytes());
        bytes[56..64].copy_from_slice(&self.completion_signal.to_le_bytes());
        bytes
    }

    pub const fn header_word(self) -> u32 {
        (self.header as u32) | ((self.setup as u32) << 16)
    }
}

/// **Whether a packet's header asks for an acquire without the barrier bit**, which the queue refuses to publish
/// ([`KernelDispatchPacket::beside`] says why).
#[must_use]
pub const fn acquires_beside_running_work(header_word: u32) -> bool {
    header_word & HEADER_BARRIER as u32 == 0 && header_word & HEADER_ACQUIRE_MASK as u32 != 0
}

/// **An AQL barrier-AND packet** (multi-GPU slice E2): the packet processor holds the queue on it
/// until every named dependency signal reads zero, then retires it and, when it names one,
/// decrements its completion signal. With its barrier bit set it also waits for every earlier
/// packet of its own queue first.
///
/// Two uses, both across cards: a stage's queue **waits on the handoff signal** of the stage before
/// it (one dependency, acquire at system scope, so the rows that card wrote into this card's memory
/// are read fresh), and a stage's queue **signals its handoff** once the dispatch that wrote the
/// next stage's rows has completed (no dependency, release at system scope).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarrierAndPacket {
    pub header: u16,
    pub dependencies: [u64; 5],
    pub completion_signal: u64,
}

impl BarrierAndPacket {
    /// A barrier on `dependencies` (at most five, each an aligned signal address or zero) that
    /// decrements `completion_signal` when it retires, with its barrier bit and the given scopes.
    pub fn new(
        dependencies: &[u64],
        completion_signal: u64,
        acquire: FenceScope,
        release: FenceScope,
    ) -> Result<Self, AqlContractError> {
        if dependencies.len() > 5
            || dependencies
                .iter()
                .chain(std::iter::once(&completion_signal))
                .any(|signal| !signal.is_multiple_of(8))
        {
            return Err(AqlContractError::MissingCompletionSignal);
        }
        let mut named = [0_u64; 5];
        named[..dependencies.len()].copy_from_slice(dependencies);
        Ok(Self {
            header: PACKET_TYPE_BARRIER_AND
                | HEADER_BARRIER
                | ((acquire as u16) << 9)
                | ((release as u16) << 11),
            dependencies: named,
            completion_signal,
        })
    }

    /// The packet's bytes with the header word left zero, as the ring takes them before the header
    /// is published.
    #[must_use]
    pub fn unpublished_bytes(self) -> [u8; 64] {
        let mut bytes = [0; 64];
        for (index, signal) in self.dependencies.iter().enumerate() {
            bytes[8 + index * 8..16 + index * 8].copy_from_slice(&signal.to_le_bytes());
        }
        bytes[56..64].copy_from_slice(&self.completion_signal.to_le_bytes());
        bytes
    }

    /// The header word: the header and a zero reserved half.
    #[must_use]
    pub const fn header_word(self) -> u32 {
        self.header as u32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueContract {
    pub ring_base_address: u64,
    pub write_pointer_address: u64,
    pub read_pointer_address: u64,
    pub ring_size: u32,
    pub percentage: u32,
    pub priority: u32,
}

impl QueueContract {
    pub fn validate(self) -> Result<(), AqlContractError> {
        if self.ring_size < KFD_MIN_QUEUE_RING_SIZE || !self.ring_size.is_power_of_two() {
            return Err(AqlContractError::InvalidRingSize);
        }
        if self.percentage > KFD_MAX_QUEUE_PERCENTAGE {
            return Err(AqlContractError::InvalidQueuePercentage);
        }
        if self.priority > KFD_MAX_QUEUE_PRIORITY {
            return Err(AqlContractError::InvalidQueuePriority);
        }
        if self.ring_base_address == 0
            || !self.ring_base_address.is_multiple_of(64)
            || self.write_pointer_address == 0
            || !self.write_pointer_address.is_multiple_of(8)
            || self.read_pointer_address == 0
            || !self.read_pointer_address.is_multiple_of(8)
        {
            return Err(AqlContractError::PointerAlignment);
        }
        Ok(())
    }
}

pub const MEMORY_TYPE_VRAM: u32 = 1 << 0;
pub const MEMORY_TYPE_GTT: u32 = 1 << 1;
pub const MEMORY_TYPE_USERPTR: u32 = 1 << 2;
pub const MEMORY_FLAG_WRITABLE: u32 = 1 << 31;
pub const MEMORY_FLAG_EXECUTABLE: u32 = 1 << 30;
const MEMORY_TYPE_MASK: u32 = MEMORY_TYPE_VRAM | MEMORY_TYPE_GTT | MEMORY_TYPE_USERPTR;
const MEMORY_ALLOWED_FLAGS: u32 = MEMORY_TYPE_MASK | MEMORY_FLAG_WRITABLE | MEMORY_FLAG_EXECUTABLE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryContract {
    pub va_address: u64,
    pub size: u64,
    pub flags: u32,
}

impl MemoryContract {
    pub fn validate(self) -> Result<(), AqlContractError> {
        if (self.flags & MEMORY_TYPE_MASK).count_ones() != 1 {
            return Err(AqlContractError::InvalidMemoryType);
        }
        if self.va_address == 0
            || !self.va_address.is_multiple_of(4096)
            || self.size == 0
            || !self.size.is_multiple_of(4096)
        {
            return Err(AqlContractError::InvalidMemorySize);
        }
        if self.flags & !MEMORY_ALLOWED_FLAGS != 0 {
            return Err(AqlContractError::InvalidMemoryFlags);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventWaitContract {
    pub events_address: u64,
    pub event_count: u32,
    pub wait_for_all: u32,
}

impl EventWaitContract {
    pub fn validate(self) -> Result<(), AqlContractError> {
        if self.events_address == 0
            || !self.events_address.is_multiple_of(8)
            || self.event_count == 0
        {
            return Err(AqlContractError::InvalidEventCount);
        }
        if self.wait_for_all > 1 {
            return Err(AqlContractError::InvalidBooleanField);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn packet_has_the_exact_aql_layout() {
        assert_eq!(size_of::<KernelDispatchPacket>(), 64);
        assert_eq!(align_of::<KernelDispatchPacket>(), 8);
        assert_eq!(offset_of!(KernelDispatchPacket, grid_size_x), 12);
        assert_eq!(offset_of!(KernelDispatchPacket, kernel_object), 32);
        assert_eq!(offset_of!(KernelDispatchPacket, kernarg_address), 40);
        assert_eq!(offset_of!(KernelDispatchPacket, completion_signal), 56);
    }

    #[test]
    fn valid_packet_has_system_fences_and_a_barrier() {
        let packet =
            KernelDispatchPacket::new([256, 1, 1], [1024, 1, 1], 0x1000, 0x2000, 0x3000).unwrap();
        assert_eq!(packet.header, 0x1502);
        assert_eq!(packet.setup, 3);
        assert_eq!(packet.header_word(), 0x0003_1502);
        let unpublished = packet.unpublished_bytes();
        assert_eq!(&unpublished[..4], &[0; 4]);
        assert_eq!(
            u64::from_le_bytes(unpublished[32..40].try_into().unwrap()),
            0x1000
        );
    }

    #[test]
    fn packet_fence_scopes_can_be_narrowed_for_device_chains() {
        let packet = KernelDispatchPacket::new([32, 1, 1], [32, 1, 1], 0x1000, 0x2000, 0).unwrap();
        assert_eq!(
            packet
                .with_fence_scopes(FenceScope::Agent, FenceScope::Agent)
                .header,
            0x0b02
        );
        assert_eq!(
            packet
                .with_fence_scopes(FenceScope::System, FenceScope::Agent)
                .header,
            0x0d02
        );
        assert_eq!(
            packet
                .with_fence_scopes(FenceScope::Agent, FenceScope::System)
                .header,
            0x1302
        );
    }

    /// **No dispatch packet carries an acquire without the barrier bit**, whatever was asked of it and in which order.
    #[test]
    fn a_packet_beside_the_ones_before_it_carries_no_acquire() {
        const SCOPES: [FenceScope; 3] = [FenceScope::None, FenceScope::Agent, FenceScope::System];
        let packet = KernelDispatchPacket::new([32, 1, 1], [32, 1, 1], 0x1000, 0x2000, 0).unwrap();
        for release in SCOPES {
            for acquire in SCOPES {
                let waits = packet.with_fence_scopes(acquire, release);
                assert_eq!(waits.header & HEADER_BARRIER, HEADER_BARRIER);
                let beside = waits.beside(release);
                assert_eq!(beside.header, 2 | (release as u16) << 11);
                assert_eq!(beside.with_fence_scopes(acquire, release), waits);
                for packet in [waits, beside] {
                    assert!(!acquires_beside_running_work(packet.header_word()));
                }
            }
        }
        for scope in [1_u32, 2, 3] {
            assert!(acquires_beside_running_work(0x0003_0802 | scope << 9));
        }
    }

    /// **A barrier-AND packet is the HSA layout**: type 3, five dependencies from byte 8, the
    /// completion signal at byte 56, and the barrier bit with the scopes asked for.
    #[test]
    fn a_barrier_and_packet_has_the_hsa_layout() {
        let packet =
            BarrierAndPacket::new(&[0x4000], 0, FenceScope::System, FenceScope::None).unwrap();
        assert_eq!(packet.header_word(), 0x0503);
        let bytes = packet.unpublished_bytes();
        assert_eq!(&bytes[..8], &[0; 8]);
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 0x4000);
        assert_eq!(&bytes[16..64], &[0; 48]);
        let signalling =
            BarrierAndPacket::new(&[], 0x5008, FenceScope::None, FenceScope::System).unwrap();
        assert_eq!(signalling.header_word(), 0x1103);
        assert_eq!(
            u64::from_le_bytes(signalling.unpublished_bytes()[56..64].try_into().unwrap()),
            0x5008
        );
        assert!(BarrierAndPacket::new(&[1; 6], 0, FenceScope::None, FenceScope::None).is_err());
        assert!(BarrierAndPacket::new(&[0x4004], 0, FenceScope::None, FenceScope::None).is_err());
    }

    #[test]
    fn invalid_layouts_are_rejected() {
        assert_eq!(
            KernelDispatchPacket::new([0, 1, 1], [1, 1, 1], 0x1000, 0x2000, 0x3000),
            Err(AqlContractError::ZeroDimension)
        );
        assert!(KernelDispatchPacket::new([64, 1, 1], [65, 1, 1], 0x1000, 0x2000, 0x3000).is_ok());
        assert_eq!(
            KernelDispatchPacket::new([64, 1, 1], [64, 1, 1], 0x1004, 0x2000, 0x3000),
            Err(AqlContractError::DescriptorAlignment)
        );
    }

    #[test]
    fn queue_requires_power_of_two_size_and_aligned_addresses() {
        let valid = QueueContract {
            ring_base_address: 0x1000,
            write_pointer_address: 0x2000,
            read_pointer_address: 0x2080,
            ring_size: 4096,
            percentage: 100,
            priority: 7,
        };
        assert_eq!(valid.validate(), Ok(()));
        assert_eq!(
            QueueContract {
                ring_size: 3072,
                ..valid
            }
            .validate(),
            Err(AqlContractError::InvalidRingSize)
        );
    }

    #[test]
    fn memory_requires_one_type_and_public_flags() {
        let readable_code = MemoryContract {
            va_address: 0x1000,
            size: 0x2000,
            flags: MEMORY_TYPE_VRAM | MEMORY_FLAG_EXECUTABLE,
        };
        assert_eq!(readable_code.validate(), Ok(()));
        assert_eq!(
            MemoryContract {
                flags: MEMORY_TYPE_VRAM | MEMORY_TYPE_GTT,
                ..readable_code
            }
            .validate(),
            Err(AqlContractError::InvalidMemoryType)
        );
        assert_eq!(
            MemoryContract {
                flags: MEMORY_TYPE_VRAM | (1 << 22),
                ..readable_code
            }
            .validate(),
            Err(AqlContractError::InvalidMemoryFlags)
        );
    }

    #[test]
    fn event_wait_validates_count_and_uapi_boolean() {
        let valid = EventWaitContract {
            events_address: 0x1000,
            event_count: 1,
            wait_for_all: 1,
        };
        assert_eq!(valid.validate(), Ok(()));
        assert_eq!(
            EventWaitContract {
                wait_for_all: 2,
                ..valid
            }
            .validate(),
            Err(AqlContractError::InvalidBooleanField)
        );
    }
}
