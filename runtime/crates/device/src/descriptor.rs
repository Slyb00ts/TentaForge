// =============================================================================
// File: descriptor.rs
// Description: What a device is, which path reaches it, which class of access that path uses, and
//              what the telemetry says about the choice.
// Example: descriptor.access_class()  // shown in every diagnostic, always
// =============================================================================

use crate::error::{DeviceError, DeviceResult, VariantSubject};
use crate::identity::AdapterPathId;
use crate::naming::canonical_name;
use crate::selection::ResolvedDeviceSelection;
use crate::topology::ResourceFootprintEnvelope;
use std::fmt;
use tenta_core_types::{DeviceId, MemorySpaceId, PhysicalDeviceId};

canonical_name!(
    VendorId,
    "The vendor of a device, as a profile layer names it."
);
canonical_name!(
    DeviceFamilyId,
    "The family of a device, as a profile layer names it."
);

/// The broad class of hardware, which is also the top static layer of a profile stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum DeviceKind {
    Cpu,
    Gpu,
    Npu,
}

impl DeviceKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Npu => "npu",
        }
    }

    pub fn parse(text: &str) -> DeviceResult<Self> {
        match text {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "npu" => Ok(Self::Npu),
            _ => Err(DeviceError::UnknownVariant {
                subject: VariantSubject::DeviceKind,
            }),
        }
    }
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How a backend talks to the hardware.
///
/// Part of the descriptor and of the telemetry, so a diagnostic always shows which path did the
/// work. Two adapters of different classes may reach one device, and which one ran is not a detail
/// that can be reconstructed afterwards from a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum HardwareAccessClass {
    /// A driver interface loaded at runtime: ioctl, driver API, own emission.
    DriverDirect,
    /// A platform framework, no external SDK.
    SystemFramework,
    /// A portable API loaded at runtime, own intermediate format.
    PortableApi,
    /// An external implementation, opt-in.
    ExternalRuntime,
}

impl HardwareAccessClass {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DriverDirect => "driver-direct",
            Self::SystemFramework => "system-framework",
            Self::PortableApi => "portable-api",
            Self::ExternalRuntime => "external-runtime",
        }
    }

    pub fn parse(text: &str) -> DeviceResult<Self> {
        match text {
            "driver-direct" => Ok(Self::DriverDirect),
            "system-framework" => Ok(Self::SystemFramework),
            "portable-api" => Ok(Self::PortableApi),
            "external-runtime" => Ok(Self::ExternalRuntime),
            _ => Err(DeviceError::UnknownVariant {
                subject: VariantSubject::HardwareAccessClass,
            }),
        }
    }
}

impl fmt::Display for HardwareAccessClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a managed-graph accelerator must state, because it controls nothing a planner can inspect.
///
/// The envelope is not optional: an opaque execution point with no memory spaces of its own has
/// nothing else a planner could budget against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManagedGraphContract {
    pub envelope: ResourceFootprintEnvelope,
    /// Whether physical placement is reported after the fact. It is never controlled.
    pub placement_report: bool,
    /// A host-observable completion always exists, even when a device-native fence does not. An
    /// adapter that cannot promise this is not usable by the executor at all.
    pub host_observable_completion: bool,
}

/// The two classes of adapter, which are not interchangeable.
///
/// An NPU is not automatically the opaque one: a programmable or driver-visible NPU implements the
/// device contract like any other device. The distinction is about what the runtime controls, not
/// about the letters in the product name.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AdapterClass {
    /// Queues, events, memory and executable regions are the runtime's.
    Programmable,
    /// Only whole-graph execution is exposed. One invocation carries exactly one request, one
    /// admission and one security context.
    ManagedGraph(ManagedGraphContract),
}

impl AdapterClass {
    #[must_use]
    pub const fn is_managed_graph(&self) -> bool {
        matches!(self, Self::ManagedGraph(_))
    }
}

/// The stable identity of a piece of hardware, as the platform reports it.
///
/// Two adapters claiming one `PhysicalDeviceId` while reporting different values here are not the
/// same device, whatever they claim, and the registry refuses to merge them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum HardwareIdentity {
    Pci {
        domain: u16,
        bus: u8,
        device: u8,
        function: u8,
    },
    Uuid([u8; 16]),
    Luid([u8; 8]),
}

impl fmt::Display for HardwareIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pci {
                domain,
                bus,
                device,
                function,
            } => write!(formatter, "{domain:04x}:{bus:02x}:{device:02x}.{function}"),
            Self::Uuid(bytes) => {
                formatter.write_str("uuid:")?;
                for byte in bytes {
                    write!(formatter, "{byte:02x}")?;
                }
                Ok(())
            }
            Self::Luid(bytes) => {
                formatter.write_str("luid:")?;
                for byte in bytes {
                    write!(formatter, "{byte:02x}")?;
                }
                Ok(())
            }
        }
    }
}

/// Everything static about one open device, including how it came to be the one that is open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceDescriptor {
    device: DeviceId,
    adapter: AdapterPathId,
    kind: DeviceKind,
    vendor: VendorId,
    family: DeviceFamilyId,
    access_class: HardwareAccessClass,
    adapter_class: AdapterClass,
    hardware: HardwareIdentity,
    parent: Option<PhysicalDeviceId>,
    memory_spaces: Vec<MemorySpaceId>,
    selection: ResolvedDeviceSelection,
}

impl DeviceDescriptor {
    /// Builds a descriptor. The resolved selection is a parameter rather than an option: a device
    /// that is open was chosen, and which card that was is the fact this whole card exists to stop
    /// losing.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        device: DeviceId,
        adapter: AdapterPathId,
        kind: DeviceKind,
        vendor: VendorId,
        family: DeviceFamilyId,
        access_class: HardwareAccessClass,
        adapter_class: AdapterClass,
        hardware: HardwareIdentity,
        parent: Option<PhysicalDeviceId>,
        memory_spaces: Vec<MemorySpaceId>,
        selection: ResolvedDeviceSelection,
    ) -> Self {
        Self {
            device,
            adapter,
            kind,
            vendor,
            family,
            access_class,
            adapter_class,
            hardware,
            parent,
            memory_spaces,
            selection,
        }
    }

    #[must_use]
    pub const fn device(&self) -> DeviceId {
        self.device
    }

    #[must_use]
    pub const fn adapter(&self) -> &AdapterPathId {
        &self.adapter
    }

    /// The hardware this descriptor accounts against, which is the adapter's physical device even
    /// when several adapters describe it.
    #[must_use]
    pub const fn physical_device(&self) -> PhysicalDeviceId {
        self.adapter.physical_device()
    }

    #[must_use]
    pub const fn kind(&self) -> DeviceKind {
        self.kind
    }

    #[must_use]
    pub const fn vendor(&self) -> &VendorId {
        &self.vendor
    }

    #[must_use]
    pub const fn family(&self) -> &DeviceFamilyId {
        &self.family
    }

    #[must_use]
    pub const fn access_class(&self) -> HardwareAccessClass {
        self.access_class
    }

    #[must_use]
    pub const fn adapter_class(&self) -> &AdapterClass {
        &self.adapter_class
    }

    #[must_use]
    pub const fn hardware(&self) -> HardwareIdentity {
        self.hardware
    }

    /// The device this one is a partition of, if it is one. A partition is its own device with its
    /// own budget; this is a reference, not an owner.
    #[must_use]
    pub const fn parent(&self) -> Option<PhysicalDeviceId> {
        self.parent
    }

    #[must_use]
    pub fn memory_spaces(&self) -> &[MemorySpaceId] {
        &self.memory_spaces
    }

    /// How this device came to be the open one.
    #[must_use]
    pub const fn selection(&self) -> &ResolvedDeviceSelection {
        &self.selection
    }
}

/// What the device reports while it is running.
///
/// It carries the resolved selection and the access class for one reason: when a run faults, the
/// question asked afterwards is always *which card, reached how*, and an answer reconstructed from
/// convention is not an answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceTelemetry {
    pub adapter: AdapterPathId,
    pub access_class: HardwareAccessClass,
    pub selection: ResolvedDeviceSelection,
    pub memory_in_use_bytes: u64,
    pub submissions: u64,
    pub faults: u64,
}

impl DeviceTelemetry {
    /// The device this telemetry is accounted against.
    #[must_use]
    pub const fn physical_device(&self) -> PhysicalDeviceId {
        self.adapter.physical_device()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_access_class_is_refused() {
        assert_eq!(
            HardwareAccessClass::parse("driver"),
            Err(DeviceError::UnknownVariant {
                subject: VariantSubject::HardwareAccessClass
            })
        );
        assert_eq!(
            HardwareAccessClass::parse("driver-direct"),
            Ok(HardwareAccessClass::DriverDirect)
        );
    }

    #[test]
    fn hardware_identity_prints_the_address_a_human_would_recognise() {
        let identity = HardwareIdentity::Pci {
            domain: 0,
            bus: 3,
            device: 0,
            function: 0,
        };
        assert_eq!(identity.to_string(), "0000:03:00.0");
    }
}
