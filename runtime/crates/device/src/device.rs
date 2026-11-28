// =============================================================================
// File: device.rs
// Description: The boundary itself: what a backend implements, pointing at the core rather than
//              the core pointing at a backend.
// Example: impl Device for MyAdapter { /* the backend fills this in, the core never does */ }
// =============================================================================

use crate::descriptor::{DeviceDescriptor, DeviceTelemetry};
use crate::error::{DeviceError, DeviceResult, VariantSubject};
use crate::verifier::VerifiedCapabilities;
use std::fmt;
use tenta_core_types::{DeviceId, MemorySpaceId};

/// The kind of work a queue carries.
///
/// No `Default`, and no `Any`: a queue whose kind nobody stated would be scheduled as whichever
/// kind the caller assumed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum QueueKind {
    Compute,
    Copy,
}

impl QueueKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Copy => "copy",
        }
    }

    pub fn parse(text: &str) -> DeviceResult<Self> {
        match text {
            "compute" => Ok(Self::Compute),
            "copy" => Ok(Self::Copy),
            _ => Err(DeviceError::UnknownVariant {
                subject: VariantSubject::QueueKind,
            }),
        }
    }
}

impl fmt::Display for QueueKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A submission queue on a device.
pub trait DeviceQueue: Send + Sync {
    fn kind(&self) -> QueueKind;
    /// The device this queue belongs to, so a submission can never be attributed to another.
    fn device(&self) -> DeviceId;
}

/// What every device the runtime can execute on implements.
///
/// The direction matters more than the methods. This trait is defined in the core and implemented
/// by backends; nothing here names a vendor, an ioctl or a driver library, and this crate depends
/// on no backend crate. A backend that had to be named here would be one the planner could not
/// treat as one option among several.
///
/// [`Device::capabilities`] hands back [`VerifiedCapabilities`], which can only be produced by the
/// verifier. A declaration that has not been checked for internal contradictions therefore cannot
/// reach a planner through this trait at all.
pub trait Device: Send + Sync {
    /// This adapter's identity. Not the hardware's: several devices may share one piece of it.
    fn id(&self) -> DeviceId;

    fn descriptor(&self) -> &DeviceDescriptor;

    /// What the adapter declared, after the verifier accepted it.
    fn capabilities(&self) -> &VerifiedCapabilities;

    fn memory_spaces(&self) -> &[MemorySpaceId];

    /// Creates a queue, or says why not. A device that has no queue of this kind returns a
    /// structured refusal; it does not hand back a queue of another kind.
    fn create_queue(&self, kind: QueueKind) -> DeviceResult<Box<dyn DeviceQueue>>;

    fn telemetry(&self) -> DeviceResult<DeviceTelemetry>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::DeviceCapabilities;
    use crate::compliance::{ComplianceScope, ConfirmedScopes};
    use crate::descriptor::{
        AdapterClass, DeviceFamilyId, DeviceKind, HardwareAccessClass, HardwareIdentity, VendorId,
    };
    use crate::identity::{AdapterInstanceId, AdapterPathId, AdapterPathKind};
    use crate::profile::ResolvedProfile;
    use crate::selection::{DeviceSelector, ResolvedDeviceSelection, SelectionSource};
    use crate::verifier::{CapabilityDeclaration, verify};
    use tenta_core_types::PhysicalDeviceId;

    /// A device that declares the minimum and supports one queue kind, standing in for the backend
    /// this crate must never depend on.
    struct MinimalDevice {
        descriptor: DeviceDescriptor,
        capabilities: VerifiedCapabilities,
        memory_spaces: Vec<MemorySpaceId>,
    }

    struct MinimalQueue {
        device: DeviceId,
    }

    impl DeviceQueue for MinimalQueue {
        fn kind(&self) -> QueueKind {
            QueueKind::Compute
        }

        fn device(&self) -> DeviceId {
            self.device
        }
    }

    impl Device for MinimalDevice {
        fn id(&self) -> DeviceId {
            self.descriptor.device()
        }

        fn descriptor(&self) -> &DeviceDescriptor {
            &self.descriptor
        }

        fn capabilities(&self) -> &VerifiedCapabilities {
            &self.capabilities
        }

        fn memory_spaces(&self) -> &[MemorySpaceId] {
            &self.memory_spaces
        }

        fn create_queue(&self, kind: QueueKind) -> DeviceResult<Box<dyn DeviceQueue>> {
            match kind {
                QueueKind::Compute => Ok(Box::new(MinimalQueue { device: self.id() })),
                QueueKind::Copy => Err(DeviceError::UnknownVariant {
                    subject: VariantSubject::QueueKind,
                }),
            }
        }

        fn telemetry(&self) -> DeviceResult<DeviceTelemetry> {
            Ok(DeviceTelemetry {
                adapter: self.descriptor.adapter().clone(),
                access_class: self.descriptor.access_class(),
                selection: self.descriptor.selection().clone(),
                memory_in_use_bytes: 0,
                submissions: 0,
                faults: 0,
            })
        }
    }

    fn minimal_device() -> MinimalDevice {
        let hardware = PhysicalDeviceId::new(2).expect("nonzero");
        let adapter = AdapterPathId::new(
            hardware,
            AdapterPathKind::new("native-kfd", 1).expect("canonical"),
            AdapterInstanceId::new(1).expect("nonzero"),
        );
        let selection = ResolvedDeviceSelection::new(
            DeviceSelector::physical(hardware),
            SelectionSource::Written,
            adapter.clone(),
        );
        let descriptor = DeviceDescriptor::new(
            DeviceId::new(1).expect("nonzero"),
            adapter,
            DeviceKind::Gpu,
            VendorId::new("amd").expect("canonical"),
            DeviceFamilyId::new("gfx1201").expect("canonical"),
            HardwareAccessClass::DriverDirect,
            AdapterClass::Programmable,
            HardwareIdentity::Pci {
                domain: 0,
                bus: 7,
                device: 0,
                function: 0,
            },
            None,
            Vec::new(),
            selection,
        );
        let capabilities = verify(CapabilityDeclaration {
            capabilities: DeviceCapabilities::minimal(),
            scopes: ConfirmedScopes::from_iter([ComplianceScope::Discovery]),
            profile: ResolvedProfile::empty(),
            adapter_class: AdapterClass::Programmable,
        })
        .expect("the minimal declaration is consistent");
        MinimalDevice {
            descriptor,
            capabilities,
            memory_spaces: Vec::new(),
        }
    }

    #[test]
    fn a_device_answers_through_the_boundary_and_refuses_what_it_lacks() {
        let device = minimal_device();
        let queue = device
            .create_queue(QueueKind::Compute)
            .expect("compute is declared");
        assert_eq!(queue.kind(), QueueKind::Compute);
        assert_eq!(queue.device(), device.id());

        // A queue kind the device does not have is a returned refusal, not a substitution.
        assert!(device.create_queue(QueueKind::Copy).is_err());

        // The telemetry carries the resolved selection, which is the point of it being mandatory.
        let telemetry = device.telemetry().expect("telemetry is available");
        assert_eq!(
            telemetry.selection.physical_device(),
            device.descriptor().physical_device()
        );
        assert_eq!(telemetry.access_class, HardwareAccessClass::DriverDirect);

        // And the trait is object safe, because a runtime holds heterogeneous devices at once.
        let boxed: Box<dyn Device> = Box::new(minimal_device());
        assert_eq!(boxed.memory_spaces().len(), 0);
    }

    #[test]
    fn unknown_queue_kind_is_refused() {
        assert_eq!(
            QueueKind::parse("graphics"),
            Err(DeviceError::UnknownVariant {
                subject: VariantSubject::QueueKind
            })
        );
    }
}
