// =============================================================================
// File: registry.rs
// Description: The registry that deduplicates adapters by the hardware identity the platform
//              reports, accounts budgets per physical device, and refuses what it cannot reconcile.
// Example: registry.reserve(&adapter, bytes)?  // charged to the hardware, not to the path
// =============================================================================

use crate::descriptor::{HardwareAccessClass, HardwareIdentity};
use crate::error::{DeviceError, DeviceResult, SelectorRefusal};
use crate::identity::{AdapterInstanceId, AdapterPathId, AdapterPathKind};
use crate::selection::{DeviceSelector, ResolvedDeviceSelection, SelectionSource, SelectorForm};
use crate::topology::{BandwidthDomainId, ContentionDomainId, TopologyNodeId};
use std::fmt;
use tenta_core_types::PhysicalDeviceId;

/// What an adapter says about itself when it registers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterRegistration {
    /// The identity this adapter would give the hardware. It is a *proposal*: the registry
    /// deduplicates on [`AdapterRegistration::hardware`], because that is what the platform
    /// reports and this is what the adapter minted.
    pub physical_device: PhysicalDeviceId,
    /// Set when this device is a hardware partition. The partition is a device in its own right;
    /// the parent is a reference, and budgets are never rolled up into it. The parent has to be
    /// registered already.
    pub parent: Option<PhysicalDeviceId>,
    /// PCI address, UUID or LUID — the identity two different adapters can both observe, and
    /// therefore the only one on which they can be deduplicated.
    pub hardware: HardwareIdentity,
    pub kind: AdapterPathKind,
    pub instance: AdapterInstanceId,
    pub access_class: HardwareAccessClass,
    /// The memory this hardware has. Used only when the hardware is new: the second adapter to
    /// reach one card does not bring a second card's worth of memory with it.
    pub budget_bytes: u64,
    /// Where this hardware sits in the resource topology, when the platform can say.
    ///
    /// Without it the domains of chapter 12 have no way to reach a device: a `BandwidthDomain`
    /// lists `TopologyNodeId`s, and a device that has none cannot be placed in one, which left the
    /// whole no-naive-sum rule unreachable from any registered card.
    pub topology_node: Option<TopologyNodeId>,
    /// The bandwidth domains this hardware draws on. A partition and its parent name the same
    /// domain here; that is how chapter 11.2 models a shared resource instead of aggregating the
    /// partition into the parent.
    pub bandwidth_domains: Vec<BandwidthDomainId>,
    /// The contention domains this hardware competes in.
    pub contention_domains: Vec<ContentionDomainId>,
}

/// One piece of hardware, however many adapters reach it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalDeviceRecord {
    device: PhysicalDeviceId,
    parent: Option<PhysicalDeviceId>,
    hardware: HardwareIdentity,
    budget_bytes: u64,
    reserved_bytes: u64,
    topology_node: Option<TopologyNodeId>,
    bandwidth_domains: Vec<BandwidthDomainId>,
    contention_domains: Vec<ContentionDomainId>,
}

impl PhysicalDeviceRecord {
    #[must_use]
    pub const fn device(&self) -> PhysicalDeviceId {
        self.device
    }

    #[must_use]
    pub const fn parent(&self) -> Option<PhysicalDeviceId> {
        self.parent
    }

    /// Whether this device is a partition of another. A partition is a device with its own budget
    /// and is deliberately *not* counted by an ordinal selector.
    #[must_use]
    pub const fn is_partition(&self) -> bool {
        self.parent.is_some()
    }

    #[must_use]
    pub const fn hardware(&self) -> HardwareIdentity {
        self.hardware
    }

    #[must_use]
    pub const fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    #[must_use]
    pub const fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    #[must_use]
    pub const fn remaining_bytes(&self) -> u64 {
        self.budget_bytes.saturating_sub(self.reserved_bytes)
    }

    #[must_use]
    pub const fn topology_node(&self) -> Option<TopologyNodeId> {
        self.topology_node
    }

    #[must_use]
    pub fn bandwidth_domains(&self) -> &[BandwidthDomainId] {
        &self.bandwidth_domains
    }

    #[must_use]
    pub fn contention_domains(&self) -> &[ContentionDomainId] {
        &self.contention_domains
    }
}

/// One adapter path, and the class of access it uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterRecord {
    path: AdapterPathId,
    access_class: HardwareAccessClass,
    health: AdapterPathHealth,
}

impl AdapterRecord {
    #[must_use]
    pub const fn path(&self) -> &AdapterPathId {
        &self.path
    }

    #[must_use]
    pub const fn access_class(&self) -> HardwareAccessClass {
        self.access_class
    }

    #[must_use]
    pub const fn health(&self) -> AdapterPathHealth {
        self.health
    }

    #[must_use]
    pub const fn is_live(&self) -> bool {
        matches!(self.health, AdapterPathHealth::Live)
    }
}

/// Whether one path to a piece of hardware still works.
///
/// A path, not a device: chapter 11.2 is explicit that a `DriverDirect` path failing does not
/// invalidate the card while a `PortableApi` path is still live, so the state has to live where the
/// failure happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AdapterPathHealth {
    Live,
    Failed { reason: PathFailure },
}

/// Why a path stopped working. Data rather than a sentence, for the same reason selector refusals
/// are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PathFailure {
    /// A submission on this path faulted.
    SubmissionFault,
    /// The driver refused to open or keep the path.
    DriverRejected,
    /// The path is there and answers nothing.
    Unresponsive,
}

impl fmt::Display for PathFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::SubmissionFault => "a submission fault",
            Self::DriverRejected => "a driver rejection",
            Self::Unresponsive => "an unresponsive path",
        })
    }
}

/// The health of one piece of hardware, aggregated over every path that reaches it.
///
/// Chapter 11.2 asks for health per `PhysicalDeviceId` and for degradation to be reported
/// explicitly rather than by the device disappearing, so `Degraded` names how many paths are left
/// instead of collapsing to a boolean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeviceHealth {
    /// Every path to this hardware is live.
    Healthy { live_paths: usize },
    /// At least one path failed and at least one is live. The device is still usable and the
    /// diagnostic says on how many legs.
    Degraded {
        live_paths: usize,
        failed_paths: usize,
    },
    /// Every path failed. The hardware is registered and unreachable, which is a different answer
    /// from "not registered".
    Lost { failed_paths: usize },
}

impl fmt::Display for DeviceHealth {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Healthy { live_paths } => write!(formatter, "healthy on {live_paths} path(s)"),
            Self::Degraded {
                live_paths,
                failed_paths,
            } => write!(
                formatter,
                "degraded: {failed_paths} path(s) failed, {live_paths} live"
            ),
            Self::Lost { failed_paths } => {
                write!(formatter, "lost: all {failed_paths} path(s) failed")
            }
        }
    }
}

/// Something two adapters said about one device that the registry had to reconcile or refuse.
///
/// Kept either way. Two adapters that disagree about a device are a diagnostic finding, and
/// guessing which one is right is how a budget ends up describing hardware that is not there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdentityConflict {
    /// The device the registry decided the registration was about.
    pub physical_device: PhysicalDeviceId,
    pub kind: ConflictKind,
    pub registered: HardwareIdentity,
    pub reported: HardwareIdentity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConflictKind {
    /// Two adapters gave one piece of hardware two different identity numbers. Deduplicated onto
    /// the record that was there first — this is the case where the KFD path calls a card
    /// `physical-device:1` and the portable path calls the same card `physical-device:7`, and
    /// treating them as two devices would double the budget of one card.
    PhysicalIdentityCanonicalised { proposed: PhysicalDeviceId },
    /// One identity number claimed for two different pieces of hardware. Not deduplicated and not
    /// registered: merging them would make one budget answer for two cards.
    HardwareIdentity,
    /// The same hardware, two different budgets. The first stands; the disagreement is recorded.
    BudgetDisagreement,
    /// The same hardware, two different parents.
    ParentDisagreement,
    /// The same hardware, two different places in the resource topology. The first stands: a
    /// device that moved between domains because a second path was opened would silently change
    /// what a plan thinks it shares.
    TopologyDisagreement,
}

/// Every device this process knows about, and every path to each of them.
///
/// Registration order is enumeration order, which is what an ordinal selector counts — over
/// devices that are not partitions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceRegistry {
    devices: Vec<PhysicalDeviceRecord>,
    adapters: Vec<AdapterRecord>,
    conflicts: Vec<IdentityConflict>,
    default_device: Option<PhysicalDeviceId>,
}

impl DeviceRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers one adapter path.
    ///
    /// Deduplication is on the hardware identity, not on the identity number in the registration:
    /// the number is what the adapter minted and two adapters have no way to agree on it, while
    /// the PCI address, UUID or LUID is what both of them observe. A second path to hardware that
    /// is already registered adds a path and nothing else — no second record, and above all no
    /// second budget.
    ///
    /// The refusals are the two cases that cannot be reconciled: one identity number claimed for
    /// two different pieces of hardware, and a partition whose parent nobody registered.
    pub fn register(&mut self, registration: AdapterRegistration) -> DeviceResult<AdapterPathId> {
        let by_hardware = self
            .devices
            .iter()
            .position(|record| record.hardware == registration.hardware);
        let by_number = self
            .devices
            .iter()
            .position(|record| record.device == registration.physical_device);

        let device = match (by_hardware, by_number) {
            (Some(hardware_index), number_index) => {
                let Some(existing) = self.devices.get(hardware_index) else {
                    return Err(DeviceError::UnknownPhysicalDevice {
                        physical_device: registration.physical_device,
                    });
                };
                let canonical = existing.device;
                if number_index.is_some_and(|index| index != hardware_index) {
                    // The number names another card. Reconciling would silently move an existing
                    // device's budget onto different hardware.
                    self.conflicts.push(IdentityConflict {
                        physical_device: registration.physical_device,
                        kind: ConflictKind::HardwareIdentity,
                        registered: existing.hardware,
                        reported: registration.hardware,
                    });
                    return Err(DeviceError::InconsistentHardwareIdentity {
                        physical_device: registration.physical_device,
                    });
                }
                if number_index.is_none() {
                    self.conflicts.push(IdentityConflict {
                        physical_device: canonical,
                        kind: ConflictKind::PhysicalIdentityCanonicalised {
                            proposed: registration.physical_device,
                        },
                        registered: existing.hardware,
                        reported: registration.hardware,
                    });
                }
                if existing.budget_bytes != registration.budget_bytes {
                    self.conflicts.push(IdentityConflict {
                        physical_device: canonical,
                        kind: ConflictKind::BudgetDisagreement,
                        registered: existing.hardware,
                        reported: registration.hardware,
                    });
                }
                if existing.parent != registration.parent {
                    self.conflicts.push(IdentityConflict {
                        physical_device: canonical,
                        kind: ConflictKind::ParentDisagreement,
                        registered: existing.hardware,
                        reported: registration.hardware,
                    });
                }
                if existing.topology_node != registration.topology_node
                    || existing.bandwidth_domains != registration.bandwidth_domains
                    || existing.contention_domains != registration.contention_domains
                {
                    self.conflicts.push(IdentityConflict {
                        physical_device: canonical,
                        kind: ConflictKind::TopologyDisagreement,
                        registered: existing.hardware,
                        reported: registration.hardware,
                    });
                }
                canonical
            }
            (None, Some(number_index)) => {
                // Unknown hardware wearing an identity number somebody else already has.
                let registered = self
                    .devices
                    .get(number_index)
                    .map_or(registration.hardware, |record| record.hardware);
                self.conflicts.push(IdentityConflict {
                    physical_device: registration.physical_device,
                    kind: ConflictKind::HardwareIdentity,
                    registered,
                    reported: registration.hardware,
                });
                return Err(DeviceError::InconsistentHardwareIdentity {
                    physical_device: registration.physical_device,
                });
            }
            (None, None) => {
                if let Some(parent) = registration.parent
                    && self.record(parent).is_none()
                {
                    // A partition of a device nobody registered has no budget to be carved out of
                    // and no telemetry to be attributed against.
                    return Err(DeviceError::UnknownPhysicalDevice {
                        physical_device: parent,
                    });
                }
                self.devices.push(PhysicalDeviceRecord {
                    device: registration.physical_device,
                    parent: registration.parent,
                    hardware: registration.hardware,
                    budget_bytes: registration.budget_bytes,
                    reserved_bytes: 0,
                    topology_node: registration.topology_node,
                    bandwidth_domains: registration.bandwidth_domains.clone(),
                    contention_domains: registration.contention_domains.clone(),
                });
                registration.physical_device
            }
        };

        let path = AdapterPathId::new(device, registration.kind.clone(), registration.instance);
        if self.adapters.iter().any(|adapter| adapter.path == path) {
            return Err(DeviceError::DuplicateAdapterPath { adapter: path });
        }
        self.adapters.push(AdapterRecord {
            path: path.clone(),
            access_class: registration.access_class,
            health: AdapterPathHealth::Live,
        });
        Ok(path)
    }

    /// Marks one registered device as the default. There is no implicit default.
    pub fn declare_default(&mut self, device: PhysicalDeviceId) -> DeviceResult<()> {
        if self.record(device).is_none() {
            return Err(DeviceError::UnknownPhysicalDevice {
                physical_device: device,
            });
        }
        self.default_device = Some(device);
        Ok(())
    }

    #[must_use]
    pub const fn default_device(&self) -> Option<PhysicalDeviceId> {
        self.default_device
    }

    #[must_use]
    pub fn devices(&self) -> &[PhysicalDeviceRecord] {
        &self.devices
    }

    /// The devices an ordinal selector counts: whole devices, in registration order.
    ///
    /// Partitions are excluded. the selector `second` has to mean the second card of this machine;
    /// if a partition of the first card could take that position, every number in this tree taken
    /// under `second` would be about hardware nobody named.
    #[must_use]
    pub fn enumerated_devices(&self) -> Vec<&PhysicalDeviceRecord> {
        self.devices
            .iter()
            .filter(|record| !record.is_partition())
            .collect()
    }

    #[must_use]
    pub fn adapters(&self) -> &[AdapterRecord] {
        &self.adapters
    }

    /// Every path that reaches one piece of hardware.
    #[must_use]
    pub fn adapters_for(&self, device: PhysicalDeviceId) -> Vec<&AdapterRecord> {
        self.adapters
            .iter()
            .filter(|adapter| adapter.path.physical_device() == device)
            .collect()
    }

    #[must_use]
    pub fn conflicts(&self) -> &[IdentityConflict] {
        &self.conflicts
    }

    #[must_use]
    pub fn record(&self, device: PhysicalDeviceId) -> Option<&PhysicalDeviceRecord> {
        self.devices.iter().find(|record| record.device == device)
    }

    /// Reserves memory against the hardware an adapter path reaches.
    ///
    /// The parameter is a path and the accounting is by device on purpose: the caller holds a path,
    /// and making the path the unit of accounting is exactly the mistake this signature forecloses.
    pub fn reserve(&mut self, adapter: &AdapterPathId, bytes: u64) -> DeviceResult<u64> {
        let device = adapter.physical_device();
        let Some(record) = self
            .devices
            .iter_mut()
            .find(|record| record.device == device)
        else {
            return Err(DeviceError::UnknownPhysicalDevice {
                physical_device: device,
            });
        };
        let remaining = record.budget_bytes.saturating_sub(record.reserved_bytes);
        if bytes > remaining {
            return Err(DeviceError::BudgetExhausted {
                physical_device: device,
                requested: bytes,
                remaining,
            });
        }
        record.reserved_bytes = record.reserved_bytes.saturating_add(bytes);
        Ok(record.remaining_bytes())
    }

    /// Releases a reservation, refusing to release more than was reserved.
    ///
    /// Saturating here would hand back budget that outstanding allocations are still using, and
    /// the next reservation would succeed against memory that is not free.
    pub fn release(&mut self, adapter: &AdapterPathId, bytes: u64) -> DeviceResult<u64> {
        let device = adapter.physical_device();
        let Some(record) = self
            .devices
            .iter_mut()
            .find(|record| record.device == device)
        else {
            return Err(DeviceError::UnknownPhysicalDevice {
                physical_device: device,
            });
        };
        if bytes > record.reserved_bytes {
            return Err(DeviceError::ReleaseExceedsReservation {
                physical_device: device,
                requested: bytes,
                reserved: record.reserved_bytes,
            });
        }
        record.reserved_bytes -= bytes;
        Ok(record.remaining_bytes())
    }

    /// Marks one adapter path as failed, and answers with what that leaves the hardware at.
    ///
    /// The path fails, not the device. Chapter 11.2: a `DriverDirect` path that faults does not
    /// invalidate the card while a `PortableApi` path is live, and the degradation is reported
    /// rather than inferred from the device vanishing.
    pub fn mark_adapter_failed(
        &mut self,
        adapter: &AdapterPathId,
        reason: PathFailure,
    ) -> DeviceResult<DeviceHealth> {
        let device = adapter.physical_device();
        let Some(record) = self
            .adapters
            .iter_mut()
            .find(|record| &record.path == adapter)
        else {
            return Err(DeviceError::UnknownAdapterPath {
                adapter: adapter.clone(),
            });
        };
        record.health = AdapterPathHealth::Failed { reason };
        self.device_health(device)
    }

    /// Marks a failed path live again, after whatever repaired it.
    pub fn mark_adapter_live(&mut self, adapter: &AdapterPathId) -> DeviceResult<DeviceHealth> {
        let device = adapter.physical_device();
        let Some(record) = self
            .adapters
            .iter_mut()
            .find(|record| &record.path == adapter)
        else {
            return Err(DeviceError::UnknownAdapterPath {
                adapter: adapter.clone(),
            });
        };
        record.health = AdapterPathHealth::Live;
        self.device_health(device)
    }

    /// The health of one piece of hardware, aggregated over every path that reaches it.
    ///
    /// Aggregated per `PhysicalDeviceId` for the same reason budgets are: two paths to one card are
    /// two paths, not two cards, and a device with one failed path is degraded rather than gone.
    pub fn device_health(&self, device: PhysicalDeviceId) -> DeviceResult<DeviceHealth> {
        if self.record(device).is_none() {
            return Err(DeviceError::UnknownPhysicalDevice {
                physical_device: device,
            });
        }
        let paths = self.adapters_for(device);
        let live_paths = paths.iter().filter(|record| record.is_live()).count();
        let failed_paths = paths.len() - live_paths;
        Ok(match (live_paths, failed_paths) {
            (live, 0) => DeviceHealth::Healthy { live_paths: live },
            (0, failed) => DeviceHealth::Lost {
                failed_paths: failed,
            },
            (live, failed) => DeviceHealth::Degraded {
                live_paths: live,
                failed_paths: failed,
            },
        })
    }

    /// Every registered device drawing on one bandwidth domain.
    ///
    /// This is what makes the no-naive-sum rule reachable from hardware: a partition and its parent
    /// that name the same domain are both found here, and the domain built from them refuses to add
    /// their nominal figures.
    #[must_use]
    pub fn devices_in_bandwidth_domain(
        &self,
        domain: BandwidthDomainId,
    ) -> Vec<&PhysicalDeviceRecord> {
        self.devices
            .iter()
            .filter(|record| record.bandwidth_domains.contains(&domain))
            .collect()
    }

    /// Every registered device competing in one contention domain.
    #[must_use]
    pub fn devices_in_contention_domain(
        &self,
        domain: ContentionDomainId,
    ) -> Vec<&PhysicalDeviceRecord> {
        self.devices
            .iter()
            .filter(|record| record.contention_domains.contains(&domain))
            .collect()
    }

    /// The topology nodes of the devices in one bandwidth domain, in registration order.
    ///
    /// A device that named no topology node contributes nothing: it is not silently placed at a
    /// node the registry invented.
    #[must_use]
    pub fn bandwidth_domain_members(&self, domain: BandwidthDomainId) -> Vec<TopologyNodeId> {
        self.devices_in_bandwidth_domain(domain)
            .into_iter()
            .filter_map(PhysicalDeviceRecord::topology_node)
            .collect()
    }

    /// The topology nodes of the devices in one contention domain.
    #[must_use]
    pub fn contention_domain_members(&self, domain: ContentionDomainId) -> Vec<TopologyNodeId> {
        self.devices_in_contention_domain(domain)
            .into_iter()
            .filter_map(PhysicalDeviceRecord::topology_node)
            .collect()
    }

    /// Resolves a selector to a device and the path that will reach it.
    ///
    /// Every arm that finds nothing returns a refusal naming what was asked for. None of them
    /// substitutes another device.
    pub fn resolve(
        &self,
        selector: &DeviceSelector,
        source: SelectionSource,
    ) -> DeviceResult<ResolvedDeviceSelection> {
        let device = match selector.form() {
            SelectorForm::DeclaredDefault => {
                self.default_device
                    .ok_or(DeviceError::SelectorMatchesNothing(
                        SelectorRefusal::NoDefaultDeclared,
                    ))?
            }
            SelectorForm::Ordinal(position) => {
                let enumerated = self.enumerated_devices();
                let index = position.get() - 1;
                let Some(record) = enumerated.get(index) else {
                    return Err(DeviceError::SelectorMatchesNothing(
                        SelectorRefusal::OrdinalOutOfRange {
                            requested: position.get(),
                            registered: enumerated.len(),
                        },
                    ));
                };
                record.device
            }
            SelectorForm::Physical(device) => {
                if self.record(*device).is_none() {
                    return Err(DeviceError::SelectorMatchesNothing(
                        SelectorRefusal::NoSuchDevice,
                    ));
                }
                *device
            }
        };

        let paths = self.adapters_for(device);
        if paths.is_empty() {
            return Err(DeviceError::SelectorMatchesNothing(
                SelectorRefusal::NoSuchDevice,
            ));
        }
        // A failed path is not a path. The device is still registered and still selectable through
        // whatever else reaches it — that is the explicit degradation of chapter 11.2 — and only
        // when every path has failed is the answer a refusal, which is its own reason rather than
        // "no such device".
        let Some(adapter) = paths.into_iter().find(|adapter| adapter.is_live()) else {
            return Err(DeviceError::SelectorMatchesNothing(
                SelectorRefusal::NoLiveAdapterPath,
            ));
        };
        Ok(ResolvedDeviceSelection::new(
            selector.clone(),
            source,
            adapter.path.clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hardware(raw: u64) -> PhysicalDeviceId {
        PhysicalDeviceId::new(raw).expect("nonzero")
    }

    fn pci(bus: u8) -> HardwareIdentity {
        HardwareIdentity::Pci {
            domain: 0,
            bus,
            device: 0,
            function: 0,
        }
    }

    fn registration(
        device: u64,
        bus: u8,
        kind: &str,
        instance: u64,
        access_class: HardwareAccessClass,
        budget_bytes: u64,
    ) -> AdapterRegistration {
        AdapterRegistration {
            physical_device: hardware(device),
            parent: None,
            hardware: pci(bus),
            kind: AdapterPathKind::new(kind, 1).expect("canonical"),
            instance: AdapterInstanceId::new(instance).expect("nonzero"),
            access_class,
            budget_bytes,
            topology_node: None,
            bandwidth_domains: Vec::new(),
            contention_domains: Vec::new(),
        }
    }

    #[test]
    fn budgets_are_per_physical_device() {
        // The case that actually occurs: two independent adapters reach one card and each mints
        // its own identity number. Nothing makes them agree, so the registry deduplicates on the
        // PCI address, which both of them can see.
        let mut registry = DeviceRegistry::new();
        let native = registry
            .register(registration(
                1,
                3,
                "native-kfd",
                1,
                HardwareAccessClass::DriverDirect,
                100,
            ))
            .expect("a fresh device registers");
        let portable = registry
            .register(registration(
                7,
                3,
                "portable-vulkan",
                2,
                HardwareAccessClass::PortableApi,
                100,
            ))
            .expect("a second path to the same card registers");

        // One card, one record, one budget — and the second path was canonicalised onto the first
        // path's identity rather than becoming a device of its own.
        assert_eq!(registry.devices().len(), 1);
        assert_eq!(registry.adapters().len(), 2);
        assert_eq!(portable.physical_device(), hardware(1));
        assert_eq!(registry.adapters_for(hardware(1)).len(), 2);
        assert!(registry.record(hardware(7)).is_none());
        assert_eq!(
            registry.conflicts().first().map(|conflict| conflict.kind),
            Some(ConflictKind::PhysicalIdentityCanonicalised {
                proposed: hardware(7)
            })
        );

        assert_eq!(registry.reserve(&native, 60), Ok(40));
        assert_eq!(
            registry.reserve(&portable, 60),
            Err(DeviceError::BudgetExhausted {
                physical_device: hardware(1),
                requested: 60,
                remaining: 40,
            }),
            "the second path must see the first path's allocation"
        );
        assert_eq!(registry.reserve(&portable, 40), Ok(0));
        assert_eq!(registry.release(&native, 60), Ok(60));
    }

    #[test]
    fn release_cannot_exceed_the_reservation() {
        let mut registry = DeviceRegistry::new();
        let native = registry
            .register(registration(
                1,
                3,
                "native-kfd",
                1,
                HardwareAccessClass::DriverDirect,
                100,
            ))
            .expect("a fresh device registers");
        assert_eq!(registry.reserve(&native, 60), Ok(40));
        assert_eq!(
            registry.release(&native, 100),
            Err(DeviceError::ReleaseExceedsReservation {
                physical_device: hardware(1),
                requested: 100,
                reserved: 60,
            })
        );
        // The reservation is untouched by the refused release.
        assert_eq!(
            registry
                .record(hardware(1))
                .map(PhysicalDeviceRecord::reserved_bytes),
            Some(60)
        );
        assert_eq!(registry.release(&native, 60), Ok(100));
    }

    #[test]
    fn partition_budget_is_not_aggregated_to_the_parent() {
        let mut registry = DeviceRegistry::new();
        let parent = registry
            .register(registration(
                1,
                3,
                "native-kfd",
                1,
                HardwareAccessClass::DriverDirect,
                100,
            ))
            .expect("a fresh device registers");
        let partition_path = registry
            .register(AdapterRegistration {
                parent: Some(hardware(1)),
                ..registration(2, 4, "native-kfd", 2, HardwareAccessClass::DriverDirect, 25)
            })
            .expect("a partition is a device of its own");

        assert_eq!(registry.devices().len(), 2);
        assert_eq!(
            registry
                .record(hardware(2))
                .and_then(PhysicalDeviceRecord::parent),
            Some(hardware(1))
        );

        // Filling the partition does not touch the parent's budget, and the parent's budget does
        // not absorb the partition's.
        assert_eq!(registry.reserve(&partition_path, 25), Ok(0));
        assert_eq!(registry.reserve(&parent, 100), Ok(0));
    }

    #[test]
    fn a_partition_needs_a_parent_that_exists() {
        let mut registry = DeviceRegistry::new();
        assert_eq!(
            registry.register(AdapterRegistration {
                parent: Some(hardware(9)),
                ..registration(2, 4, "native-kfd", 1, HardwareAccessClass::DriverDirect, 25)
            }),
            Err(DeviceError::UnknownPhysicalDevice {
                physical_device: hardware(9)
            })
        );
        assert!(registry.devices().is_empty());
    }

    #[test]
    fn ordinals_count_devices_and_not_partitions() {
        let mut registry = DeviceRegistry::new();
        registry
            .register(registration(
                1,
                3,
                "native-kfd",
                1,
                HardwareAccessClass::DriverDirect,
                100,
            ))
            .expect("the first card");
        registry
            .register(AdapterRegistration {
                parent: Some(hardware(1)),
                ..registration(2, 4, "native-kfd", 2, HardwareAccessClass::DriverDirect, 50)
            })
            .expect("a partition of the first card");
        registry
            .register(registration(
                3,
                7,
                "native-kfd",
                3,
                HardwareAccessClass::DriverDirect,
                100,
            ))
            .expect("the second card");

        // Three devices, two of which a person would count.
        assert_eq!(registry.devices().len(), 3);
        let enumerated = registry.enumerated_devices();
        assert_eq!(enumerated.len(), 2);
        assert_eq!(
            enumerated
                .iter()
                .map(|record| record.device())
                .collect::<Vec<_>>(),
            vec![hardware(1), hardware(3)]
        );

        // `second` is the second card, not the partition that registered between them.
        let resolved = registry
            .resolve(
                &DeviceSelector::parse("second").expect("a known form"),
                SelectionSource::Written,
            )
            .expect("two cards are registered");
        assert_eq!(resolved.physical_device(), hardware(3));
    }

    #[test]
    fn one_identity_number_cannot_name_two_pieces_of_hardware() {
        let mut registry = DeviceRegistry::new();
        registry
            .register(registration(
                1,
                3,
                "native-kfd",
                1,
                HardwareAccessClass::DriverDirect,
                100,
            ))
            .expect("a fresh device registers");

        // Same identity number, different card underneath it.
        assert_eq!(
            registry.register(registration(
                1,
                7,
                "portable-vulkan",
                2,
                HardwareAccessClass::PortableApi,
                100,
            )),
            Err(DeviceError::InconsistentHardwareIdentity {
                physical_device: hardware(1)
            })
        );
        assert_eq!(registry.adapters().len(), 1, "the path was not registered");
        assert_eq!(registry.devices().len(), 1);
        assert_eq!(
            registry.conflicts().first().map(|conflict| conflict.kind),
            Some(ConflictKind::HardwareIdentity)
        );
    }

    #[test]
    fn a_number_already_taken_by_other_hardware_is_refused_before_dedup() {
        let mut registry = DeviceRegistry::new();
        registry
            .register(registration(
                1,
                3,
                "native-kfd",
                1,
                HardwareAccessClass::DriverDirect,
                100,
            ))
            .expect("the first card");
        registry
            .register(registration(
                2,
                7,
                "native-kfd",
                2,
                HardwareAccessClass::DriverDirect,
                100,
            ))
            .expect("the second card");

        // A third adapter reaching the second card but calling it by the first card's number.
        assert_eq!(
            registry.register(registration(
                1,
                7,
                "portable-vulkan",
                3,
                HardwareAccessClass::PortableApi,
                100,
            )),
            Err(DeviceError::InconsistentHardwareIdentity {
                physical_device: hardware(1)
            })
        );
        assert_eq!(registry.adapters().len(), 2);
    }

    #[test]
    fn a_disagreement_about_the_budget_is_recorded_and_does_not_grow_it() {
        let mut registry = DeviceRegistry::new();
        registry
            .register(registration(
                1,
                3,
                "native-kfd",
                1,
                HardwareAccessClass::DriverDirect,
                100,
            ))
            .expect("a fresh device registers");
        let portable = registry
            .register(registration(
                1,
                3,
                "portable-vulkan",
                2,
                HardwareAccessClass::PortableApi,
                4096,
            ))
            .expect("the same card, a bigger claim");

        assert_eq!(
            registry
                .record(hardware(1))
                .map(PhysicalDeviceRecord::budget_bytes),
            Some(100)
        );
        assert_eq!(
            registry.conflicts().first().map(|conflict| conflict.kind),
            Some(ConflictKind::BudgetDisagreement)
        );
        assert!(registry.reserve(&portable, 4096).is_err());
    }

    #[test]
    fn the_same_path_cannot_be_registered_twice() {
        let mut registry = DeviceRegistry::new();
        let path = registry
            .register(registration(
                1,
                3,
                "native-kfd",
                1,
                HardwareAccessClass::DriverDirect,
                100,
            ))
            .expect("a fresh device registers");
        assert_eq!(
            registry.register(registration(
                1,
                3,
                "native-kfd",
                1,
                HardwareAccessClass::DriverDirect,
                100,
            )),
            Err(DeviceError::DuplicateAdapterPath { adapter: path })
        );
    }

    #[test]
    fn a_disagreement_about_the_parent_is_recorded() {
        let mut registry = DeviceRegistry::new();
        registry
            .register(registration(
                1,
                3,
                "native-kfd",
                1,
                HardwareAccessClass::DriverDirect,
                1024,
            ))
            .expect("the parent registers");
        let mut partition = registration(
            2,
            7,
            "native-kfd",
            2,
            HardwareAccessClass::DriverDirect,
            512,
        );
        partition.parent = Some(hardware(1));
        registry
            .register(partition)
            .expect("a partition of a registered parent registers");

        // A second path to the partition that thinks it has no parent. The first record stands and
        // the disagreement is a diagnostic finding rather than a silent reparenting.
        let mut second_path =
            registration(2, 7, "portable", 3, HardwareAccessClass::PortableApi, 512);
        second_path.parent = None;
        registry
            .register(second_path)
            .expect("the second path deduplicates onto the same hardware");
        assert!(
            registry
                .conflicts()
                .iter()
                .any(|conflict| conflict.kind == ConflictKind::ParentDisagreement),
            "a second path claiming a different parent is recorded"
        );
        assert_eq!(
            registry
                .record(hardware(2))
                .map(PhysicalDeviceRecord::parent),
            Some(Some(hardware(1))),
            "the first parent stands"
        );
    }

    #[test]
    fn a_failed_path_degrades_the_device_and_does_not_remove_it() {
        // The case chapter 11.2 names: the driver-direct path faults and the portable path is
        // still there. The card stays selectable, through the live path, and the degradation is
        // reported rather than inferred from the device disappearing.
        let mut registry = DeviceRegistry::new();
        let direct = registry
            .register(registration(
                1,
                3,
                "native-kfd",
                1,
                HardwareAccessClass::DriverDirect,
                1024,
            ))
            .expect("the card registers");
        let portable = registry
            .register(registration(
                1,
                3,
                "portable",
                2,
                HardwareAccessClass::PortableApi,
                1024,
            ))
            .expect("a second path to the same card");
        registry
            .declare_default(hardware(1))
            .expect("the card is registered");
        assert_eq!(
            registry.device_health(hardware(1)),
            Ok(DeviceHealth::Healthy { live_paths: 2 })
        );

        assert_eq!(
            registry.mark_adapter_failed(&direct, PathFailure::SubmissionFault),
            Ok(DeviceHealth::Degraded {
                live_paths: 1,
                failed_paths: 1,
            })
        );
        let resolved = registry
            .resolve(
                &DeviceSelector::declared_default(),
                SelectionSource::Request,
            )
            .expect("the card is still reachable through the portable path");
        assert_eq!(resolved.adapter(), &portable);

        // Both paths gone is a different answer from "no such device": the hardware is registered
        // and unreachable.
        assert_eq!(
            registry.mark_adapter_failed(&portable, PathFailure::Unresponsive),
            Ok(DeviceHealth::Lost { failed_paths: 2 })
        );
        assert_eq!(
            registry.resolve(
                &DeviceSelector::declared_default(),
                SelectionSource::Request
            ),
            Err(DeviceError::SelectorMatchesNothing(
                SelectorRefusal::NoLiveAdapterPath
            ))
        );
        assert!(registry.record(hardware(1)).is_some(), "still registered");

        // Repair puts it back, and the health says on how many legs.
        assert_eq!(
            registry.mark_adapter_live(&direct),
            Ok(DeviceHealth::Degraded {
                live_paths: 1,
                failed_paths: 1,
            })
        );
        // Health is per hardware, so a path nobody registered has no health to report.
        let unknown = AdapterPathId::new(
            hardware(9),
            AdapterPathKind::new("native-kfd", 1).expect("canonical"),
            AdapterInstanceId::new(9).expect("nonzero"),
        );
        assert_eq!(
            registry.mark_adapter_failed(&unknown, PathFailure::DriverRejected),
            Err(DeviceError::UnknownAdapterPath { adapter: unknown })
        );
    }

    #[test]
    fn a_partition_and_its_parent_share_one_domain_and_the_sum_is_still_refused() {
        // The rule of chapter 11.2 reaching real hardware: a partition and its parent are placed in
        // one bandwidth domain instead of the partition being aggregated into the parent, and the
        // domain built out of them still refuses to add their nominal figures.
        let domain = BandwidthDomainId::new(1).expect("nonzero");
        let contention = ContentionDomainId::new(1).expect("nonzero");
        let mut registry = DeviceRegistry::new();
        let mut parent = registration(
            1,
            3,
            "native-kfd",
            1,
            HardwareAccessClass::DriverDirect,
            32 * 1024,
        );
        parent.topology_node = Some(TopologyNodeId::new(1).expect("nonzero"));
        parent.bandwidth_domains = vec![domain];
        parent.contention_domains = vec![contention];
        registry.register(parent).expect("the card registers");

        let mut partition = registration(
            2,
            7,
            "native-kfd",
            2,
            HardwareAccessClass::DriverDirect,
            16 * 1024,
        );
        partition.parent = Some(hardware(1));
        partition.topology_node = Some(TopologyNodeId::new(2).expect("nonzero"));
        partition.bandwidth_domains = vec![domain];
        partition.contention_domains = vec![contention];
        registry
            .register(partition)
            .expect("the partition registers");

        let members = registry.bandwidth_domain_members(domain);
        assert_eq!(members.len(), 2, "the partition and its parent are both in");
        assert_eq!(
            registry.devices_in_contention_domain(contention).len(),
            2,
            "and both contend on the same resource"
        );

        // The budget is still not rolled up, and the bandwidth is still not summed.
        assert_eq!(
            registry
                .record(hardware(1))
                .map(PhysicalDeviceRecord::budget_bytes),
            Some(32 * 1024)
        );
        let nominal = crate::topology::Bandwidth {
            bytes_per_second: 120_000_000_000,
            provenance: crate::topology::BandwidthProvenance::Nominal,
        };
        let shared = crate::topology::BandwidthDomain::declared(
            domain,
            crate::topology::PhysicalBandwidthResource::DeviceDram,
            members.into_iter().map(|node| (node, nominal)).collect(),
        );
        assert!(
            shared.aggregate_bandwidth().is_err(),
            "two members of one domain still have no aggregate without a model and a measurement"
        );

        // A second path that puts the same card somewhere else in the topology does not move it.
        let mut moved = registration(
            1,
            3,
            "portable",
            3,
            HardwareAccessClass::PortableApi,
            32 * 1024,
        );
        moved.topology_node = Some(TopologyNodeId::new(9).expect("nonzero"));
        registry.register(moved).expect("the second path registers");
        assert!(
            registry
                .conflicts()
                .iter()
                .any(|conflict| conflict.kind == ConflictKind::TopologyDisagreement)
        );
        assert_eq!(
            registry
                .record(hardware(1))
                .and_then(PhysicalDeviceRecord::topology_node),
            TopologyNodeId::new(1).ok()
        );
    }
}
