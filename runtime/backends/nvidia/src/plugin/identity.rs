// =============================================================================
// File: identity.rs
// Description: The opened device identity report (ADR-0031) of an opened card, from the PCI
//              address the driver reported for it. Pure: no I/O, no card.
// Example: identity::report_from_facts(&facts)
// =============================================================================

//! The report carries one fact: the PCI address CUDA reported for the opened card
//! (`CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID`, `_PCI_BUS_ID`, `_PCI_DEVICE_ID`). CUDA names no PCI
//! function; its own bus-id string (`cuDeviceGetPCIBusId`) always writes function 0, which is the
//! function reported here. The only encoder of the bytes is
//! [`OpenedDeviceIdentityReport::pci`]; a value that does not fit is refused, never truncated.
//!
//! The report is descriptive and never authority, ownership or permission.

use crate::plugin::card::CardFacts;
use crate::plugin::error::{NvidiaIdentityGap, NvidiaRefusal, NvidiaResult};
use tenta_device::plugin::api::OpenedDeviceIdentityReport;

/// The PCI function CUDA's bus-id string names for every card.
const CUDA_PCI_FUNCTION: u8 = 0;

/// The identity report of the card whose facts are `facts`.
pub(crate) fn report_from_facts(facts: &CardFacts) -> NvidiaResult<OpenedDeviceIdentityReport> {
    let gap = NvidiaRefusal::IdentityUnrepresentable;
    let domain = u16::try_from(facts.pci_domain).map_err(|_| gap(NvidiaIdentityGap::Domain))?;
    let bus = u8::try_from(facts.pci_bus).map_err(|_| gap(NvidiaIdentityGap::Bus))?;
    let device = u8::try_from(facts.pci_device).map_err(|_| gap(NvidiaIdentityGap::Device))?;
    OpenedDeviceIdentityReport::pci(domain, bus, device, CUDA_PCI_FUNCTION)
        .map_err(|_| gap(NvidiaIdentityGap::Device))
}
