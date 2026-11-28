// =============================================================================
// File: identity.rs
// Description: The opened device identity report (ADR-0031) of a retained native context, derived
//              from its validated profile. Pure: no I/O, no device, no environment.
// Example: identity::report_from_profile(context.profile(), opened.physical)
// =============================================================================

//! The report carries one fact: the **validated BDF** of the retained context. That BDF is the
//! compiled card selection which the probe and `discovery::validate` checked against sysfs and the
//! KFD topology before the context existed; it is not an independently observed address.
//!
//! This module defines no PCI type and no text parser. The only parser is
//! [`crate::discovery::PciAddress::parse`], and the only encoder of the report bytes is
//! [`OpenedDeviceIdentityReport::pci`] in the device crate.
//!
//! What it reads of a [`TargetProfile`] is exactly `gpu_id`, `render_device_matches_bdf`, `bdf`,
//! `domain` and `location_id`. Software versions (kernel release, KFD version, firmware) are not read
//! (ADR-0030), and no kernel-assigned number is compared with a remembered constant (ADR-0030 point
//! 6): `gpu_id` is compared only with the value this process recorded when the handle was opened,
//! and `domain`/`location_id` only with the encoding of the retained BDF. None of them is reported.
//!
//! The report is never authority, ownership or permission. It is exactly as trustworthy as this
//! plugin.

use crate::discovery::{PciAddress, TargetProfile};
use crate::plugin::error::{
    AmdPluginRefusal, AmdPluginResult, IdentityInconsistency, IdentityUnavailable,
};
use tenta_device::plugin::api::OpenedDeviceIdentityReport;

/// The opened identity report of a retained context whose profile is `profile`, for a handle that
/// was opened on the KFD `gpu_id` `opened_physical`.
///
/// In this order, so an ordinary `INVALID` never masks a broken invariant:
///
/// 1. the profile's `gpu_id` is the recorded `opened_physical`, else
///    [`IdentityInconsistency::ContextIsNotTheOpenedDevice`];
/// 2. the render node belongs to the BDF, else [`IdentityInconsistency::RenderNodeNotBdf`];
/// 3. the BDF parses, else [`IdentityInconsistency::MalformedRetainedBdf`];
/// 4. the topology `domain` and `location_id` are the BDF's encoding, else
///    [`IdentityInconsistency::TopologyAddressDisagreesWithBdf`] with the profile's values;
/// 5. the domain fits the 16 bits of report version 1, else
///    [`IdentityUnavailable::DomainNotRepresentable`] (never truncated);
/// 6. the device crate encodes the address. It cannot refuse a parsed address; if it did, the
///    retained BDF is treated as malformed rather than unwrapped.
///
/// Inconsistencies cross as `DEVICE_LOST`, unavailability as `INVALID`.
pub fn report_from_profile(
    profile: &TargetProfile,
    opened_physical: u64,
) -> AmdPluginResult<OpenedDeviceIdentityReport> {
    let inconsistent = AmdPluginRefusal::OpenedIdentityInconsistent;
    let context = u64::from(profile.gpu_id);
    if context != opened_physical {
        return Err(inconsistent(
            IdentityInconsistency::ContextIsNotTheOpenedDevice {
                opened: opened_physical,
                context,
            },
        ));
    }
    if !profile.render_device_matches_bdf {
        return Err(inconsistent(IdentityInconsistency::RenderNodeNotBdf));
    }
    let Some(address) = PciAddress::parse(&profile.bdf) else {
        return Err(inconsistent(IdentityInconsistency::MalformedRetainedBdf));
    };
    if profile.domain != address.domain() || profile.location_id != address.kfd_location_id() {
        return Err(inconsistent(
            IdentityInconsistency::TopologyAddressDisagreesWithBdf {
                domain: profile.domain,
                location: profile.location_id,
            },
        ));
    }
    let Ok(domain) = u16::try_from(address.domain()) else {
        return Err(AmdPluginRefusal::OpenedIdentityUnavailable(
            IdentityUnavailable::DomainNotRepresentable,
        ));
    };
    OpenedDeviceIdentityReport::pci(domain, address.bus(), address.device(), address.function())
        .map_err(|_| inconsistent(IdentityInconsistency::MalformedRetainedBdf))
}
