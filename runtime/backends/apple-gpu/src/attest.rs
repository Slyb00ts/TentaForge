// =============================================================================
// File: attest.rs
// Description: The one place this backend says which Metal device it executed on, read off the
//              system default device rather than taken as an argument, and the host stamp a
//              measurement on it is provenanced with.
// Example: let attested = tenta_backend_apple_gpu::attest::attested_primary_device()?;
// =============================================================================

//! `ADR-0005` §4a admits a number into the gate matrix only when its production label was struck on
//! a device that attested itself, through `tenta_core_types::attest_executing_device!`, which
//! expands only in a backend crate. This is the Metal twin of `tenta_backend_amd::attest`: the
//! identity is **read**, the `registryID` of the system default Metal device — the device this
//! plugin opens for every load and step (`hosting::default_physical_device`, the ordinal
//! `open_device` is asked for) — never supplied by a caller.

use std::io;
use tenta_core_types::{DeviceAttestation, PhysicalDeviceId};

/// **The Metal device this process's steps run on, attested.** On a host with no Metal device the
/// open fails and there is no attestation to be had, which keeps a run on a bare seat off the
/// production measured path.
///
/// # Errors
///
/// No Metal device, or a `registryID` of zero (which `PhysicalDeviceId` cannot carry).
pub fn attested_primary_device() -> io::Result<DeviceAttestation> {
    let registry = crate::hosting::default_physical_device().map_err(io::Error::other)?;
    let device = PhysicalDeviceId::new(registry).map_err(|error| {
        io::Error::other(format!(
            "registryID {registry:#x} is not a hardware identity this record can carry: {error}"
        ))
    })?;
    Ok(tenta_core_types::attest_executing_device!(device))
}

/// **The Darwin kernel release this process runs on** (`kern.osrelease`), as a measurement is
/// stamped with it: provenance only (ADR-0030). `None` off macOS or where the kernel says nothing.
#[must_use]
pub fn kernel_release() -> Option<String> {
    crate::platform::kernel_release()
}
