// =============================================================================
// File: attest.rs
// Description: Attestation of the card this backend opens and the kernel it runs under, for a measurement that
//              must name the silicon it ran on. No software version is fabricated: the driver and PTX versions are
//              provenance only (ADR-0030) and are not read here.
// Example: let device = tenta_backend_nvidia::attest::attested_primary_device()?;
// =============================================================================

use std::io;

use tenta_core_types::{DeviceAttestation, PhysicalDeviceId};

/// The physical id of card `n` is `n + 1` (the ABI refuses zero); the primary card is CUDA ordinal 0.
pub const PRIMARY_PHYSICAL_DEVICE: u64 = 1;

/// The running kernel's release string.
///
/// # Errors
/// An I/O error, or an empty release.
pub fn kernel_release() -> io::Result<String> {
    #[cfg(unix)]
    let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease")?;
    // Windows has no kernel release file; the build number is provenance only (ADR-0030).
    #[cfg(windows)]
    let kernel = std::env::var("OS").unwrap_or_else(|_| String::from("windows"));
    let kernel = kernel.trim();
    if kernel.is_empty() {
        return Err(io::Error::other("kernel provenance is absent"));
    }
    Ok(kernel.to_owned())
}

/// The attested primary device: CUDA ordinal 0, opened through the driver layer.
///
/// # Errors
/// No driver library or no card, or an unreadable kernel release.
pub fn attested_primary_device() -> io::Result<DeviceAttestation> {
    kernel_release()?;
    let driver = crate::driver::Driver::load().map_err(|e| io::Error::other(e.to_string()))?;
    if driver
        .device_count()
        .map_err(|e| io::Error::other(e.to_string()))?
        == 0
    {
        return Err(io::Error::other("the CUDA driver reports no card"));
    }
    let device = PhysicalDeviceId::new(PRIMARY_PHYSICAL_DEVICE)
        .map_err(|e| io::Error::other(e.to_string()))?;
    Ok(tenta_core_types::attest_executing_device!(device))
}

/// The attestation of the card whose physical id is `physical` (CUDA ordinal `physical - 1`), for a replica
/// loaded on that card.
///
/// # Errors
/// No driver library, a zero id, or an ordinal past the cards the driver reports.
pub fn attested_card(physical: u64) -> io::Result<DeviceAttestation> {
    kernel_release()?;
    let driver = crate::driver::Driver::load().map_err(|e| io::Error::other(e.to_string()))?;
    let count = driver
        .device_count()
        .map_err(|e| io::Error::other(e.to_string()))?;
    if physical == 0 || physical > u64::from(count) {
        return Err(io::Error::other(format!(
            "card {physical} is not one of the {count} cards the CUDA driver reports"
        )));
    }
    let device = PhysicalDeviceId::new(physical).map_err(|e| io::Error::other(e.to_string()))?;
    Ok(tenta_core_types::attest_executing_device!(device))
}

/// **The target of card `ordinal`** (CUDA ordinal, as the visible devices number them), spelt `sm_<major><minor>`
/// (`sm_86` for a 3090), read from the driver without opening the card: what a span's plan holds a group to, one
/// target a group.
///
/// # Errors
/// No driver library, or an ordinal the driver does not know.
pub fn card_target(ordinal: u32) -> io::Result<String> {
    let driver = crate::driver::Driver::load().map_err(|e| io::Error::other(e.to_string()))?;
    let (major, minor) = driver
        .compute_capability(ordinal)
        .map_err(|e| io::Error::other(e.to_string()))?;
    Ok(format!("sm_{major}{minor}"))
}
