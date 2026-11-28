// =============================================================================
// File: attest.rs
// Description: Attestation of this backend's opened host adapter and real CPU/kernel provenance, with no fabricated GPU software fields.
// Example: let device = tenta_backend_cpu::attest::attested_primary_device()?;
// =============================================================================

use std::io;
use tenta_core_types::{DeviceAttestation, PhysicalDeviceId};

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn facts() -> io::Result<(String, String)> {
    let cpu = std::fs::read_to_string("/proc/cpuinfo")?;
    if !names_a_processor(&cpu) {
        return Err(io::Error::other("CPU model provenance is absent"));
    }
    let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease")?;
    if kernel.trim().is_empty() {
        return Err(io::Error::other("CPU kernel provenance is absent"));
    }
    Ok((cpu, kernel.trim().to_owned()))
}

/// **Whether `/proc/cpuinfo` names the processor**: x86 kernels write a `model name` line; arm64
/// kernels write none and name it by `CPU implementer` and `CPU part` (an NVIDIA GB10 and an Ampere
/// box report only those), so either form is the processor's provenance.
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn names_a_processor(cpuinfo: &str) -> bool {
    let has = |wanted: &str| {
        cpuinfo.lines().any(|line| {
            line.split_once(':')
                .is_some_and(|(key, value)| key.trim() == wanted && !value.trim().is_empty())
        })
    };
    has("model name") || (has("CPU implementer") && has("CPU part"))
}

#[cfg(all(test, not(any(target_os = "macos", target_os = "windows"))))]
mod tests {
    #[test]
    fn x86_and_arm64_cpuinfo_both_name_the_processor() {
        let x86 = "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD Ryzen 9 9950X\n";
        let arm64 = "processor\t: 0\nBogoMIPS\t: 2000.00\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU part\t: 0xd85\n";
        assert!(super::names_a_processor(x86));
        assert!(super::names_a_processor(arm64));
        assert!(!super::names_a_processor(
            "processor\t: 0\nCPU part\t: 0xd85\n"
        ));
        assert!(!super::names_a_processor("model name\t: \n"));
    }
}

/// The same two facts on Windows: the processor's brand string (`CPUID`) and the system version (`RtlGetVersion`).
#[cfg(target_os = "windows")]
fn facts() -> io::Result<(String, String)> {
    let cpu = crate::ffi::windows::processor_name()
        .ok_or_else(|| io::Error::other("CPU model provenance is absent"))?;
    let kernel = crate::ffi::windows::version()
        .ok_or_else(|| io::Error::other("CPU kernel provenance is absent"))?;
    Ok((cpu, kernel))
}

/// The same two facts on macOS: the processor's brand string and the Darwin kernel release.
#[cfg(target_os = "macos")]
fn facts() -> io::Result<(String, String)> {
    use crate::ffi::darwin::sysctl_string;
    let cpu = sysctl_string(c"machdep.cpu.brand_string")
        .filter(|brand| !brand.trim().is_empty())
        .ok_or_else(|| io::Error::other("CPU model provenance is absent"))?;
    let kernel = sysctl_string(c"kern.osrelease")
        .filter(|release| !release.trim().is_empty())
        .ok_or_else(|| io::Error::other("CPU kernel provenance is absent"))?;
    Ok((cpu, kernel.trim().to_owned()))
}

/// **The memory the operating system says is available now**, in bytes (`MemAvailable`; on Windows the physical-memory counters), or `None` where it says nothing: the reading
/// the host's resident-budget check of a decoder falls back to where `/proc/meminfo` does not exist.
#[must_use]
pub fn available_memory() -> Option<u64> {
    crate::placement::PlacementFigures::read().available
}

pub fn kernel_release() -> io::Result<String> {
    facts().map(|(_, kernel)| kernel)
}

pub fn attested_primary_device() -> io::Result<DeviceAttestation> {
    facts()?;
    let device = PhysicalDeviceId::new(crate::executor::CPU_PHYSICAL_DEVICE)
        .map_err(|e| io::Error::other(e.to_string()))?;
    Ok(tenta_core_types::attest_executing_device!(device))
}
