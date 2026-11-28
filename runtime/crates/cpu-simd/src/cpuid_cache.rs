// =============================================================================
// File: cpuid_cache.rs
// Description: The first-level data cache and the second-level cache of the core this thread runs on, from the CPUID cache-parameter leaves (4 on Intel, 0x8000001D on AMD), for x86-64 hosts that publish no sysfs cache description (Windows).
// Example: if let Some((l1, l2)) = tenta_cpu_simd::cpuid_cache::core_cache_sizes() { /* tile for l1, l2 */ }
// =============================================================================

//! Sizes only, in bytes; no kernel's bits depend on them (they choose a tile shape, and every tile gives each output the same ordered sum). The leaf is
//! asked for the core the calling thread runs on; on a hybrid processor the thread may sit on a core with a smaller cache than another's, which only makes
//! a tile a little too large or small.
#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::__cpuid_count;

/// One cache of the enumeration: `(level, kind, bytes)` with kind 1 data, 2 instruction, 3 unified.
fn parameters(leaf: u32, index: u32) -> Option<(u32, u32, usize)> {
    // SAFETY: `CPUID` exists on every x86-64 processor, and a sub-leaf past the last cache answers type 0, which ends the enumeration.
    #[allow(unused_unsafe)]
    let regs = unsafe { __cpuid_count(leaf, index) };
    let kind = regs.eax & 0x1f;
    if kind == 0 {
        return None;
    }
    let level = (regs.eax >> 5) & 0x7;
    let ways = ((regs.ebx >> 22) & 0x3ff) as usize + 1;
    let partitions = ((regs.ebx >> 12) & 0x3ff) as usize + 1;
    let line = (regs.ebx & 0xfff) as usize + 1;
    let sets = regs.ecx as usize + 1;
    Some((level, kind, ways * partitions * line * sets))
}

/// The processor's vendor and the highest standard and extended leaves it implements.
fn vendor_and_limits() -> ([u8; 12], u32, u32) {
    // SAFETY: leaf 0 is defined on every x86-64 processor.
    #[allow(unused_unsafe)]
    let base = unsafe { __cpuid_count(0, 0) };
    // SAFETY: leaf `0x80000000` is defined on every x86-64 processor and answers the highest extended leaf.
    #[allow(unused_unsafe)]
    let extended = unsafe { __cpuid_count(0x8000_0000, 0) };
    let mut vendor = [0_u8; 12];
    for (slot, word) in vendor
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip([base.ebx, base.edx, base.ecx])
    {
        *slot = word.to_le_bytes();
    }
    (vendor, base.eax, extended.eax)
}

/// The data (or unified) cache sizes `(level 1 data, level 2)` of this core, in bytes, or `None` where the processor publishes no cache parameters or
/// one of the two levels is missing.
#[must_use]
pub fn core_cache_sizes() -> Option<(usize, usize)> {
    let (vendor, standard, extended) = vendor_and_limits();
    let amd = matches!(&vendor, b"AuthenticAMD" | b"HygonGenuine");
    let leaf = if amd && extended >= 0x8000_001D {
        0x8000_001D
    } else if !amd && standard >= 4 {
        4
    } else {
        return None;
    };
    let (mut l1, mut l2) = (None, None);
    for index in 0..16 {
        let Some((level, kind, bytes)) = parameters(leaf, index) else {
            break;
        };
        match (level, kind) {
            (1, 1) => l1 = Some(bytes),
            (2, 1 | 3) => l2 = Some(bytes),
            _ => {}
        }
    }
    l1.zip(l2).filter(|(a, b)| *a > 0 && *b >= *a)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The enumeration answers sane sizes on the machine running the test: a power-of-two-ish first-level data cache of 8 KiB to 1 MiB, a second level at least as large.
    #[test]
    fn this_core_reports_plausible_caches() {
        let Some((l1, l2)) = core_cache_sizes() else {
            return;
        };
        assert!((8 << 10..=1 << 20).contains(&l1), "{l1}");
        assert!((l1..=64 << 20).contains(&l2), "{l2}");
    }
}
