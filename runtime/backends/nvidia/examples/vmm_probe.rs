// =============================================================================
// File: vmm_probe.rs
// Description: Probe of the driver's virtual memory API on one card (ADR-0067 step 4, the growable pool): the granule,
//              a reservation larger than the card, physical granules mapped into it and given back (the card's free
//              memory moves by exactly what was mapped), the bytes written to a mapped range read back, a mapped
//              granule zeroed, and a map that the card cannot supply refused with nothing left mapped.
// Example: cargo run --release -p tenta-backend-nvidia --example vmm_probe
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::driver::Driver;

    // `cuMemGetInfo` on a unified-memory device is the host's available memory (page cache and other processes move it by
    // tens of MiB between two readings, measured on the GB10), so the readings taken after an unmap use this bound.
    const NOISE: u64 = 256 << 20;
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let granule = card.growable_granule()?;
    let total = card.info().total_memory as usize;
    println!(
        "card {} granule {} bytes, total {total}",
        card.info().name,
        granule
    );
    let mut failures = 0;
    let mut check = |name: &str, ok: bool| {
        println!("{} {name}", if ok { "ok  " } else { "FAIL" });
        if !ok {
            failures += 1;
        }
    };

    // a reservation twice the card's memory: address space only, nothing mapped
    let mut buffer = card.reserve_growable(total * 2, 16 * granule)?;
    check(
        "reserved twice the card, nothing mapped",
        buffer.mapped_bytes() == 0,
    );

    let before = card.free_memory()?;
    let started = Instant::now();
    let mapped = buffer.map(0, 1 << 30)?;
    let took = started.elapsed();
    let after = card.free_memory()?;
    println!(
        "mapped {mapped} bytes in {took:?}; the card's free memory moved {} bytes",
        before.saturating_sub(after)
    );
    check(
        "1 GiB mapped",
        mapped == 1 << 30 && buffer.is_mapped(0, 1 << 30),
    );
    check(
        "the free memory fell by what was mapped (within 64 MiB)",
        before.saturating_sub(after).abs_diff(mapped as u64) < (64 << 20),
    );
    check(
        "mapping a mapped range maps nothing",
        buffer.map(0, 1 << 20)? == 0,
    );

    // bytes written inside a mapped range read back; a granule mapped later is zero
    let view = buffer.buffer();
    let piece = view.alias(granule + 4096, 4096)?;
    let pattern: Vec<u8> = (0..4096).map(|i| (i * 7 + 3) as u8).collect();
    piece.write(&pattern)?;
    let mut back = vec![0u8; 4096];
    piece.read(&mut back)?;
    check("a write to a mapped range reads back", back == pattern);

    let freed = buffer.unmap(0, 1 << 30)?;
    let freed_free = card.free_memory()?;
    check(
        "unmap gave the whole GiB back",
        freed == 1 << 30 && buffer.mapped_bytes() == 0,
    );
    check(
        "the free memory rose by what was unmapped (within 256 MiB)",
        freed_free.saturating_sub(after).abs_diff(freed as u64) < NOISE,
    );

    // a granule used and unmapped is mapped again zeroed
    buffer.map(0, granule)?;
    let again = buffer.buffer().alias(4096, 4096)?;
    let mut zero = vec![1u8; 4096];
    again.read(&mut zero)?;
    check(
        "a remapped granule reads zero",
        zero.iter().all(|b| *b == 0),
    );
    buffer.unmap(0, granule)?;

    // the sparse pattern a pool of pages uses: every 8th granule of 256
    let started = Instant::now();
    for g in (0..256).step_by(8) {
        buffer.map(g * granule, granule)?;
    }
    println!("32 scattered granules mapped in {:?}", started.elapsed());
    check(
        "scattered granules are mapped alone",
        buffer.mapped_bytes() == 32 * granule,
    );
    check("a hole is not mapped", !buffer.is_mapped(granule, granule));
    for g in (0..256).step_by(8) {
        buffer.unmap(g * granule, granule)?;
    }
    check("scattered granules given back", buffer.mapped_bytes() == 0);

    // more than the card holds: refused, and nothing stays mapped
    let refused = buffer.map(0, total + (1 << 30)).is_err();
    check("a map past the card's memory is refused", refused);
    check("and leaves nothing mapped", buffer.mapped_bytes() == 0);
    let settled = card.free_memory()?;
    check(
        "and the free memory is back (within 256 MiB)",
        settled.abs_diff(before) < NOISE,
    );

    drop(buffer);
    if failures > 0 {
        return Err(format!("{failures} checks failed").into());
    }
    println!("vmm probe passes");
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {
    println!("no CUDA driver on this platform");
}
