// =============================================================================
// File: gemma4_projection_timing.rs
// Description: Times Gemma 4's F16 per-layer projection on E2B's shape (8,960 rows of 1,536 columns) at 1 to 8 tokens and
//              every build of lanes and rows a thread, as the rate it reads the weights at; `*` marks the build the
//              table runs. Diagnostic: one launch at a time, the weights rotated over copies
//              past the card's L2; a kernel's time is the median of five rounds of 20 launches.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example gemma4_projection_timing
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::gemma4_projection::{
        GEMV_LANES, GEMV_MOST_ROWS, PROJECTION_MOST_TOKENS, gemma4_f16_gemv, gemv_build,
        gemv_launch_config,
    };
    use tenta_backend_nvidia::kernel::Target;

    let (n, k) = (8960_u32, 1536_u32);
    let e = |error: tenta_backend_nvidia::emitter::EmitError| format!("{error:?}");
    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability).ok_or("an unknown card")?;
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut seed = 0x2545_f491_u32;
    let mut half = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // a half between 2^-8 and 2^-1 of either sign
        ((seed >> 31) << 15 | (7 + (seed >> 12) % 7) << 10 | (seed & 0x3ff)) as u16
    };
    let bytes = n as usize * k as usize * 2;
    // copies of the weights past 64 MB, so a launch reads them from memory
    let copies = (64 << 20) / bytes + 2;
    let mut planes = Vec::new();
    for _ in 0..copies {
        let plane: Vec<u8> = (0..n as usize * k as usize)
            .flat_map(|_| half().to_le_bytes())
            .collect();
        let buffer = card.alloc(plane.len())?;
        buffer.write(&plane)?;
        planes.push(buffer);
    }
    let most = PROJECTION_MOST_TOKENS as usize;
    let x: Vec<u8> = (0..most * k as usize)
        .flat_map(|i| (1.0_f32 / (1 + i % 7) as f32).to_le_bytes())
        .collect();
    let (xb, out) = (card.alloc(x.len())?, card.alloc(most * n as usize * 4)?);
    xb.write(&x)?;
    println!(
        "target {target:?}; the projection {n} by {k}, {:.1} MB; median us of one launch",
        bytes as f64 / 1e6
    );
    for (tokens, lanes, rows) in (1..=PROJECTION_MOST_TOKENS)
        .flat_map(|t| GEMV_LANES.map(move |l| (t, l)))
        .flat_map(|(t, l)| (1..=GEMV_MOST_ROWS).map(move |r| (t, l, r)))
    {
        let ptx = gemma4_f16_gemv(target, tokens, lanes, rows).map_err(e)?;
        let module = card.load_ptx(ptx.image.text())?;
        let function = module.function(&ptx.descriptor.name)?;
        let config = gemv_launch_config(k, n, tokens, tokens, lanes, rows).ok_or("a launch")?;
        let mut samples = Vec::new();
        for _ in 0..5 {
            for round in 0..2 {
                if round == 1 {
                    start.record(None)?;
                }
                for launch in 0..20 {
                    function.launch(
                        config.grid,
                        config.block,
                        config.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&planes[launch % planes.len()]),
                            Arg::Ptr(&xb),
                            Arg::Ptr(&out),
                            Arg::U32(k),
                            Arg::U32(n),
                            Arg::U32(tokens),
                        ],
                        None,
                    )?;
                }
            }
            stop.record(None)?;
            stop.synchronize()?;
            samples.push(f64::from(stop.elapsed_ms_since(&start)?) * 50.0);
        }
        samples.sort_by(f64::total_cmp);
        let micros = samples[2];
        println!(
            "{} {tokens} tokens, {lanes} lanes and {rows} rows a thread: {micros:.1} us, {:.0} GB/s ({} registers, {} local bytes)",
            if gemv_build(target, tokens) == Some((lanes, rows)) {
                "*"
            } else {
                " "
            },
            bytes as f64 / micros / 1e3,
            function.attributes()?.registers,
            function.attributes()?.local_bytes
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
