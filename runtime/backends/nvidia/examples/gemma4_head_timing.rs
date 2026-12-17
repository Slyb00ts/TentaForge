// =============================================================================
// File: gemma4_head_timing.rs
// Description: Times Gemma 4's tied head, the Q6_K product of E2B's 262,144-word table by 1,536 columns, at 1 to 8
//              tokens, as the rate it reads the weights at. Diagnostic: one launch at a time; a kernel's time is the
//              median of five rounds of 20 launches.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example gemma4_head_timing
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::gemma4_head::{
        HEAD_MOST_TOKENS, gemma4_q6_k_gemv, head_launch_config, q6_k_interleave,
    };
    use tenta_backend_nvidia::kernel::Target;
    use tenta_quant::Q6_K_BLOCK_BYTES;

    // rows and columns: E2B whole by default, `gemma4_head_timing <n> <k>` another shape
    let mut shape = std::env::args().skip(1).map(|a| a.parse::<u32>());
    let n = shape.next().transpose()?.unwrap_or(262_144);
    let k = shape.next().transpose()?.unwrap_or(1536);
    let e = |error: tenta_backend_nvidia::emitter::EmitError| format!("{error:?}");
    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability).ok_or("an unknown card")?;
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut seed = 0x2545_f491_u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 13) as u8
    };
    let blocks = n as usize * k as usize / 256;
    let mut plane = Vec::with_capacity(blocks * Q6_K_BLOCK_BYTES);
    for _ in 0..blocks {
        plane.extend((0..208).map(|_| byte()));
        // `d`: the half 2^-6
        plane.extend_from_slice(&0x2400_u16.to_le_bytes());
    }
    let weights = q6_k_interleave(&plane, n as usize, k as usize).ok_or("whole blocks")?;
    let wb = card.alloc(weights.len())?;
    wb.write(&weights)?;
    let most = HEAD_MOST_TOKENS as usize;
    let codes: Vec<u8> = (0..most * k as usize).map(|_| byte()).collect();
    let scales: Vec<u8> = (0..most * k as usize / 256)
        .flat_map(|_| 0x3c80_0000_u32.to_le_bytes())
        .collect();
    let sums: Vec<u8> = vec![0; most * k as usize / 16 * 4];
    let (xc, xs, xu, out) = (
        card.alloc(codes.len())?,
        card.alloc(scales.len())?,
        card.alloc(sums.len())?,
        card.alloc(most * n as usize * 4)?,
    );
    xc.write(&codes)?;
    xs.write(&scales)?;
    xu.write(&sums)?;
    println!(
        "target {target:?}; the head {n} by {k}, {:.1} MB; median us of one launch",
        weights.len() as f64 / 1e6
    );
    for tokens in 1..=HEAD_MOST_TOKENS {
        let ptx = gemma4_q6_k_gemv(target, tokens).map_err(e)?;
        let module = card.load_ptx(ptx.image.text())?;
        let function = module.function(&ptx.descriptor.name)?;
        let config = head_launch_config(k, n, tokens, tokens).ok_or("a launch")?;
        let mut samples = Vec::new();
        for _ in 0..5 {
            for round in 0..2 {
                if round == 1 {
                    start.record(None)?;
                }
                for _ in 0..20 {
                    function.launch(
                        config.grid,
                        config.block,
                        config.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&wb),
                            Arg::Ptr(&xc),
                            Arg::Ptr(&xs),
                            Arg::Ptr(&xu),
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
            "  {tokens} tokens: {micros:.1} us, {:.0} GB/s",
            weights.len() as f64 / micros / 1e3
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
