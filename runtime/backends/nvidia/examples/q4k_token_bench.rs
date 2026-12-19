// =============================================================================
// File: q4k_token_bench.rs
// Description: Times Muse Glimmer's trained product (one-run Q4_K weights against per-token int8 activations,
//              `q4k_token_gemm`) at its tilings, the per-token quantiser and the fused sandwich-norm and SwiGLU
//              quantisers on the card's target at a shape (default Muse's fused gate and up, 39,936 rows of 6,656,
//              2,048 tokens). Diagnostic.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example q4k_token_bench -- 39936 6656 2048
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::q4k_token_gemm::{
        TOKEN_ROW_MOST, TokenGate, TokenNorm, fused_launch_config, q4k_token_gemm,
        q4k_token_quantize, quantize_launch_config, repack_q4k_runs, tile_launch_config,
        token_gate_quantize, token_norm_quantize,
    };
    use tenta_backend_nvidia::kernel::Target;
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let (n, k, m) = (
        args.first().copied().unwrap_or(39936),
        args.get(1).copied().unwrap_or(6656),
        args.get(2).copied().unwrap_or(2048),
    );
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let t = if card.info().compute_capability.0 == 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let x: Vec<u8> = (0..m * k)
        .flat_map(|_| (((next() >> 40) as f32 / (1u64 << 24) as f32) - 0.5).to_le_bytes())
        .collect();
    let xd = card.alloc(x.len())?;
    xd.write(&x)?;
    let quant = q4k_token_quantize(t).map_err(e)?;
    let qm = card.load_ptx(quant.image.text())?;
    let qf = qm.function(&quant.descriptor.name)?;
    let (xq, xa, xs) = (
        card.alloc(m * k)?,
        card.alloc(m * k / 256 * 4)?,
        card.alloc(m * 4)?,
    );
    let qc = quantize_launch_config(k as u32, m as u32).map_err(|x| format!("{x:?}"))?;
    let quantise = || {
        qf.launch(
            qc.grid,
            qc.block,
            0,
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&xq),
                Arg::Ptr(&xa),
                Arg::Ptr(&xs),
                Arg::U32(k as u32),
                Arg::U32(m as u32),
            ],
            None,
        )
    };
    quantise()?;
    card.synchronize()?;
    let reps = 20;
    let started = Instant::now();
    for _ in 0..reps {
        quantise()?;
    }
    card.synchronize()?;
    println!(
        "quantiser {k} x {m}: {:.1} us",
        started.elapsed().as_secs_f64() / f64::from(reps) * 1e6
    );
    // the fused quantisers over rows of K: the sandwich (x = u = the row, its gains ones) and the SwiGLU (g = v = the row)
    if k <= TOKEN_ROW_MOST as usize {
        let ones = card.alloc(k * 4)?;
        ones.write(
            &vec![1.0f32; k]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let fc = fused_launch_config(k as u32, m as u32).map_err(|x| format!("{x:?}"))?;
        let norm = token_norm_quantize(t, TokenNorm::Sandwich).map_err(e)?;
        let gate = token_gate_quantize(t, TokenGate::Silu).map_err(e)?;
        let (nm, gm) = (
            card.load_ptx(norm.image.text())?,
            card.load_ptx(gate.image.text())?,
        );
        let (nf, gf) = (
            nm.function(&norm.descriptor.name)?,
            gm.function(&gate.descriptor.name)?,
        );
        let eps = 1e-5f32.to_bits();
        let sandwich = || {
            nf.launch(
                fc.grid,
                fc.block,
                fc.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&xd),
                    Arg::Ptr(&xd),
                    Arg::Ptr(&ones),
                    Arg::Ptr(&ones),
                    Arg::Ptr(&xq),
                    Arg::Ptr(&xa),
                    Arg::Ptr(&xs),
                    Arg::U32(k as u32),
                    Arg::U32(eps),
                    Arg::U32(eps),
                ],
                None,
            )
        };
        let swiglu = || {
            gf.launch(
                fc.grid,
                fc.block,
                fc.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&xd),
                    Arg::Ptr(&xd),
                    Arg::Ptr(&xq),
                    Arg::Ptr(&xa),
                    Arg::Ptr(&xs),
                    Arg::U32(k as u32),
                    Arg::U32(k as u32),
                    Arg::U32(k as u32),
                ],
                None,
            )
        };
        for (name, launch) in [
            ("sandwich norm", &sandwich as &dyn Fn() -> Result<(), _>),
            ("swiglu", &swiglu),
        ] {
            launch()?;
            card.synchronize()?;
            let started = Instant::now();
            for _ in 0..reps {
                launch()?;
            }
            card.synchronize()?;
            println!(
                "{name} quantiser {k} x {m}: {:.1} us",
                started.elapsed().as_secs_f64() / f64::from(reps) * 1e6
            );
        }
    }
    // a one-run plane: every block's sub-scales 1, its sub-mins one value
    let mut raw = vec![0u8; n * (k / 256) * 144];
    for block in raw.as_chunks_mut::<144>().0 {
        let mv = (next() % 64) as u8;
        block[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
        for j in 0..4 {
            block[4 + j] = 1;
            block[8 + j] = (mv & 63) | ((mv >> 4) << 6);
            block[12 + j] = 1 | ((mv & 0x0f) << 4);
        }
        for byte in &mut block[16..] {
            *byte = (next() >> 40) as u8;
        }
    }
    let wd = card.alloc(n * (k / 256) * 2176)?;
    wd.write(&repack_q4k_runs(&raw, n, k).map_err(|x| format!("{x:?}"))?)?;
    let out = card.alloc(m * n * 4)?;
    let tilings: &[(u32, usize)] = if m <= 32 {
        &[(1, 1), (2, 1), (4, 1), (8, 1), (2, 2), (4, 2), (4, 4)]
    } else {
        &[(2, 4), (4, 4), (4, 8), (8, 4), (8, 8)]
    };
    for &(rt, groups) in tilings {
        let Ok(cfg) = tile_launch_config(k as u32, n as u32, m as u32, rt, groups) else {
            continue;
        };
        let tile = q4k_token_gemm(t, rt, groups).map_err(e)?;
        let tm = card.load_ptx(tile.image.text())?;
        let tf = tm.function(&tile.descriptor.name)?;
        let run = || {
            tf.launch(
                cfg.grid,
                cfg.block,
                cfg.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&wd),
                    Arg::Ptr(&xq),
                    Arg::Ptr(&xa),
                    Arg::Ptr(&xs),
                    Arg::Ptr(&out),
                    Arg::U32(k as u32),
                    Arg::U32(n as u32),
                    Arg::U32(m as u32),
                ],
                None,
            )
        };
        run()?;
        card.synchronize()?;
        let started = Instant::now();
        for _ in 0..reps {
            run()?;
        }
        card.synchronize()?;
        let each = started.elapsed().as_secs_f64() / f64::from(reps);
        println!(
            "q4k_token r{rt}_g{groups}: {n} rows of {k}, {m} tokens: {:.1} us, {:.1} TOP/s, weights {:.0} GB/s",
            each * 1e6,
            2.0 * (n * k * m) as f64 / each / 1e12,
            (n * k / 256 * 136) as f64 / each / 1e9
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
