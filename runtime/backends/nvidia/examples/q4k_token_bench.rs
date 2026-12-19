// =============================================================================
// File: q4k_token_bench.rs
// Description: Times Muse Glimmer's trained product (one-run Q4_K weights against per-token int8 activations,
//              `q4k_token_gemm`) at its tilings, the per-token quantiser and the fused sandwich-norm and sigmoid-gate
//              quantisers, the tile's gated epilogues (SwiGLU over the plane's halves, the sigmoid gate) and the
//              quantiser of a known maximum on the card's target at a shape (default Muse's fused gate and up, 39,936
//              rows of 6,656, 2,048 tokens). Diagnostic.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example q4k_token_bench -- 39936 6656 2048
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver, DriverError};
    use tenta_backend_nvidia::emitter::kernels::q4k_token_gemm::{
        TOKEN_ROW_MOST, TileEpilogue, TileInput, TokenNorm, fused_launch_config,
        known_quantize_launch_config, q4k_token_gemm, q4k_token_quantize, q4k_token_quantize_known,
        quantize_launch_config, repack_q4k_runs, tile_launch_config, token_norm_quantize,
        token_sigmoid_gate_quantize,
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
    let reps = 20;
    // Each kernel is timed on the card, by events around its launches queued behind a padding of quantisations (about a
    // millisecond), so a short kernel is measured as a graph runs it, not at the rate the host launches it.
    let (pad_m, pad_k) = (4096usize, 6656usize);
    let (pad_x, pad_q, pad_a, pad_s) = (
        card.alloc(pad_m * pad_k * 4)?,
        card.alloc(pad_m * pad_k)?,
        card.alloc(pad_m * pad_k / 256 * 4)?,
        card.alloc(pad_m * 4)?,
    );
    pad_x.fill(0)?;
    let pc = quantize_launch_config(pad_k as u32, pad_m as u32).map_err(|x| format!("{x:?}"))?;
    let (start, end) = (card.create_event()?, card.create_event()?);
    let each =
        |launch: &dyn Fn() -> Result<(), DriverError>| -> Result<f64, Box<dyn std::error::Error>> {
            launch()?;
            card.synchronize()?;
            for _ in 0..3 {
                qf.launch(
                    pc.grid,
                    pc.block,
                    0,
                    &[
                        Arg::Ptr(&pad_x),
                        Arg::Ptr(&pad_q),
                        Arg::Ptr(&pad_a),
                        Arg::Ptr(&pad_s),
                        Arg::U32(pad_k as u32),
                        Arg::U32(pad_m as u32),
                    ],
                    None,
                )?;
            }
            start.record(None)?;
            for _ in 0..reps {
                launch()?;
            }
            end.record(None)?;
            end.synchronize()?;
            Ok(f64::from(end.elapsed_ms_since(&start)?) / 1e3 / f64::from(reps))
        };
    println!("quantiser {k} x {m}: {:.1} us", each(&quantise)? * 1e6);
    // the fused quantisers over rows of K: the sandwich (x = u = the row, its gains ones) and the sigmoid gate (g = v = the row)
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
        let gate = token_sigmoid_gate_quantize(t).map_err(e)?;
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
        let sigmoid = || {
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
            ("sigmoid gate", &sigmoid),
        ] {
            println!("{name} quantiser {k} x {m}: {:.1} us", each(launch)? * 1e6);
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
    let (out, v, words) = (
        card.alloc(m * n * 4)?,
        card.alloc(m * n * 4)?,
        card.alloc(m * 4)?,
    );
    words.fill(0)?;
    // the rows' maxima for the tile that reads the rows: every token's word 0.5
    let xmax = card.alloc(m * 4)?;
    xmax.write(&0.5f32.to_bits().to_le_bytes().repeat(m))?;
    let tilings: &[(u32, usize)] = if m <= 32 {
        &[(1, 1), (2, 1), (4, 1), (8, 1), (2, 2), (4, 2), (4, 4)]
    } else {
        &[(2, 4), (4, 4), (4, 8), (8, 4), (8, 8)]
    };
    for (&(rt, groups), (epilogue, input)) in tilings.iter().flat_map(|tiling| {
        [
            (TileEpilogue::Plain, TileInput::Codes),
            (TileEpilogue::Plain, TileInput::Rows),
            (TileEpilogue::Silu, TileInput::Codes),
            (TileEpilogue::Sigmoid, TileInput::Codes),
        ]
        .map(|form| (tiling, form))
    }) {
        let Ok(cfg) = tile_launch_config(k as u32, n as u32, m as u32, rt, groups, input) else {
            continue;
        };
        let tile = q4k_token_gemm(t, rt, groups, epilogue, input).map_err(e)?;
        let tm = card.load_ptx(tile.image.text())?;
        let tf = tm.function(&tile.descriptor.name)?;
        let run = || {
            let mut list = vec![Arg::Ptr(&wd)];
            match input {
                TileInput::Codes => list.extend([Arg::Ptr(&xq), Arg::Ptr(&xa), Arg::Ptr(&xs)]),
                TileInput::Rows => list.extend([Arg::Ptr(&xd), Arg::Ptr(&xmax)]),
            }
            list.push(Arg::Ptr(&out));
            if epilogue != TileEpilogue::Plain {
                list.extend([Arg::Ptr(&v), Arg::Ptr(&words)]);
            }
            list.extend([Arg::U32(k as u32), Arg::U32(n as u32), Arg::U32(m as u32)]);
            tf.launch(cfg.grid, cfg.block, cfg.dynamic_shared_bytes, &list, None)
        };
        let each = each(&run)?;
        println!(
            "q4k_token r{rt}_g{groups} {epilogue:?} {input:?}: {n} rows of {k}, {m} tokens: {:.1} us, {:.1} TOP/s, weights {:.0} GB/s",
            each * 1e6,
            2.0 * (n * k * m) as f64 / each / 1e12,
            (n * k / 256 * 136) as f64 / each / 1e9
        );
    }
    // the quantiser of a known maximum over the SwiGLU's rows (N / 2) and the sigmoid gate's (N)
    let known = q4k_token_quantize_known(t).map_err(e)?;
    let km = card.load_ptx(known.image.text())?;
    let kf = km.function(&known.descriptor.name)?;
    for w in [n / 2, n] {
        let Ok(cfg) = known_quantize_launch_config(w as u32, m as u32) else {
            continue;
        };
        let (gq, ga) = (card.alloc(m * w)?, card.alloc(m * w / 256 * 4)?);
        let run = || {
            kf.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&out),
                    Arg::Ptr(&words),
                    Arg::Ptr(&gq),
                    Arg::Ptr(&ga),
                    Arg::Ptr(&xs),
                    Arg::U32(w as u32),
                    Arg::U32(m as u32),
                ],
                None,
            )
        };
        println!(
            "known-maximum quantiser {w} x {m}: {:.1} us",
            each(&run)? * 1e6
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
