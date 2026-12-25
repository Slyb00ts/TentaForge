// =============================================================================
// File: kquant_tiling_bench.rs
// Description: Times the Q4_K prompt product at every tiling (row tiles a block, token groups a warp) at a prefill chunk's
//              shape (default 14,336 rows of 4,096, 256 tokens) on the card's target, so a tiling can be chosen by measurement.
//              Each tiling runs for the seconds of the fourth argument (default 4): a card settles at its power cap only after
//              a second or two, and a short run times its boost clock. The last quarter of the time is the figure.
// Example: cargo run --release -p tenta-backend-nvidia --example kquant_tiling_bench -- 14336 4096 256 4
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::kquant_gemm::{
            kquant_quantize_activations, product_launch_config, q4k_gemm, quantize_launch_config,
            repack_q4k,
        },
        kernel::Target,
    };
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let (n, k, m) = (
        args.first().copied().unwrap_or(14336),
        args.get(1).copied().unwrap_or(4096),
        args.get(2).copied().unwrap_or(256),
    );
    let hold = std::time::Duration::from_secs(args.get(3).copied().unwrap_or(4) as u64);
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let t = if card.info().compute_capability.0 == 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let load = |kernel: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
        let module = card.load_ptx(kernel.image.text())?;
        let f = module.function(&kernel.descriptor.name)?;
        Ok((module, f))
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
    let (_q, quant) = load(kquant_quantize_activations(t).map_err(e)?)?;
    let (xq, xs, xa) = (
        card.alloc(m * k)?,
        card.alloc(m * k / 8)?,
        card.alloc(m * k / 8)?,
    );
    let cfg = quantize_launch_config(k as u32, m as u32).map_err(|x| format!("{x:?}"))?;
    quant.launch(
        cfg.grid,
        cfg.block,
        0,
        &[
            Arg::Ptr(&xd),
            Arg::Ptr(&xq),
            Arg::Ptr(&xs),
            Arg::Ptr(&xa),
            Arg::U32(k as u32),
            Arg::U32(m as u32),
        ],
        None,
    )?;
    let raw: Vec<u8> = (0..n * (k / 256) * 144)
        .map(|_| (next() >> 40) as u8)
        .collect();
    let wd = card.alloc(raw.len())?;
    wd.write(&repack_q4k(&raw, n, k))?;
    let out = card.alloc(m * n * 4)?;
    for (rt, groups) in [
        (1u32, 4usize),
        (2, 2),
        (2, 4),
        (2, 8),
        (4, 2),
        (4, 4),
        (4, 8),
        (8, 2),
        (8, 4),
        (8, 8),
    ] {
        let Ok(g) = product_launch_config(k as u32, n as u32, m as u32, rt, groups) else {
            continue;
        };
        let Ok((_module, kernel)) = q4k_gemm(t, rt, groups)
            .map_err(e)
            .and_then(|p| load(p).map_err(|x| x.to_string()))
        else {
            println!("r{rt}_g{groups}: does not load");
            continue;
        };
        let run = || -> Result<(), Box<dyn std::error::Error>> {
            kernel.launch(
                g.grid,
                g.block,
                0,
                &[
                    Arg::Ptr(&wd),
                    Arg::Ptr(&xq),
                    Arg::Ptr(&xs),
                    Arg::Ptr(&xa),
                    Arg::Ptr(&out),
                    Arg::U32(k as u32),
                    Arg::U32(n as u32),
                    Arg::U32(m as u32),
                ],
                None,
            )?;
            Ok(())
        };
        run()?;
        card.synchronize()?;
        let (reps, started) = (30_u32, Instant::now());
        let (mut each, mut first) = (0.0, None);
        let (mut late, mut late_runs) = (0.0, 0_u32);
        while started.elapsed() < hold {
            let turn = Instant::now();
            for _ in 0..reps {
                run()?;
            }
            card.synchronize()?;
            let took = turn.elapsed().as_secs_f64();
            first.get_or_insert(took / f64::from(reps));
            if started.elapsed() * 4 >= hold * 3 {
                (late, late_runs) = (late + took, late_runs + reps);
            }
            each = late / f64::from(late_runs.max(1));
        }
        let first = first.unwrap_or_default();
        println!(
            "r{rt}_g{groups}: {n} rows of {k}, {m} tokens: first {:.1} us, held {:.1} us, {:.1} TOP/s",
            first * 1e6,
            each * 1e6,
            2.0 * (n * k * m) as f64 / each / 1e12
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
