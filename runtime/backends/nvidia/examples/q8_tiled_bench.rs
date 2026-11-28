// =============================================================================
// File: q8_tiled_bench.rs
// Description: Times `q8_gemm_s8_tiled` at a prefill pass's shape (default 11,008 rows of 4,096, 256 tokens) so a
//              change of the kernel can be measured and profiled alone (`ncu -k regex:q8_gemm_s8_tiled`).
// Example: cargo run --release -p tenta-backend-nvidia --example q8_tiled_bench -- 11008 4096 256
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::q8_gemm::{
            q8_gemm_s8_tiled, q8_gemm_s8_tiled_stages, q8_quantize_f32, q8_tile_major_repack,
            quantize_launch_config, tiled_stages_launch_config,
        },
        kernel::Target,
    };
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let (n, k, m) = (
        args.first().copied().unwrap_or(11008),
        args.get(1).copied().unwrap_or(4096),
        args.get(2).copied().unwrap_or(256),
    );
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let t = if card.info().compute_capability.0 == 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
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
    let (_q, quant) = load(q8_quantize_f32(t).map_err(e)?)?;
    let qc = card.alloc(m * k)?;
    let qs = card.alloc(m * k / 8)?;
    let cfg = quantize_launch_config(k as u32, m as u32).ok_or("quantise launch")?;
    quant.launch(
        cfg.grid,
        cfg.block,
        0,
        &[
            Arg::Ptr(&xd),
            Arg::Ptr(&qc),
            Arg::Ptr(&qs),
            Arg::U32(k as u32),
            Arg::U32(m as u32),
        ],
        None,
    )?;
    let codes: Vec<u8> = (0..n * k).map(|_| (next() >> 40) as u8).collect();
    let scales: Vec<u8> = (0..n * k / 32)
        .flat_map(|_| (0.001 + (next() % 1000) as f32 * 1e-5).to_le_bytes())
        .collect();
    let wd = card.alloc(n * k)?;
    wd.write(&q8_tile_major_repack(&codes, n, k))?;
    let ws = card.alloc(scales.len())?;
    ws.write(&scales)?;
    let out = card.alloc(m * n * 4)?;
    let mut reference: Option<Vec<u8>> = None;
    for stages in [3u32, 4, 5, 6] {
        let (_g, gemm) = if stages == 3 {
            load(q8_gemm_s8_tiled(t).map_err(e)?)?
        } else {
            load(q8_gemm_s8_tiled_stages(t, stages).map_err(e)?)?
        };
        let g = tiled_stages_launch_config(k as u32, n as u32, m as u32, stages)
            .ok_or("tiled launch")?;
        let run = || -> Result<(), Box<dyn std::error::Error>> {
            gemm.launch(
                g.grid,
                g.block,
                g.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&wd),
                    Arg::Ptr(&ws),
                    Arg::Ptr(&qc),
                    Arg::Ptr(&qs),
                    Arg::Ptr(&out),
                    Arg::U32(k as u32),
                    Arg::U32(n as u32),
                    Arg::U32(m as u32),
                ],
                None,
            )?;
            Ok(())
        };
        out.fill(0xee)?;
        run()?;
        card.synchronize()?;
        let mut bytes = vec![0u8; m * n * 4];
        out.read(&mut bytes)?;
        let differing = reference
            .as_ref()
            .map_or(0, |r| r.iter().zip(&bytes).filter(|(a, b)| a != b).count());
        if reference.is_none() {
            reference = Some(bytes);
        }
        let mut best = f64::MAX;
        for _ in 0..3 {
            let reps = 50;
            let start = Instant::now();
            for _ in 0..reps {
                run()?;
            }
            card.synchronize()?;
            best = best.min(start.elapsed().as_secs_f64() / f64::from(reps));
        }
        println!(
            "q8_gemm_s8_tiled {stages} stages, {n} rows of {k}, {m} tokens: {:.1} us, {:.1} TOP/s, weights {:.0} GB/s, {differing} bytes differ from 3 stages",
            best * 1e6,
            2.0 * (n * k * m) as f64 / best / 1e12,
            (n * k) as f64 / best / 1e9
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
