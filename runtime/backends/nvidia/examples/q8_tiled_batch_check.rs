// =============================================================================
// File: q8_tiled_batch_check.rs
// Description: Device check that a token's row of the Q8_0 product does not depend on the batch it is computed in: the
//              single-token narrow kernel (`q8_gemm_s8`, one token at a time) against `q8_gemm_s8_tiled_stages` at
//              three and four stages over 1 to 130 tokens, bit for bit.
// Example: cargo run --release -p tenta-backend-nvidia --example q8_tiled_batch_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::q8_gemm::{
            gemm_launch_config, q8_gemm_s8, q8_gemm_s8_tiled_stages, q8_quantize_f32,
            q8_tile_major_repack, quantize_launch_config, tiled_stages_launch_config,
        },
        kernel::Target,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let cc = card.info();
        let t = if cc.compute_capability == (12, 1) {
            Target::Sm121a
        } else {
            Target::Sm86
        };
        let load = |k: tenta_backend_nvidia::emitter::PtxKernel| -> R<_> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
        let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (_a, narrow) = load(q8_gemm_s8(t, 1).map_err(e)?)?;
        let (_q, quant) = load(q8_quantize_f32(t).map_err(e)?)?;
        let mut failures = 0usize;
        for stages in [3u32, 4] {
            let (_b, tiled) = load(q8_gemm_s8_tiled_stages(t, stages).map_err(e)?)?;
            for (k, n) in [(1024usize, 16usize), (1024, 32), (2560, 16), (2560, 48)] {
                let w_codes: Vec<u8> = (0..n * k).map(|_| (next() >> 40) as u8).collect();
                let w_scales: Vec<f32> = (0..n * k / 32)
                    .map(|_| 0.001 + (next() % 1000) as f32 * 1e-5)
                    .collect();
                let wd = card.alloc(n * k)?;
                wd.write(&q8_tile_major_repack(&w_codes, n, k))?;
                let ws = card.alloc(w_scales.len() * 4)?;
                ws.write(
                    &w_scales
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )?;
                for m in (1usize..=130)
                    .filter(|m| *m <= 20 || m % 7 == 0 || [63, 64, 65, 127, 128, 129].contains(m))
                {
                    let x: Vec<f32> = (0..m * k)
                        .map(|i| {
                            ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5)
                                * if (i / 32) % 5 == 0 { 40.0 } else { 2.0 }
                        })
                        .collect();
                    let xd = card.alloc(x.len() * 4)?;
                    xd.write(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                    let qc = card.alloc(m * k)?;
                    let qs = card.alloc(m * k / 8)?;
                    let qcfg = quantize_launch_config(k as u32, m as u32).ok_or("q")?;
                    quant.launch(
                        qcfg.grid,
                        qcfg.block,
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
                    // reference: one token at a time through the narrow kernel (views of the quantised rows)
                    let reference = card.alloc(m * n * 4)?;
                    for token in 0..m {
                        let c = qc.view(token * k, k)?;
                        let s = qs.view(token * k / 8, k / 8)?;
                        let o = reference.view(token * n * 4, n * 4)?;
                        let g = gemm_launch_config(k as u32, n as u32, 1, 1).ok_or("g")?;
                        narrow.launch(
                            g.grid,
                            g.block,
                            0,
                            &[
                                Arg::Ptr(&wd),
                                Arg::Ptr(&ws),
                                Arg::View(&c),
                                Arg::View(&s),
                                Arg::View(&o),
                                Arg::U32(k as u32),
                                Arg::U32(n as u32),
                                Arg::U32(1),
                            ],
                            None,
                        )?;
                    }
                    let out = card.alloc(m * n * 4)?;
                    out.fill(0xa5)?;
                    let g = tiled_stages_launch_config(k as u32, n as u32, m as u32, stages)
                        .ok_or("t")?;
                    tiled.launch(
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
                    let (mut a, mut b) = (vec![0u8; m * n * 4], vec![0u8; m * n * 4]);
                    reference.read(&mut a)?;
                    out.read(&mut b)?;
                    if a != b {
                        failures += 1;
                        println!("MISMATCH stages={stages} k={k} n={n} m={m}");
                    }
                }
                println!("stages={stages} k={k} n={n} done");
            }
        }
        if failures > 0 {
            return Err(format!("{failures} mismatches").into());
        }
        println!("the tiled Q8_0 product equals the single-token product at every width");
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() {
    if let Err(e) = real::main() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
