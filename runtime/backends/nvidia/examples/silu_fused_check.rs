// =============================================================================
// File: silu_fused_check.rs
// Description: Device check of the fused feed-forward product (`mxfp4_w4a4_gemm_pipelined_silu`, or with a leading
//              `geglu` Gemma 4's `mxfp4_w4a4_gemm_pipelined_geglu`): random MXFP4 gate and up weights and activations;
//              the reference is the pipelined product of each into f32 followed by `mxfp4_silu_quantize_f32` (or
//              `gemma4_geglu_mx_f32`), and the fused kernel must give every code and scale byte, at each pass width
//              named (default 129 200 256 320 384 512), in both pipelined shapes; each is timed.
// Example: cargo run --release -p tenta-backend-nvidia --example silu_fused_check -- 5120 17408 256 320 512
//          cargo run --release -p tenta-backend-nvidia --example silu_fused_check -- geglu 5376 21504 1024
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, sync::Arc, time::Instant};

    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer, Driver, Function, LoadedModule},
        emitter::{
            EmitError, PtxKernel,
            kernels::{
                gemma4_kernels::{self as gemma4, ActivationBlocks},
                mxfp4_gemm as g, mxfp4_quantize as q,
            },
        },
        kernel::Target,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let mut args: Vec<String> = env::args().collect();
        // Gemma 4's GeGLU in place of the SiLU
        let geglu = args.get(1).is_some_and(|word| word == "geglu");
        if geglu {
            args.remove(1);
        }
        let num = |i: usize, d: u32| args.get(i).map_or(d, |s| s.parse().unwrap());
        let (k, n) = (num(1, 5120), num(2, 17408));
        let widths: Vec<u32> = if args.len() > 3 {
            args[3..].iter().map(|s| s.parse().unwrap()).collect()
        } else {
            vec![129, 200, 256, 320, 384, 512]
        };
        let iters: u32 = env::var("ITERS").map_or(50, |s| s.parse().unwrap());
        let max_m = *widths.iter().max().unwrap();
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let mut state = 0x2468_ace0_1357_9bdfu64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (kk, nn, mm) = (k as usize, n as usize, max_m as usize);
        let mut weights = |nan_row: Option<usize>| -> R<(DeviceBuffer, DeviceBuffer)> {
            let bytes: Vec<u8> = (0..nn * kk / 2).map(|_| (next() >> 32) as u8).collect();
            let data = card.alloc(bytes.len())?;
            data.write(&g::tile_major_repack(&bytes, nn, kk))?;
            let mut scales: Vec<u8> = (0..nn * kk / 32)
                .map(|_| 112 + (next() % 16) as u8)
                .collect();
            if let Some(row) = nan_row {
                // one row's first block NaN: its column is NaN for every token (the non-finite block)
                scales[row * kk / 32] = 0xff;
            }
            let scale = card.alloc(scales.len())?;
            scale.write(&scales)?;
            Ok((data, scale))
        };
        let (gate_d, gate_s) = weights(Some(37))?;
        let (up_d, up_s) = weights(None)?;
        let x_data = card.alloc(mm * kk / 2)?;
        x_data.write(
            &(0..mm * kk / 2)
                .map(|_| (next() >> 32) as u8)
                .collect::<Vec<_>>(),
        )?;
        let x_scale = card.alloc(mm * kk / 32)?;
        x_scale.write(
            &(0..mm * kk / 32)
                .map(|_| 112 + (next() % 16) as u8)
                .collect::<Vec<_>>(),
        )?;
        let load = |kernel: Result<PtxKernel, EmitError>| -> R<(Arc<LoadedModule>, Function)> {
            let kernel = kernel.map_err(|x| format!("{x:?}"))?;
            let module = card.load_ptx(kernel.image.text())?;
            let function = module.function(&kernel.descriptor.name)?;
            Ok((module, function))
        };
        let gate_f = card.alloc(mm * nn * 4)?;
        let up_f = card.alloc(mm * nn * 4)?;
        let (ref_codes, ref_scales) = (card.alloc(mm * nn / 2)?, card.alloc(mm * nn / 32)?);
        let (got_codes, got_scales) = (card.alloc(mm * nn / 2)?, card.alloc(mm * nn / 32)?);
        let (_qm, silu_quant) = load(q::mxfp4_silu_quantize_f32(Target::Sm121a))?;
        let (_gm, geglu_quant) = load(gemma4::gemma4_geglu_f32(
            Target::Sm121a,
            ActivationBlocks::Mxfp4,
        ))?;
        let flops_of = |m: u32| 2.0 * 2.0 * f64::from(k) * f64::from(n) * f64::from(m);

        for (tokens, stages, ksteps) in [(128u32, 3u32, 2u32), (64, 3, 4)] {
            let (_pm, plain) = load(g::mxfp4_w4a4_gemm_pipelined(
                Target::Sm121a,
                tokens,
                stages,
                ksteps,
                2,
            ))?;
            let build = if geglu {
                g::mxfp4_w4a4_gemm_pipelined_geglu
            } else {
                g::mxfp4_w4a4_gemm_pipelined_silu
            };
            let (_fm, fused) = load(build(Target::Sm121a, tokens, stages, ksteps))?;
            let attributes = fused.attributes()?;
            println!(
                "fused {tokens}:{stages}:{ksteps}: {} registers, {} local bytes",
                attributes.registers, attributes.local_bytes
            );
            for &m in &widths {
                let Ok(p) = g::launch_config_pipelined(k, n, m, tokens, stages, ksteps) else {
                    continue;
                };
                let f = g::launch_config_pipelined_silu(k, n, m, tokens, stages, ksteps)
                    .map_err(|x| format!("{x:?}"))?;
                let qc = q::launch_config(n, m).map_err(|x| format!("{x:?}"))?;
                let reference = || -> R<()> {
                    for (w, s, out) in [(&gate_d, &gate_s, &gate_f), (&up_d, &up_s, &up_f)] {
                        plain.launch(
                            p.grid,
                            p.block,
                            p.dynamic_shared_bytes,
                            &[
                                Arg::Ptr(w),
                                Arg::Ptr(s),
                                Arg::Ptr(&x_data),
                                Arg::Ptr(&x_scale),
                                Arg::Ptr(out),
                                Arg::U32(k),
                                Arg::U32(n),
                                Arg::U32(m),
                            ],
                            None,
                        )?;
                    }
                    if geglu {
                        let gc =
                            gemma4::geglu_launch_config(n, m, n, n).ok_or("a GeGLU's launch")?;
                        geglu_quant.launch(
                            gc.grid,
                            gc.block,
                            0,
                            &[
                                Arg::Ptr(&gate_f),
                                Arg::Ptr(&up_f),
                                Arg::Ptr(&ref_codes),
                                Arg::Ptr(&ref_scales),
                                Arg::U32(n),
                                Arg::U32(n),
                                Arg::U32(n),
                                Arg::U32(m),
                            ],
                            None,
                        )?;
                    } else {
                        silu_quant.launch(
                            qc.grid,
                            qc.block,
                            0,
                            &[
                                Arg::Ptr(&gate_f),
                                Arg::Ptr(&up_f),
                                Arg::Ptr(&ref_codes),
                                Arg::Ptr(&ref_scales),
                                Arg::U32(n),
                                Arg::U32(m),
                            ],
                            None,
                        )?;
                    }
                    Ok(())
                };
                let fuse = || -> R<()> {
                    fused.launch(
                        f.grid,
                        f.block,
                        f.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&gate_d),
                            Arg::Ptr(&gate_s),
                            Arg::Ptr(&up_d),
                            Arg::Ptr(&up_s),
                            Arg::Ptr(&x_data),
                            Arg::Ptr(&x_scale),
                            Arg::Ptr(&got_codes),
                            Arg::Ptr(&got_scales),
                            Arg::U32(k),
                            Arg::U32(n),
                            Arg::U32(m),
                        ],
                        None,
                    )?;
                    Ok(())
                };
                ref_codes.fill(0xee)?;
                ref_scales.fill(0xee)?;
                got_codes.fill(0x11)?;
                got_scales.fill(0x11)?;
                reference()?;
                fuse()?;
                card.synchronize()?;
                let read = |b: &DeviceBuffer, len: usize| -> R<Vec<u8>> {
                    let mut host = vec![0u8; b.len()];
                    b.read(&mut host)?;
                    host.truncate(len);
                    Ok(host)
                };
                let (cl, sl) = (m as usize * nn / 2, m as usize * nn / 32);
                let (rc, rs) = (read(&ref_codes, cl)?, read(&ref_scales, sl)?);
                let (gc, gs) = (read(&got_codes, cl)?, read(&got_scales, sl)?);
                let code_diff = rc.iter().zip(&gc).filter(|(a, b)| a != b).count();
                let scale_diff = rs.iter().zip(&gs).filter(|(a, b)| a != b).count();
                let nan_blocks = rs.iter().filter(|&&b| b == 0xff).count();
                let time = |work: &dyn Fn() -> R<()>| -> R<f64> {
                    work()?;
                    card.synchronize()?;
                    let started = Instant::now();
                    for _ in 0..iters {
                        work()?;
                    }
                    card.synchronize()?;
                    Ok(started.elapsed().as_secs_f64() * 1e6 / f64::from(iters))
                };
                let (tr, tf) = (time(&reference)?, time(&fuse)?);
                println!(
                    "m {m:4} {tokens}:{stages}:{ksteps}: {code_diff} differing code bytes, {scale_diff} differing \
                     scale bytes ({nan_blocks} NaN blocks); two products + {} {tr:.1} us ({:.1} TFLOP/s), \
                     fused {tf:.1} us ({:.1} TFLOP/s), {:.1} %",
                    if geglu { "geglu" } else { "silu_quant" },
                    flops_of(m) / tr / 1e6,
                    flops_of(m) / tf / 1e6,
                    (tf / tr - 1.0) * 100.0
                );
                if code_diff != 0 || scale_diff != 0 {
                    return Err(format!(
                        "m {m} {tokens}:{stages}:{ksteps}: {code_diff} code and {scale_diff} scale bytes differ"
                    )
                    .into());
                }
            }
        }
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

/// These instruments drive an NVIDIA card through the Linux driver layer.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
