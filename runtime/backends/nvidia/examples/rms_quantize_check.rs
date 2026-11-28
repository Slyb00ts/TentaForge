// =============================================================================
// File: rms_quantize_check.rs
// Description: Device check of the fused norm kernels `rms_quantize_f32`, `add_rms_quantize_f32` and their Q8_0 forms
//              `rms_quantize_q8_f32`, `add_rms_quantize_q8_f32` against the kernels they replace (`residual_add_f32`
//              or `add_rms_norm_f32`, `rms_norm_f32`, `kquant_quantize_f32`, `q8_quantize_f32`): the summed residual,
//              the K-quant arrays and the Q8_0 codes and scales byte for byte, on random rows with zero, NaN and
//              infinite elements, for several row counts and widths.
// Example: cargo run --release -p tenta-backend-nvidia --example rms_quantize_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::sync::Arc;

    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer, Driver, Function, LoadedModule},
        emitter::{
            EmitError, PtxKernel,
            kernels::{kquant_gemm, q8_gemm, rms_norm},
        },
        kernel::Target,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let t = if card.info().compute_capability.0 == 12 {
            Target::Sm121a
        } else {
            Target::Sm86
        };
        let load = |kernel: Result<PtxKernel, EmitError>| -> R<(Arc<LoadedModule>, Function)> {
            let kernel = kernel.map_err(|x| format!("{x:?}"))?;
            let module = card.load_ptx(kernel.image.text())?;
            let function = module.function(&kernel.descriptor.name)?;
            Ok((module, function))
        };
        let (_a, add_norm) = load(rms_norm::add_rms_norm_f32(t))?;
        let (_b, norm) = load(rms_norm::rms_norm_f32(t))?;
        let (_c, kq) = load(kquant_gemm::kquant_quantize_activations(t))?;
        let (_d, q8) = load(q8_gemm::q8_quantize_f32(t))?;
        let (_e, fused) = load(rms_norm::rms_quantize_f32(t, false))?;
        let (_f, fused_add) = load(rms_norm::rms_quantize_f32(t, true))?;
        let (_g, fused_q8) = load(rms_norm::rms_quantize_q8_f32(t, false))?;
        let (_h, fused_add_q8) = load(rms_norm::rms_quantize_q8_f32(t, true))?;
        let (_i, only_q8) = load(rms_norm::rms_q8_quantize_f32(t, false))?;
        let (_j, only_add_q8) = load(rms_norm::rms_q8_quantize_f32(t, true))?;
        let (_k, fp8_quant) = load(q8_gemm::fp8_quantize_f32(t))?;
        let (_l, fp8_fused) = load(rms_norm::rms_fp8_quantize_f32(t, false))?;
        let (_m, fp8_fused_add) = load(rms_norm::rms_fp8_quantize_f32(t, true))?;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut failures = 0usize;
        let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let read = |b: &DeviceBuffer| -> R<Vec<u8>> {
            let mut host = vec![0u8; b.len()];
            b.read(&mut host)?;
            Ok(host)
        };
        let eps_bits = 1e-6f32.to_bits();
        for (rows, w, specials) in [
            (1u32, 1024u32, false),
            (1, 1024, true),
            (1, 2560, false),
            (2, 2560, true),
            (5, 1024, false),
            (8, 2560, true),
            (64, 1024, true),
            (3, 512, false),
            (1, 256, true),
            (7, 5120, false),
            (1, 4096, false),
            (3, 4096, true),
            (2, 3584, true),
            (1, 8192, true),
        ] {
            let n = (rows * w) as usize;
            let mut values = |scale: f32| -> Vec<f32> {
                let mut v: Vec<f32> = (0..n)
                    .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale)
                    .collect();
                if specials && n > 300 {
                    v[n / 2 + 3] = f32::NAN;
                    v[n / 3 + 11] = f32::INFINITY;
                    v[n / 5 + 7] = -3.0e30;
                    v[n / 7] = 0.0;
                    v.iter_mut()
                        .skip(w as usize / 2)
                        .take(32)
                        .for_each(|x| *x = 0.0);
                }
                v
            };
            let x_h = values(8.0);
            let add_h = values(3.0);
            let gain_h: Vec<f32> = (0..w)
                .map(|_| (next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0)
                .collect();
            let upload = |v: &[f32]| -> R<DeviceBuffer> {
                let b = card.alloc(v.len() * 4)?;
                b.write(&bytes(v))?;
                Ok(b)
            };
            let (add, gain) = (upload(&add_h)?, upload(&gain_h)?);
            let norm_cfg = rms_norm::launch_config(rows).ok_or("launch")?;
            let kq_cfg =
                kquant_gemm::quantize_launch_config(w, rows).map_err(|e| format!("{e:?}"))?;
            let q8_cfg = q8_gemm::quantize_launch_config(w, rows).ok_or("launch")?;
            let size = n * 4;
            for residual in [false, true] {
                // the chain: [add + ] norm into y, then the two quantisers
                let x = upload(&x_h)?;
                let y = card.alloc(size)?;
                let (cq, cd, ca, c8, cs) = (
                    card.alloc(size)?,
                    card.alloc(size)?,
                    card.alloc(size)?,
                    card.alloc(size)?,
                    card.alloc(size)?,
                );
                for b in [&y, &cq, &cd, &ca, &c8, &cs] {
                    b.fill(0xa5)?;
                }
                if residual {
                    add_norm.launch(
                        norm_cfg.grid,
                        norm_cfg.block,
                        0,
                        &[
                            Arg::Ptr(&x),
                            Arg::Ptr(&add),
                            Arg::Ptr(&gain),
                            Arg::Ptr(&y),
                            Arg::U32(w),
                            Arg::U32(eps_bits),
                        ],
                        None,
                    )?;
                } else {
                    norm.launch(
                        norm_cfg.grid,
                        norm_cfg.block,
                        0,
                        &[
                            Arg::Ptr(&x),
                            Arg::Ptr(&gain),
                            Arg::Ptr(&y),
                            Arg::U32(w),
                            Arg::U32(eps_bits),
                        ],
                        None,
                    )?;
                }
                kq.launch(
                    kq_cfg.grid,
                    kq_cfg.block,
                    0,
                    &[
                        Arg::Ptr(&y),
                        Arg::Ptr(&cq),
                        Arg::Ptr(&cd),
                        Arg::Ptr(&ca),
                        Arg::U32(w),
                        Arg::U32(rows),
                    ],
                    None,
                )?;
                q8.launch(
                    q8_cfg.grid,
                    q8_cfg.block,
                    0,
                    &[
                        Arg::Ptr(&y),
                        Arg::Ptr(&c8),
                        Arg::Ptr(&cs),
                        Arg::U32(w),
                        Arg::U32(rows),
                    ],
                    None,
                )?;
                let reference = [
                    read(&x)?,
                    read(&cq)?,
                    read(&cd)?,
                    read(&ca)?,
                    read(&c8)?,
                    read(&cs)?,
                ];
                for with_q8 in [false, true] {
                    let x = upload(&x_h)?;
                    let (fq, fd, fa, f8, fs) = (
                        card.alloc(size)?,
                        card.alloc(size)?,
                        card.alloc(size)?,
                        card.alloc(size)?,
                        card.alloc(size)?,
                    );
                    for b in [&fq, &fd, &fa, &f8, &fs] {
                        b.fill(0xa5)?;
                    }
                    let kernel = match (residual, with_q8) {
                        (false, false) => &fused,
                        (true, false) => &fused_add,
                        (false, true) => &fused_q8,
                        (true, true) => &fused_add_q8,
                    };
                    let mut arguments = vec![Arg::Ptr(&x)];
                    if residual {
                        arguments.push(Arg::Ptr(&add));
                    }
                    arguments.extend([
                        Arg::Ptr(&gain),
                        Arg::Ptr(&fq),
                        Arg::Ptr(&fd),
                        Arg::Ptr(&fa),
                    ]);
                    if with_q8 {
                        arguments.extend([Arg::Ptr(&f8), Arg::Ptr(&fs)]);
                    }
                    arguments.extend([Arg::U32(w), Arg::U32(eps_bits)]);
                    kernel.launch(norm_cfg.grid, norm_cfg.block, 0, &arguments, None)?;
                    let got = [
                        read(&x)?,
                        read(&fq)?,
                        read(&fd)?,
                        read(&fa)?,
                        read(&f8)?,
                        read(&fs)?,
                    ];
                    let names = ["x", "codes", "d", "a", "q8 codes", "q8 scales"];
                    for (i, name) in names.iter().enumerate() {
                        if (i >= 4 && !with_q8) || (i == 0 && !residual) {
                            continue;
                        }
                        if got[i] != reference[i] {
                            failures += 1;
                            println!(
                                "MISMATCH rows={rows} w={w} specials={specials} residual={residual} q8={with_q8}: {name}"
                            );
                        }
                    }
                }
                // the Q8_0 quantiser alone, the normed row never stored
                let x = upload(&x_h)?;
                let (o8, os) = (card.alloc(size)?, card.alloc(size)?);
                for b in [&o8, &os] {
                    b.fill(0xa5)?;
                }
                let mut arguments = vec![Arg::Ptr(&x)];
                if residual {
                    arguments.push(Arg::Ptr(&add));
                }
                arguments.extend([
                    Arg::Ptr(&gain),
                    Arg::Ptr(&o8),
                    Arg::Ptr(&os),
                    Arg::U32(w),
                    Arg::U32(eps_bits),
                ]);
                let kernel = if residual { &only_add_q8 } else { &only_q8 };
                kernel.launch(norm_cfg.grid, norm_cfg.block, 0, &arguments, None)?;
                let got = [read(&x)?, read(&o8)?, read(&os)?];
                for (name, i, want) in [("x", 0, 0), ("q8 codes", 1, 4), ("q8 scales", 2, 5)] {
                    if (i == 0 && !residual) || got[i] == reference[want] {
                        continue;
                    }
                    failures += 1;
                    println!(
                        "MISMATCH rows={rows} w={w} specials={specials} residual={residual} q8-only: {name}"
                    );
                }
                // the E4M3 quantiser: the chain's normed row `y` through `fp8_quantize_f32`, against the fused kernel
                let fp8_cfg = q8_gemm::fp8_quantize_launch_config(w, rows).ok_or("launch")?;
                let (rc, rs) = (card.alloc(n)?, card.alloc(rows as usize * 4)?);
                rc.fill(0xa5)?;
                rs.fill(0xa5)?;
                fp8_quant.launch(
                    fp8_cfg.grid,
                    fp8_cfg.block,
                    0,
                    &[
                        Arg::Ptr(&y),
                        Arg::Ptr(&rc),
                        Arg::Ptr(&rs),
                        Arg::U32(w),
                        Arg::U32(rows),
                    ],
                    None,
                )?;
                let (fx, fc, fs) = (
                    upload(&x_h)?,
                    card.alloc(n)?,
                    card.alloc(rows as usize * 4)?,
                );
                fc.fill(0xa5)?;
                fs.fill(0xa5)?;
                let mut arguments = vec![Arg::Ptr(&fx)];
                if residual {
                    arguments.push(Arg::Ptr(&add));
                }
                arguments.extend([
                    Arg::Ptr(&gain),
                    Arg::Ptr(&fc),
                    Arg::Ptr(&fs),
                    Arg::U32(w),
                    Arg::U32(eps_bits),
                ]);
                let kernel = if residual { &fp8_fused_add } else { &fp8_fused };
                kernel.launch(norm_cfg.grid, norm_cfg.block, 0, &arguments, None)?;
                for (name, got, want) in [
                    ("fp8 codes", read(&fc)?, read(&rc)?),
                    ("fp8 scales", read(&fs)?, read(&rs)?),
                ] {
                    if got != want {
                        failures += 1;
                        println!(
                            "MISMATCH rows={rows} w={w} specials={specials} residual={residual} fp8: {name}"
                        );
                    }
                }
                if residual && read(&fx)? != reference[0] {
                    failures += 1;
                    println!("MISMATCH rows={rows} w={w} specials={specials} fp8: summed residual");
                }
            }
            println!("rows={rows} w={w} specials={specials} done");
        }
        if failures > 0 {
            return Err(format!("{failures} mismatches").into());
        }
        println!("all fused norm kernels byte-identical to their chains");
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
