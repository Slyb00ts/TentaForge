// =============================================================================
// File: decode_fused_check.rs
// Description: Device check of the decode step's fused kernels, each against the kernels it replaces: the plain and the
//              `silu(gate) * up` MXFP4 quantisers that also store the products' operands, against the quantiser followed by
//              `mxfp4_decode_activations_paired` (codes, scales, operands, factors), and `add_rms_norm_f32` against
//              `residual_add_f32` then `rms_norm_f32` (the sum and the normed row), on random rows with zero, NaN and
//              infinite blocks at several widths and row counts. With TIMED set it also runs each chain 40 times, for
//              the kernel durations under nsys.
// Example: cargo run --release -p tenta-backend-nvidia --example decode_fused_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::sync::Arc;

    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer, Driver, Function, LoadedModule},
        emitter::{
            EmitError, PtxKernel,
            kernels::{elementwise, mxfp4_gemm_s8 as s8, mxfp4_quantize as q, rms_norm as rms},
        },
        kernel::Target,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let t = Target::Sm86;
        let load = |kernel: Result<PtxKernel, EmitError>| -> R<(Arc<LoadedModule>, Function)> {
            let kernel = kernel.map_err(|x| format!("{x:?}"))?;
            let module = card.load_ptx(kernel.image.text())?;
            let function = module.function(&kernel.descriptor.name)?;
            Ok((module, function))
        };
        let (_a, decode) = load(s8::mxfp4_decode_activations_paired(t))?;
        let (_b, quant) = load(q::mxfp4_quantize_f32(t))?;
        let (_c, quant_d) = load(q::mxfp4_quantize_decode_f32(t))?;
        let (_d, silu) = load(q::mxfp4_silu_quantize_f32(t))?;
        let (_e, silu_d) = load(q::mxfp4_silu_quantize_decode_f32(t))?;
        let (_f, plain_norm) = load(rms::rms_norm_f32(t))?;
        let (_g, add_norm) = load(rms::add_rms_norm_f32(t))?;
        let (_h, add) = load(elementwise::residual_add_f32(t))?;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut failures = 0usize;
        for (k, m) in [
            (5120u32, 1u32),
            (5120, 2),
            (5120, 7),
            (5120, 64),
            (4352, 1),
            (4352, 8),
            (17408, 1),
            (17408, 3),
            (1280, 5),
        ] {
            let (kk, mm) = (k as usize, m as usize);
            let count = kk * mm;
            let mut values = |scale: f32| -> Vec<f32> {
                let mut v: Vec<f32> = (0..count)
                    .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale)
                    .collect();
                // a zero block, a NaN, an infinity and a huge value in different rows
                v.iter_mut().take(32).for_each(|x| *x = 0.0);
                if count > 1000 {
                    v[count / 2 + 3] = f32::NAN;
                    v[count / 3 + 11] = f32::INFINITY;
                    v[count / 5 + 7] = -3.0e30;
                }
                v
            };
            let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let upload = |v: &[f32]| -> R<DeviceBuffer> {
                let b = card.alloc(count * 4)?;
                b.write(&bytes(v))?;
                Ok(b)
            };
            let (x_host, add_host) = (values(6.0), values(2.0));
            let (gate_host, up_host) = (values(8.0), values(8.0));
            let gain_host: Vec<f32> = (0..kk)
                .map(|_| (next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0)
                .collect();
            let gain = card.alloc(kk * 4)?;
            gain.write(&bytes(&gain_host))?;
            let (gate, up) = (upload(&gate_host)?, upload(&up_host)?);
            let alloc = |len: usize| -> R<DeviceBuffer> { Ok(card.alloc(len)?) };
            let q_cfg = q::launch_config(k, m).map_err(|x| format!("{x:?}"))?;
            let d_cfg = s8::decode_launch_config_pieces(k, m, 1).map_err(|x| format!("{x:?}"))?;
            let read = |b: &DeviceBuffer, len: usize| -> R<Vec<u8>> {
                let mut host = vec![0u8; b.len()];
                b.read(&mut host)?;
                host.truncate(len);
                Ok(host)
            };
            // (codes, scales, operands, factors) of one run, and the residual row
            type Out = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);
            let outputs = |qd: &DeviceBuffer,
                           qs: &DeviceBuffer,
                           xb: &DeviceBuffer,
                           xsf: &DeviceBuffer,
                           x: &DeviceBuffer,
                           h: &DeviceBuffer|
             -> R<Out> {
                let mut residual = read(x, count * 4)?;
                residual.extend(read(h, count * 4)?);
                Ok((
                    read(qd, count / 2)?,
                    read(qs, count / 32)?,
                    read(xb, count)?,
                    read(xsf, count / 8)?,
                    residual,
                ))
            };
            for variant in ["quantise", "silu", "add + norm"] {
                let mut runs: Vec<Out> = Vec::new();
                for fused in [false, true] {
                    let (qd, qs) = (alloc(count / 2)?, alloc(count / 32)?);
                    let (xb, xsf) = (alloc(count)?, alloc(count / 8)?);
                    for b in [&qd, &qs, &xb, &xsf] {
                        b.fill(0xa5)?;
                    }
                    let x = upload(&x_host)?;
                    let add_in = upload(&add_host)?;
                    let h = alloc(count * 4)?;
                    h.fill(0)?;
                    let (row_cfg, eps) = ([m, 1, 1], 1e-6f32);
                    let launch =
                        |f: &Function, grid: [u32; 3], block: [u32; 3], a: &[Arg]| -> R<()> {
                            f.launch(grid, block, 0, a, None)?;
                            Ok(())
                        };
                    match (variant, fused) {
                        ("quantise", false) => launch(
                            &quant,
                            q_cfg.grid,
                            q_cfg.block,
                            &[
                                Arg::Ptr(&x),
                                Arg::Ptr(&qd),
                                Arg::Ptr(&qs),
                                Arg::U32(k),
                                Arg::U32(m),
                            ],
                        )?,
                        ("quantise", true) => launch(
                            &quant_d,
                            q_cfg.grid,
                            q_cfg.block,
                            &[
                                Arg::Ptr(&x),
                                Arg::Ptr(&qd),
                                Arg::Ptr(&qs),
                                Arg::Ptr(&xb),
                                Arg::Ptr(&xsf),
                                Arg::U32(k),
                                Arg::U32(m),
                            ],
                        )?,
                        ("silu", false) => launch(
                            &silu,
                            q_cfg.grid,
                            q_cfg.block,
                            &[
                                Arg::Ptr(&gate),
                                Arg::Ptr(&up),
                                Arg::Ptr(&qd),
                                Arg::Ptr(&qs),
                                Arg::U32(k),
                                Arg::U32(m),
                            ],
                        )?,
                        ("silu", true) => launch(
                            &silu_d,
                            q_cfg.grid,
                            q_cfg.block,
                            &[
                                Arg::Ptr(&gate),
                                Arg::Ptr(&up),
                                Arg::Ptr(&qd),
                                Arg::Ptr(&qs),
                                Arg::Ptr(&xb),
                                Arg::Ptr(&xsf),
                                Arg::U32(k),
                                Arg::U32(m),
                            ],
                        )?,
                        ("add + norm", false) => {
                            launch(
                                &add,
                                [count.div_ceil(256) as u32, 1, 1],
                                [256, 1, 1],
                                &[
                                    Arg::Ptr(&x),
                                    Arg::Ptr(&add_in),
                                    Arg::Ptr(&x),
                                    Arg::U32(k * m),
                                ],
                            )?;
                            launch(
                                &plain_norm,
                                row_cfg,
                                [256, 1, 1],
                                &[
                                    Arg::Ptr(&x),
                                    Arg::Ptr(&gain),
                                    Arg::Ptr(&h),
                                    Arg::U32(k),
                                    Arg::U32(eps.to_bits()),
                                ],
                            )?;
                        }
                        ("add + norm", true) => launch(
                            &add_norm,
                            row_cfg,
                            [256, 1, 1],
                            &[
                                Arg::Ptr(&x),
                                Arg::Ptr(&add_in),
                                Arg::Ptr(&gain),
                                Arg::Ptr(&h),
                                Arg::U32(k),
                                Arg::U32(eps.to_bits()),
                            ],
                        )?,
                        _ => unreachable!(),
                    }
                    if !fused && variant != "add + norm" {
                        launch(
                            &decode,
                            d_cfg.grid,
                            d_cfg.block,
                            &[
                                Arg::Ptr(&qd),
                                Arg::Ptr(&qs),
                                Arg::Ptr(&xb),
                                Arg::Ptr(&xsf),
                                Arg::U32(k),
                                Arg::U32(m),
                            ],
                        )?;
                    }
                    card.synchronize()?;
                    runs.push(outputs(&qd, &qs, &xb, &xsf, &x, &h)?);
                }
                let diff = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(p, r)| p != r).count();
                let (a, b) = (&runs[0], &runs[1]);
                let d = [
                    diff(&a.0, &b.0),
                    diff(&a.1, &b.1),
                    diff(&a.2, &b.2),
                    diff(&a.3, &b.3),
                    diff(&a.4, &b.4),
                ];
                let nonzero_operands = a.2.iter().filter(|&&v| v != 0xa5).count();
                println!(
                    "k {k:5} m {m:3} {variant:10}: differing bytes codes {} scales {} operands {} factors {} residual {} ({nonzero_operands} operand bytes written)",
                    d[0], d[1], d[2], d[3], d[4]
                );
                if d.iter().any(|&v| v != 0) || (nonzero_operands == 0 && variant != "add + norm") {
                    failures += 1;
                }
            }
        }
        if std::env::var_os("TIMED").is_some() {
            for (k, m) in [(5120u32, 1u32), (4352, 1)] {
                let count = (k * m) as usize;
                let buf = |len: usize| -> R<DeviceBuffer> {
                    let b = card.alloc(len)?;
                    b.fill(0x3c)?;
                    Ok(b)
                };
                let (x, other, gain, gate, up, h) = (
                    buf(count * 4)?,
                    buf(count * 4)?,
                    buf(k as usize * 4)?,
                    buf(count * 4)?,
                    buf(count * 4)?,
                    buf(count * 4)?,
                );
                let (qd, qs, xb, xsf) = (
                    buf(count / 2)?,
                    buf(count / 32)?,
                    buf(count)?,
                    buf(count / 8)?,
                );
                let q_cfg = q::launch_config(k, m).map_err(|x| format!("{x:?}"))?;
                let d_cfg =
                    s8::decode_launch_config_pieces(k, m, 1).map_err(|x| format!("{x:?}"))?;
                let eps = 1e-6f32.to_bits();
                for _ in 0..40 {
                    add.launch(
                        [(k * m).div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        &[
                            Arg::Ptr(&x),
                            Arg::Ptr(&other),
                            Arg::Ptr(&x),
                            Arg::U32(k * m),
                        ],
                        None,
                    )?;
                    plain_norm.launch(
                        [m, 1, 1],
                        [256, 1, 1],
                        0,
                        &[
                            Arg::Ptr(&x),
                            Arg::Ptr(&gain),
                            Arg::Ptr(&h),
                            Arg::U32(k),
                            Arg::U32(eps),
                        ],
                        None,
                    )?;
                    add_norm.launch(
                        [m, 1, 1],
                        [256, 1, 1],
                        0,
                        &[
                            Arg::Ptr(&x),
                            Arg::Ptr(&other),
                            Arg::Ptr(&gain),
                            Arg::Ptr(&h),
                            Arg::U32(k),
                            Arg::U32(eps),
                        ],
                        None,
                    )?;
                    quant.launch(
                        q_cfg.grid,
                        q_cfg.block,
                        0,
                        &[
                            Arg::Ptr(&h),
                            Arg::Ptr(&qd),
                            Arg::Ptr(&qs),
                            Arg::U32(k),
                            Arg::U32(m),
                        ],
                        None,
                    )?;
                    decode.launch(
                        d_cfg.grid,
                        d_cfg.block,
                        0,
                        &[
                            Arg::Ptr(&qd),
                            Arg::Ptr(&qs),
                            Arg::Ptr(&xb),
                            Arg::Ptr(&xsf),
                            Arg::U32(k),
                            Arg::U32(m),
                        ],
                        None,
                    )?;
                    quant_d.launch(
                        q_cfg.grid,
                        q_cfg.block,
                        0,
                        &[
                            Arg::Ptr(&h),
                            Arg::Ptr(&qd),
                            Arg::Ptr(&qs),
                            Arg::Ptr(&xb),
                            Arg::Ptr(&xsf),
                            Arg::U32(k),
                            Arg::U32(m),
                        ],
                        None,
                    )?;
                    silu.launch(
                        q_cfg.grid,
                        q_cfg.block,
                        0,
                        &[
                            Arg::Ptr(&gate),
                            Arg::Ptr(&up),
                            Arg::Ptr(&qd),
                            Arg::Ptr(&qs),
                            Arg::U32(k),
                            Arg::U32(m),
                        ],
                        None,
                    )?;
                    silu_d.launch(
                        q_cfg.grid,
                        q_cfg.block,
                        0,
                        &[
                            Arg::Ptr(&gate),
                            Arg::Ptr(&up),
                            Arg::Ptr(&qd),
                            Arg::Ptr(&qs),
                            Arg::Ptr(&xb),
                            Arg::Ptr(&xsf),
                            Arg::U32(k),
                            Arg::U32(m),
                        ],
                        None,
                    )?;
                }
                card.synchronize()?;
            }
        }
        if failures > 0 {
            return Err(format!("{failures} variants differ").into());
        }
        println!("all variants bit-identical");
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
