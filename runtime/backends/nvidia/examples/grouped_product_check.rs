// =============================================================================
// File: grouped_product_check.rs
// Description: Device check of `mxfp4_w4a4_gemm_s8_grouped`: two to four products of one activation input launched as one
//              grid give every output the bits of the same product launched alone (`mxfp4_w4a4_gemm_s8_g1_paired`), on
//              random weights, scales and operands, at the row counts of a decode step and the products of the 27B's
//              tensor-parallel rank (qkv, gate, alpha and beta; q, k and v; gate and up). With TIMED set it runs each
//              set alone and grouped 40 times, for the kernel durations under nsys.
// Example: cargo run --release -p tenta-backend-nvidia --example grouped_product_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::sync::Arc;

    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer, Driver, Function, LoadedModule},
        emitter::{EmitError, PtxKernel, kernels::mxfp4_gemm_s8 as s8},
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
        let (_m1, alone) = load(s8::mxfp4_w4a4_gemm_s8_paired(t, 1, 8))?;
        let mut grouped = Vec::new();
        for parts in 2..=4 {
            grouped.push(load(s8::mxfp4_w4a4_gemm_s8_grouped(t, parts))?);
        }
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let k = 5120u32;
        let sets: [(&str, &[u32]); 5] = [
            ("delta: qkv, z, alpha, beta", &[4608, 1536, 16, 16]),
            ("attention: q, k, v", &[2048, 256, 256]),
            ("feed-forward: gate, up", &[4352, 4352]),
            ("two small", &[16, 48]),
            ("odd tiles", &[160, 16, 400, 32]),
        ];
        let mut failures = 0usize;
        let timed = std::env::var_os("TIMED").is_some();
        for m in [1u32, 2, 3, 8] {
            for (label, ns) in sets {
                let kk = k as usize;
                let data: Vec<DeviceBuffer> = ns
                    .iter()
                    .map(|&n| {
                        let bytes: Vec<u8> = (0..n as usize * kk / 2)
                            .map(|_| (next() >> 32) as u8)
                            .collect();
                        let b = card.alloc(bytes.len())?;
                        b.write(&bytes)?;
                        Ok(b)
                    })
                    .collect::<R<_>>()?;
                let scale: Vec<DeviceBuffer> = ns
                    .iter()
                    .map(|&n| {
                        let bytes: Vec<u8> = (0..n as usize * kk / 32)
                            .map(|_| 112 + (next() % 16) as u8)
                            .collect();
                        let b = card.alloc(bytes.len())?;
                        b.write(&bytes)?;
                        Ok(b)
                    })
                    .collect::<R<_>>()?;
                let mm = m as usize;
                let xb = card.alloc(mm * kk)?;
                xb.write(
                    &(0..mm * kk)
                        .map(|_| (next() >> 32) as u8)
                        .collect::<Vec<_>>(),
                )?;
                let xsf = card.alloc(mm * kk / 8)?;
                let factors: Vec<u8> = (0..mm * kk / 32)
                    .flat_map(|_| {
                        (f32::from_bits((120 + (next() % 12) as u32) << 23)).to_le_bytes()
                    })
                    .collect();
                xsf.write(&factors)?;
                let out_alone: Vec<DeviceBuffer> = ns
                    .iter()
                    .map(|&n| Ok(card.alloc(mm * n as usize * 4)?))
                    .collect::<R<_>>()?;
                let out_group: Vec<DeviceBuffer> = ns
                    .iter()
                    .map(|&n| Ok(card.alloc(mm * n as usize * 4)?))
                    .collect::<R<_>>()?;
                for b in out_alone.iter().chain(&out_group) {
                    b.fill(0xee)?;
                }
                let run_alone = || -> R<()> {
                    for (i, &n) in ns.iter().enumerate() {
                        let g =
                            s8::launch_config_pieces(k, n, m, 8).map_err(|x| format!("{x:?}"))?;
                        alone.launch(
                            g.grid,
                            g.block,
                            0,
                            &[
                                Arg::Ptr(&data[i]),
                                Arg::Ptr(&scale[i]),
                                Arg::Ptr(&xb),
                                Arg::Ptr(&xsf),
                                Arg::Ptr(&out_alone[i]),
                                Arg::U32(k),
                                Arg::U32(n),
                                Arg::U32(m),
                            ],
                            None,
                        )?;
                    }
                    Ok(())
                };
                let run_group = || -> R<()> {
                    let g = s8::grouped_launch_config(k, ns, m).map_err(|x| format!("{x:?}"))?;
                    let mut arguments = Vec::new();
                    for i in 0..ns.len() {
                        arguments.extend([
                            Arg::Ptr(&data[i]),
                            Arg::Ptr(&scale[i]),
                            Arg::Ptr(&out_group[i]),
                        ]);
                    }
                    arguments.extend([Arg::Ptr(&xb), Arg::Ptr(&xsf), Arg::U32(k), Arg::U32(m)]);
                    arguments.extend(ns.iter().map(|&n| Arg::U32(n)));
                    grouped[ns.len() - 2]
                        .1
                        .launch(g.grid, g.block, 0, &arguments, None)?;
                    Ok(())
                };
                run_alone()?;
                run_group()?;
                card.synchronize()?;
                let mut differing = 0usize;
                let mut written = 0usize;
                for (i, &n) in ns.iter().enumerate() {
                    let len = mm * n as usize * 4;
                    let (mut a, mut b) =
                        (vec![0u8; out_alone[i].len()], vec![0u8; out_group[i].len()]);
                    out_alone[i].read(&mut a)?;
                    out_group[i].read(&mut b)?;
                    differing += a[..len]
                        .iter()
                        .zip(&b[..len])
                        .filter(|(p, q)| p != q)
                        .count();
                    written += a[..len].iter().filter(|&&v| v != 0xee).count();
                }
                println!("m {m} {label}: {differing} differing output bytes ({written} written)");
                if differing != 0 || written == 0 {
                    failures += 1;
                }
                if timed {
                    for _ in 0..40 {
                        run_alone()?;
                        run_group()?;
                    }
                    card.synchronize()?;
                }
            }
        }
        if failures > 0 {
            return Err(format!("{failures} sets differ").into());
        }
        println!("all sets bit-identical");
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
