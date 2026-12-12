// =============================================================================
// File: q8_step_bench.rs
// Description: Time and output digest of the drafter's prompt products over its image's steps, `q8_step_gemm_f16` and
//              `q8_step_gemm_f16_wide`, at the Gemma 4 31B DFlash drafter's shapes: microseconds a launch, TFLOP/s, the
//              tile `step_wide` chooses on the card, and an FNV digest of the output (the two must agree).
// Example: cargo run --release -p tenta-backend-nvidia --example q8_step_bench
// =============================================================================

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::q8_gemm_f16::{
            f16_launch_config, f16_step_wide_launch_config, q8_step_gemm_f16,
            q8_step_gemm_f16_wide, step_wide,
        },
        kernel::Target,
    };
    use tenta_execution_artifact::{DFLASH_Q8_STEP_BYTES, dflash_q8_step_offset};
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let card = Driver::load()?.open(0)?;
    let up = |bytes: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    let multiprocessors = card.info().multiprocessors;
    let mut kernels = Vec::new();
    for (wide, kernel) in [
        (false, q8_step_gemm_f16(Target::Sm121a)),
        (true, q8_step_gemm_f16_wide(Target::Sm121a)),
    ] {
        let kernel = kernel.map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        let function = module.function(&kernel.descriptor.name)?;
        kernels.push((wide, module, function));
    }
    for (name, k, n, m) in [
        ("fc tap", 5376usize, 5376usize, 2048usize),
        ("context k/v", 5376usize, 1024usize, 2048usize),
        ("context k/v", 5376usize, 1024usize, 640usize),
        ("context k/v", 5376usize, 1024usize, 384usize),
        ("fc tap", 5376usize, 5376usize, 128usize),
        ("gate/up", 5376usize, 10752usize, 128usize),
        ("down", 10752usize, 5376usize, 96usize),
    ] {
        let steps = k / 256;
        let mut image = vec![0_u8; n * steps * DFLASH_Q8_STEP_BYTES];
        for row in 0..n {
            for step in 0..steps {
                let at = dflash_q8_step_offset(row, step, steps);
                for block in 0..8 {
                    // a half scale in [2^-10, 2^-9)
                    let bits: u16 = (5 << 10) | (next() % 1024) as u16;
                    image[at + 2 * block..at + 2 * block + 2].copy_from_slice(&bits.to_le_bytes());
                }
                for within in 0..256 {
                    image[at + 16 + within] = (next() >> 40) as u8;
                }
            }
        }
        // halves in (-1, 1): exponent 0..14, random mantissa and sign
        let x: Vec<u8> = (0..m * k)
            .flat_map(|_| {
                let r = next();
                let bits = ((r & 1) << 15) as u16
                    | ((10 + (r >> 8) % 5) << 10) as u16
                    | ((r >> 20) % 1024) as u16;
                bits.to_le_bytes()
            })
            .collect();
        let (wd, xd) = (up(&image)?, up(&x)?);
        let out = card.alloc(m * n * 4)?;
        for (wide, _module, function) in &kernels {
            let g = if *wide {
                f16_step_wide_launch_config(k as u32, n as u32, m as u32)
            } else {
                f16_launch_config(k as u32, n as u32, m as u32)
            }
            .ok_or("launch")?;
            let dynamic = &g.dynamic_shared_bytes;
            let chosen = step_wide(n as u32, m as u32, multiprocessors) == *wide;
            let launch = || {
                function.launch(
                    g.grid,
                    g.block,
                    *dynamic,
                    &[
                        Arg::Ptr(&wd),
                        Arg::Ptr(&xd),
                        Arg::Ptr(&out),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(m as u32),
                    ],
                    None,
                )
            };
            for _ in 0..5 {
                launch()?;
            }
            card.synchronize()?;
            let rounds = 50;
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                launch()?;
            }
            card.synchronize()?;
            let micros = started.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);
            let mut bytes = vec![0u8; m * n * 4];
            out.read(&mut bytes)?;
            let digest = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
            });
            let flops = 2.0 * (n * k * m) as f64;
            println!(
                "{name:<14} k {k} n {n} m {m} wide {wide:<5} dyn {dynamic:>6} chosen {chosen:<5}: {micros:8.1} us {:6.1} TFLOP/s bits {digest:016x}",
                flops / micros / 1e6
            );
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
