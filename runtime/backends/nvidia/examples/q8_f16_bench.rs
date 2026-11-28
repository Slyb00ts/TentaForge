// =============================================================================
// File: q8_f16_bench.rs
// Description: Time and output digest of `q8_gemm_f16_tiled` at the shapes of the encoders' products (Qwen3 4B reranker,
//              EmbeddingGemma 2, Jina v5 small): microseconds a launch, TFLOP/s, and an FNV digest of the output, so a
//              change of the kernel can be held to the same bits.
// Example: cargo run --release -p tenta-backend-nvidia --example q8_f16_bench -- [--target sm86]
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(clippy::chunks_exact_to_as_chunks)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            encoder_flash::{convert_launch_config, f32_to_f16_rows},
            q8_gemm::q8_tile_major_repack,
            q8_gemm_f16::{f16_launch_config, q8_gemm_f16_tiled},
        },
        kernel::Target,
    };

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }
    let args: Vec<String> = std::env::args().collect();
    let target = if args
        .windows(2)
        .any(|w| w[0] == "--target" && w[1] == "sm86")
    {
        Target::Sm86
    } else {
        Target::Sm121a
    };
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let kernel = q8_gemm_f16_tiled(target).map_err(|e| format!("{e:?}"))?;
    let module = card.load_ptx(kernel.image.text())?;
    let function = module.function(&kernel.descriptor.name)?;
    println!("{:?}", function.attributes()?);
    let convert_kernel = f32_to_f16_rows(target).map_err(|e| format!("{e:?}"))?;
    let convert_module = card.load_ptx(convert_kernel.image.text())?;
    let convert = convert_module.function(&convert_kernel.descriptor.name)?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let up = |bytes: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    // (name, k, n, m)
    let shapes: [(&str, usize, usize, usize); 14] = [
        ("4B gate/up", 2560, 9728, 640),
        ("4B down", 9728, 2560, 640),
        ("4B q", 2560, 4096, 640),
        ("4B o", 4096, 2560, 640),
        ("4B k/v", 2560, 1024, 640),
        ("4B gate/up m=64", 2560, 9728, 64),
        ("Gemma q", 768, 1024, 576),
        ("Gemma kv", 768, 256, 576),
        ("Gemma o", 1024, 768, 576),
        ("Gemma gate/up", 768, 1152, 576),
        ("Gemma down", 1152, 768, 576),
        ("Gemma ple", 768, 512, 576),
        ("Jina q", 1024, 2048, 576),
        ("Jina gate/up", 1024, 3072, 576),
    ];
    for (name, k, n, m) in shapes {
        let codes: Vec<u8> = (0..n * k).map(|_| (rng.next() >> 40) as u8).collect();
        let scales: Vec<f32> = (0..n * k / 32)
            .map(|_| 0.001 + (rng.next() % 1000) as f32 * 1e-5)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|_| (rng.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0)
            .collect();
        let wd = up(&q8_tile_major_repack(&codes, n, k))?;
        let sd = up(&scales
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>())?;
        let xf = up(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        let xd = card.alloc(m * k * 2)?;
        let c = convert_launch_config((m * k) as u32).ok_or("convert")?;
        convert.launch(
            c.grid,
            c.block,
            0,
            &[Arg::Ptr(&xf), Arg::Ptr(&xd), Arg::U32((m * k) as u32)],
            None,
        )?;
        let out = card.alloc(m * n * 4)?;
        let g = f16_launch_config(k as u32, n as u32, m as u32).ok_or("launch")?;
        let launch = || {
            function.launch(
                g.grid,
                g.block,
                0,
                &[
                    Arg::Ptr(&wd),
                    Arg::Ptr(&sd),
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
        let rounds = 100;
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
            "{name:<18} k {k:<5} n {n:<5} m {m:<4} grid {:?}: {micros:8.1} us {:6.1} TFLOP/s bits {digest:016x}",
            g.grid,
            flops / micros / 1e6
        );
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
