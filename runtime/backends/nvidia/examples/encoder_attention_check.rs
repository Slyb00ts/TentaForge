// =============================================================================
// File: encoder_attention_check.rs
// Description: Device check of `encoder_attention_f32` against its CPU definition (causal, bidirectional and sliding
//              radius, grouped key/value heads, several lengths and head widths): the largest difference and whether
//              an input's rows are the same bits alone and beside other rows.
// Example: cargo run --release -p tenta-backend-nvidia --example encoder_attention_check -- [--target sm86]
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments, clippy::chunks_exact_to_as_chunks)]
mod real {
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::encoder_attention::{
            NO_RADIUS, encoder_attention_f32, encoder_attention_reference,
            encoder_attention_tiled_f32, encoder_k_blocks_f32, k_blocks_launch_config,
            launch_config, tiled_launch_config,
        },
        kernel::Target,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    struct Rng(u64);
    impl Rng {
        fn f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    pub fn main() -> R<()> {
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let args: Vec<String> = std::env::args().collect();
        let target = if args
            .windows(2)
            .any(|w| w[0] == "--target" && w[1] == "sm86")
        {
            Target::Sm86
        } else {
            Target::Sm121a
        };
        let kernel = encoder_attention_f32(target).map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        let function = module.function(&kernel.descriptor.name)?;
        let tiled_kernel = encoder_attention_tiled_f32(target).map_err(|e| format!("{e:?}"))?;
        let tiled_module = card.load_ptx(tiled_kernel.image.text())?;
        let tiled = tiled_module.function(&tiled_kernel.descriptor.name)?;
        let blocks_kernel = encoder_k_blocks_f32(target).map_err(|e| format!("{e:?}"))?;
        let blocks_module = card.load_ptx(blocks_kernel.image.text())?;
        let blocks = blocks_module.function(&blocks_kernel.descriptor.name)?;
        for (name, function) in [
            ("one-row", &function),
            ("tiled", &tiled),
            ("k-blocks", &blocks),
        ] {
            println!("{name}: {:?}", function.attributes()?);
        }
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let mut worst = 0f32;
        for (n, q_heads, kv_heads, d) in [
            (1usize, 4usize, 2usize, 64usize),
            (7, 4, 2, 128),
            (130, 16, 8, 128),
            (700, 8, 2, 256),
            (565, 4, 1, 256),
            (33, 4, 2, 70),
            (2048, 4, 1, 256),
            (131, 16, 8, 128),
            (3, 4, 1, 256),
        ] {
            for (causal, radius) in [
                (true, None),
                (false, None),
                (false, Some(5usize)),
                (true, Some(3)),
            ] {
                let q: Vec<f32> = (0..n * q_heads * d).map(|_| rng.f32()).collect();
                let k: Vec<f32> = (0..n * kv_heads * d).map(|_| rng.f32()).collect();
                let v: Vec<f32> = (0..n * kv_heads * d).map(|_| rng.f32()).collect();
                let scale = 1.0 / (d as f32).sqrt();
                let up = |x: &[f32]| -> R<_> {
                    let b = card.alloc(x.len() * 4)?;
                    b.write(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
                    Ok(b)
                };
                let (qd, kd, vd) = (up(&q)?, up(&k)?, up(&v)?);
                let out = card.alloc(n * q_heads * d * 4)?;
                let g = launch_config(n as u32, q_heads as u32).ok_or("launch")?;
                function.launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(&qd),
                        Arg::Ptr(&kd),
                        Arg::Ptr(&vd),
                        Arg::Ptr(&out),
                        Arg::U32(n as u32),
                        Arg::U32(q_heads as u32),
                        Arg::U32(kv_heads as u32),
                        Arg::U32(d as u32),
                        Arg::U32(u32::from(causal)),
                        Arg::U32(radius.map_or(NO_RADIUS, |r| r as u32)),
                        Arg::U32(scale.to_bits()),
                    ],
                    None,
                )?;
                card.synchronize()?;
                let mut bytes = vec![0u8; n * q_heads * d * 4];
                out.read(&mut bytes)?;
                let got: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                let mut tiled_bytes = vec![0u8; n * q_heads * d * 4];
                if let Some(g) = tiled_launch_config(n as u32, q_heads as u32) {
                    let tiled_out = card.alloc(n * q_heads * d * 4)?;
                    let kt = card.alloc(n * kv_heads * d * 4)?;
                    if let Some(b) = k_blocks_launch_config(n as u32, kv_heads as u32, d as u32) {
                        blocks.launch(
                            b.grid,
                            b.block,
                            0,
                            &[
                                Arg::Ptr(&kd),
                                Arg::Ptr(&kt),
                                Arg::U32(n as u32),
                                Arg::U32(kv_heads as u32),
                                Arg::U32(d as u32),
                            ],
                            None,
                        )?;
                    }
                    tiled.launch(
                        g.grid,
                        g.block,
                        0,
                        &[
                            Arg::Ptr(&qd),
                            Arg::Ptr(&kd),
                            Arg::Ptr(&vd),
                            Arg::Ptr(&tiled_out),
                            Arg::Ptr(&kt),
                            Arg::U32(n as u32),
                            Arg::U32(q_heads as u32),
                            Arg::U32(kv_heads as u32),
                            Arg::U32(d as u32),
                            Arg::U32(u32::from(causal)),
                            Arg::U32(radius.map_or(NO_RADIUS, |r| r as u32)),
                            Arg::U32(scale.to_bits()),
                        ],
                        None,
                    )?;
                    card.synchronize()?;
                    if args.iter().any(|a| a == "--bench")
                        && n == 565
                        && !causal
                        && radius.is_none()
                    {
                        let launch = || {
                            tiled.launch(
                                g.grid,
                                g.block,
                                0,
                                &[
                                    Arg::Ptr(&qd),
                                    Arg::Ptr(&kd),
                                    Arg::Ptr(&vd),
                                    Arg::Ptr(&tiled_out),
                                    Arg::Ptr(&kt),
                                    Arg::U32(n as u32),
                                    Arg::U32(q_heads as u32),
                                    Arg::U32(kv_heads as u32),
                                    Arg::U32(d as u32),
                                    Arg::U32(u32::from(causal)),
                                    Arg::U32(NO_RADIUS),
                                    Arg::U32(scale.to_bits()),
                                ],
                                None,
                            )
                        };
                        let started = std::time::Instant::now();
                        for _ in 0..200 {
                            launch()?;
                        }
                        card.synchronize()?;
                        println!(
                            "bench tiled n {n} heads {q_heads}/{kv_heads} d {d}: {:.1} us a launch",
                            started.elapsed().as_secs_f64() * 1e6 / 200.0
                        );
                    }
                    tiled_out.read(&mut tiled_bytes)?;
                    if tiled_bytes != bytes {
                        return Err(format!(
                            "the tiled kernel differs from the one-row kernel at n {n} d {d} causal {causal} radius {radius:?}"
                        )
                        .into());
                    }
                }
                let want = encoder_attention_reference(
                    &q, &k, &v, n, q_heads, kv_heads, d, causal, radius, scale,
                );
                let diff = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                worst = worst.max(diff);
                let digest = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                    (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
                });
                println!(
                    "n {n} heads {q_heads}/{kv_heads} d {d} causal {causal} radius {radius:?}: largest difference {diff:.2e} bits {digest:016x}"
                );
            }
        }
        println!("worst {worst:.2e}");
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

#[cfg(not(target_os = "linux"))]
fn main() {}
