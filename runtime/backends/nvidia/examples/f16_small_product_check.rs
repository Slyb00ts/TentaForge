// =============================================================================
// File: f16_small_product_check.rs
// Description: Device check that the small-token products (`q8_gemm_f16_small`, `affine_gemm_f16_small`) answer the bytes of the
//              tiled products on the product shapes of the encoder families (jina, Nemotron, EmbeddingGemma 2, Qwen3-Reranker 0.6B
//              and 4B) for every token count from 1 to 64 and the counts around the small kernel's limit of 320 (above it the check compares the
//              tiled kernel with itself on a second launch).
// Example: cargo run --release -p tenta-backend-nvidia --example f16_small_product_check -- sm86
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(clippy::chunks_exact_to_as_chunks)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            encoder_flash::{convert_launch_config, f32_to_f16_rows},
            q8_gemm::q8_tile_major_repack,
            q8_gemm_f16::{
                affine_gemm_f16_small, affine_gemm_f16_tiled, block_sums_f16,
                block_sums_launch_config, f16_launch_config, f16_small, f16_small_launch_config,
                q8_gemm_f16_small, q8_gemm_f16_tiled,
            },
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
    let target = if std::env::args().any(|a| a == "sm86") {
        Target::Sm86
    } else {
        Target::Sm121a
    };
    let card = Driver::load()?.open(0)?;
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let (_a, q8_tiled) = load(q8_gemm_f16_tiled(target).map_err(e)?)?;
    let (_b, q8_small) = load(q8_gemm_f16_small(target).map_err(e)?)?;
    let (_c, af_tiled) = load(affine_gemm_f16_tiled(target).map_err(e)?)?;
    let (_d, af_small) = load(affine_gemm_f16_small(target).map_err(e)?)?;
    let (_f, convert) = load(f32_to_f16_rows(target).map_err(e)?)?;
    let (_g, sums) = load(block_sums_f16(target).map_err(e)?)?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let up = |bytes: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    // (k, n): the product shapes of jina v5 small, Nemotron 1B, EmbeddingGemma 2, Qwen3-Reranker 0.6B and 4B (and ragged ones)
    let shapes = [
        (1024usize, 2048usize),
        (1024, 1024),
        (2048, 1024),
        (1024, 3072),
        (3072, 1024),
        (2048, 2048),
        (2048, 8192),
        (8192, 2048),
        (768, 768),
        (768, 1152),
        (1152, 768),
        (768, 2048),
        (2560, 4096),
        (4096, 2560),
        (2560, 9728),
        (9728, 2560),
        (2560, 1024),
        (192, 144),
        (64, 16),
    ];
    let mut checked = 0usize;
    for (k, n) in shapes {
        let m_max = 400usize;
        let counts: Vec<usize> = (1..=64)
            .chain([
                65, 100, 127, 128, 129, 200, 255, 256, 257, 319, 320, 321, 400,
            ])
            .collect();
        let x: Vec<f32> = (0..m_max * k)
            .map(|i| {
                ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0)
                    * if (i / 32) % 7 == 0 { 30.0 } else { 1.0 }
            })
            .collect();
        let codes: Vec<u8> = (0..n * k).map(|_| (rng.next() >> 40) as u8).collect();
        let affine_codes: Vec<u8> = codes.iter().map(|c| c & 15).collect();
        let scales: Vec<f32> = (0..n * k / 32)
            .map(|_| 0.002 + (rng.next() % 1000) as f32 * 1e-5)
            .collect();
        let biases: Vec<f32> = scales
            .iter()
            .map(|s| -s * 7.5 + (rng.next() % 100) as f32 * 1e-5)
            .collect();
        let (q8w, afw) = (
            up(&q8_tile_major_repack(&codes, n, k))?,
            up(&q8_tile_major_repack(&affine_codes, n, k))?,
        );
        let (sd, bd) = (up(&f32s(&scales))?, up(&f32s(&biases))?);
        let xf = up(&f32s(&x))?;
        let xd = card.alloc(m_max * k * 2)?;
        let c = convert_launch_config((m_max * k) as u32).ok_or("convert")?;
        convert.launch(
            c.grid,
            c.block,
            0,
            &[Arg::Ptr(&xf), Arg::Ptr(&xd), Arg::U32((m_max * k) as u32)],
            None,
        )?;
        let xs = card.alloc(m_max * k / 32 * 4)?;
        let total = (m_max * k / 32) as u32;
        let c = block_sums_launch_config(total).ok_or("sums")?;
        sums.launch(
            c.grid,
            c.block,
            0,
            &[Arg::Ptr(&xd), Arg::Ptr(&xs), Arg::U32(total)],
            None,
        )?;
        for &m in &counts {
            let cfg_tiled =
                f16_launch_config(k as u32, n as u32, m as u32).ok_or("tiled launch")?;
            let cfg_small = f16_small_launch_config(k as u32, n as u32, m as u32);
            assert_eq!(cfg_small.is_some(), f16_small(m as u32) && k % 128 == 0);
            for affine in [false, true] {
                let run = |function: &tenta_backend_nvidia::driver::Function,
                           cfg: &tenta_backend_nvidia::kernel::LaunchConfig|
                 -> Result<Vec<u8>, Box<dyn std::error::Error>> {
                    let out = card.alloc(m * n * 4)?;
                    out.fill(0xa5)?;
                    if affine {
                        function.launch(
                            cfg.grid,
                            cfg.block,
                            0,
                            &[
                                Arg::Ptr(&afw),
                                Arg::Ptr(&sd),
                                Arg::Ptr(&bd),
                                Arg::Ptr(&xd),
                                Arg::Ptr(&xs),
                                Arg::Ptr(&out),
                                Arg::U32(k as u32),
                                Arg::U32(n as u32),
                                Arg::U32(m as u32),
                            ],
                            None,
                        )?;
                    } else {
                        function.launch(
                            cfg.grid,
                            cfg.block,
                            0,
                            &[
                                Arg::Ptr(&q8w),
                                Arg::Ptr(&sd),
                                Arg::Ptr(&xd),
                                Arg::Ptr(&out),
                                Arg::U32(k as u32),
                                Arg::U32(n as u32),
                                Arg::U32(m as u32),
                            ],
                            None,
                        )?;
                    }
                    card.synchronize()?;
                    let mut bytes = vec![0u8; m * n * 4];
                    out.read(&mut bytes)?;
                    Ok(bytes)
                };
                let tiled = run(if affine { &af_tiled } else { &q8_tiled }, &cfg_tiled)?;
                let other = match &cfg_small {
                    Some(cfg) => run(if affine { &af_small } else { &q8_small }, cfg)?,
                    None => run(if affine { &af_tiled } else { &q8_tiled }, &cfg_tiled)?,
                };
                assert!(
                    tiled == other,
                    "k {k} n {n} m {m} affine {affine}: the small-token product differs from the tiled one"
                );
                checked += 1;
            }
        }
        println!(
            "k {k} n {n}: tokens 1..=64 and {:?}, Q8 and affine, byte-identical",
            &counts[64..]
        );
    }
    println!("{checked} launches compared, all byte-identical");
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
