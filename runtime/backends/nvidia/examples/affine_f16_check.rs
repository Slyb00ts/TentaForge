// =============================================================================
// File: affine_f16_check.rs
// Description: Device check of `affine_gemm_f16_tiled` (MLX affine weights: unsigned codes, per-block scale and bias,
//              the bias applied to the block's sum of half activations) against its f64 definition at ragged token and
//              row counts, at the code widths 4 and 8.
// Example: cargo run --release -p tenta-backend-nvidia --example affine_f16_check -- sm86
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(clippy::needless_range_loop, clippy::chunks_exact_to_as_chunks)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            encoder_flash::{convert_launch_config, f32_to_f16_rows},
            q8_gemm::q8_tile_major_repack,
            q8_gemm_f16::{
                affine_f16_reference, affine_gemm_f16_tiled, block_sums_f16,
                block_sums_launch_config, f16_launch_config,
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
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let (_a, function) = load(affine_gemm_f16_tiled(target).map_err(|e| format!("{e:?}"))?)?;
    let (_b, convert) = load(f32_to_f16_rows(target).map_err(|e| format!("{e:?}"))?)?;
    let (_c, sums) = load(block_sums_f16(target).map_err(|e| format!("{e:?}"))?)?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let up = |bytes: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut worst = 0f64;
    for (bits, k, n, m) in [
        (4u32, 64usize, 16usize, 1usize),
        (4, 1024, 96, 77),
        (8, 2048, 256, 64),
        (4, 192, 144, 65),
        (8, 256, 640, 1500),
    ] {
        let top = (1u64 << bits) - 1;
        let codes: Vec<u8> = (0..n * k).map(|_| (rng.next() % (top + 1)) as u8).collect();
        let scales: Vec<f32> = (0..n * k / 32)
            .map(|_| 0.002 + (rng.next() % 1000) as f32 * 1e-5)
            .collect();
        // an MLX bias sits near -scale * (half the code range): the terms cancel
        let biases: Vec<f32> = scales
            .iter()
            .map(|s| -s * (top as f32 / 2.0) + (rng.next() % 100) as f32 * 1e-5)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| {
                ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0)
                    * if (i / 32) % 7 == 0 { 30.0 } else { 1.0 }
            })
            .collect();
        let wd = up(&q8_tile_major_repack(&codes, n, k))?;
        let sd = up(&f32s(&scales))?;
        let bd = up(&f32s(&biases))?;
        let xf = up(&f32s(&x))?;
        let xd = card.alloc(m * k * 2)?;
        let c = convert_launch_config((m * k) as u32).ok_or("convert")?;
        convert.launch(
            c.grid,
            c.block,
            0,
            &[Arg::Ptr(&xf), Arg::Ptr(&xd), Arg::U32((m * k) as u32)],
            None,
        )?;
        let xs = card.alloc(m * k / 32 * 4)?;
        let total = (m * k / 32) as u32;
        let c = block_sums_launch_config(total).ok_or("sums")?;
        sums.launch(
            c.grid,
            c.block,
            0,
            &[Arg::Ptr(&xd), Arg::Ptr(&xs), Arg::U32(total)],
            None,
        )?;
        let out = card.alloc(m * n * 4)?;
        let g = f16_launch_config(k as u32, n as u32, m as u32).ok_or("launch")?;
        function.launch(
            g.grid,
            g.block,
            0,
            &[
                Arg::Ptr(&wd),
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
        card.synchronize()?;
        let mut bytes = vec![0u8; m * n * 4];
        out.read(&mut bytes)?;
        let got: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let mut largest = 0f64;
        for t in 0..m {
            for r in 0..n {
                let want = affine_f16_reference(
                    &codes[r * k..(r + 1) * k],
                    &scales[r * k / 32..(r + 1) * k / 32],
                    &biases[r * k / 32..(r + 1) * k / 32],
                    &x[t * k..(t + 1) * k],
                );
                let diff = (f64::from(got[t * n + r]) - want).abs() / want.abs().max(1.0);
                largest = largest.max(diff);
            }
        }
        worst = worst.max(largest);
        println!("bits {bits} k {k} n {n} m {m}: largest relative difference {largest:.2e}");
    }
    println!("worst {worst:.2e}");
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
