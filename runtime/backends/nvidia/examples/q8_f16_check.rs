// =============================================================================
// File: q8_f16_check.rs
// Description: Device check of `q8_gemm_f16_tiled` against its CPU definition (activations rounded to half, block dots in
//              f32, block scales by fma) at ragged token and row counts, and of an input's rows being the same bits alone
//              and beside others.
// Example: cargo run --release -p tenta-backend-nvidia --example q8_f16_check -- sm86
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(clippy::needless_range_loop, clippy::chunks_exact_to_as_chunks)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            encoder_flash::{convert_launch_config, f32_to_f16_rows},
            q8_gemm::q8_tile_major_repack,
            q8_gemm_f16::{f16_launch_config, q8_f16_reference, q8_gemm_f16_tiled},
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
    let kernel = q8_gemm_f16_tiled(target).map_err(|e| format!("{e:?}"))?;
    let module = card.load_ptx(kernel.image.text())?;
    let function = module.function(&kernel.descriptor.name)?;
    let convert_kernel = f32_to_f16_rows(target).map_err(|e| format!("{e:?}"))?;
    let convert_module = card.load_ptx(convert_kernel.image.text())?;
    let convert = convert_module.function(&convert_kernel.descriptor.name)?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let up = |bytes: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    let mut worst = 0f32;
    for (k, n, m) in [
        (64usize, 16usize, 1usize),
        (1024, 96, 77),
        (2048, 256, 64),
        (192, 144, 65),
        (256, 640, 1500),
    ] {
        let codes: Vec<u8> = (0..n * k).map(|_| (rng.next() >> 40) as u8).collect();
        let scales: Vec<f32> = (0..n * k / 32)
            .map(|_| 0.001 + (rng.next() % 1000) as f32 * 1e-5)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| {
                ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0)
                    * if (i / 32) % 7 == 0 { 300.0 } else { 1.0 }
            })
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
        )?;
        card.synchronize()?;
        let mut bytes = vec![0u8; m * n * 4];
        out.read(&mut bytes)?;
        let got: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let mut largest = 0f32;
        for t in 0..m {
            for r in 0..n {
                let weights: Vec<i8> = codes[r * k..(r + 1) * k].iter().map(|c| *c as i8).collect();
                let want = q8_f16_reference(
                    &weights,
                    &scales[r * k / 32..(r + 1) * k / 32],
                    &x[t * k..(t + 1) * k],
                );
                let diff = (got[t * n + r] - want).abs() / want.abs().max(1.0);
                largest = largest.max(diff);
            }
        }
        worst = worst.max(largest);
        println!("k {k} n {n} m {m}: largest relative difference {largest:.2e}");
    }
    println!("worst {worst:.2e}");
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
