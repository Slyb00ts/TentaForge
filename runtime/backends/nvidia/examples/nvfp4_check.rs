// =============================================================================
// File: nvfp4_check.rs
// Description: Device check of the NVFP4 W4A4 path against CPU references: the activation quantiser (scale byte and
//              code bytes, bit for bit), then the tile-major decode product over random NVFP4 weights and the
//              quantised activations (relative bound of an `f64` sum, and a token's row independent of its neighbours).
// Example: cargo run --release -p tenta-backend-nvidia --example nvfp4_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::needless_range_loop, clippy::chunks_exact_to_as_chunks)]
mod real {
    use std::sync::Arc;

    use tenta_backend_nvidia::{
        driver::{Arg, Card, DeviceBuffer, Driver},
        emitter::kernels::{
            mxfp4_gemm::{
                launch_config, launch_config_tiled, nvfp4_scale_tile_major_repack,
                nvfp4_w4a4_gemm_tile_major, nvfp4_w4a4_gemm_tiled, tile_major_repack,
            },
            mxfp4_quantize::{launch_config as quant_config, nvfp4_quantize_f32},
        },
        kernel::Target,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f32(&mut self, scale: f32) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        }
    }

    fn up(card: &Arc<Card>, data: &[u8]) -> R<DeviceBuffer> {
        let b = card.alloc(data.len().max(16))?;
        b.write(data)?;
        Ok(b)
    }

    fn down(b: &DeviceBuffer, len: usize) -> R<Vec<u8>> {
        let mut out = vec![0u8; len];
        b.read(&mut out)?;
        Ok(out)
    }

    /// The value of an unsigned E4M3 byte (bit 7 clear).
    fn e4m3(byte: u8) -> f32 {
        let (e, m) = (i32::from(byte >> 3), i32::from(byte & 7));
        if e == 0 {
            m as f32 / 8.0 * 2f32.powi(-6)
        } else {
            (1.0 + m as f32 / 8.0) * 2f32.powi(e - 7)
        }
    }

    /// `cvt.rn.satfinite.e4m3`: the nearest finite E4M3 magnitude, ties to the even code.
    fn to_e4m3(x: f32) -> u8 {
        let mut best = 0u8;
        for byte in 0..=0x7eu8 {
            let (d, b) = ((e4m3(byte) - x).abs(), (e4m3(best) - x).abs());
            if d < b || (d == b && byte % 2 == 0) {
                best = byte;
            }
        }
        best
    }

    const E2M1_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    /// The E2M1_VALUES code of `y`: nearest, ties to the even code, saturated at 6.
    fn to_e2m1(y: f32) -> u8 {
        let a = y.abs();
        let mut best = 0usize;
        for code in 0..8 {
            let (d, b) = ((E2M1_VALUES[code] - a).abs(), (E2M1_VALUES[best] - a).abs());
            if d < b || (d == b && code % 2 == 0) {
                best = code;
            }
        }
        (best as u8) | if y < 0.0 && best != 0 { 8 } else { 0 }
    }

    fn e2m1_value(code: u8) -> f32 {
        let v = E2M1_VALUES[usize::from(code & 7)];
        if code & 8 != 0 { -v } else { v }
    }

    /// The CPU quantiser: code bytes (`k / 2` a row) and scale bytes (`k / 16` a row).
    fn quantise(x: &[f32], m: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
        let mut data = vec![0u8; m * k / 2];
        let mut scales = vec![0u8; m * k / 16];
        for row in 0..m {
            for g in 0..k / 16 {
                let block = &x[row * k + 16 * g..][..16];
                let amax = block.iter().fold(0f32, |a, v| a.max(v.abs()));
                let byte = to_e4m3(amax / 6.0);
                let scale = e4m3(byte);
                scales[row * k / 16 + g] = byte;
                let codes: Vec<u8> = block
                    .iter()
                    .map(|v| if scale == 0.0 { 0 } else { to_e2m1(v / scale) })
                    .collect();
                for j in 0..8 {
                    data[row * k / 2 + 8 * g + j] = codes[j] | (codes[j + 8] << 4);
                }
            }
        }
        (data, scales)
    }

    fn dequantise(data: &[u8], scales: &[u8], m: usize, k: usize) -> Vec<f64> {
        let mut out = vec![0f64; m * k];
        for row in 0..m {
            for g in 0..k / 16 {
                let scale = f64::from(e4m3(scales[row * k / 16 + g]));
                for j in 0..8 {
                    let byte = data[row * k / 2 + 8 * g + j];
                    out[row * k + 16 * g + j] = f64::from(e2m1_value(byte & 15)) * scale;
                    out[row * k + 16 * g + j + 8] = f64::from(e2m1_value(byte >> 4)) * scale;
                }
            }
        }
        out
    }

    pub fn main() -> R<()> {
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let t = Target::Sm121a;
        let load = |k: tenta_backend_nvidia::emitter::PtxKernel| -> R<_> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
        let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
        let mut rng = Rng(0x2468_ace0_1357_9bdf);
        let (_qm, quant) = load(nvfp4_quantize_f32(t).map_err(e)?)?;
        let (_gm, gemm) = load(nvfp4_w4a4_gemm_tile_major(t, 1).map_err(e)?)?;
        let (_gm4, gemm4) = load(nvfp4_w4a4_gemm_tile_major(t, 4).map_err(e)?)?;
        let (_gt, tiled) = load(nvfp4_w4a4_gemm_tiled(t).map_err(e)?)?;

        let (k, n, m) = (1024usize, 160usize, 77usize);
        // activations with blocks of very different magnitudes, some zero, some tiny
        let mut x: Vec<f32> = (0..m * k)
            .map(|i| {
                let magnitude = match (i / 16) % 7 {
                    0 => 1e-4,
                    1 => 0.0,
                    2 => 30.0,
                    _ => 1.0,
                };
                rng.f32(magnitude)
            })
            .collect();
        x[5] = 3000.0; // past 448 * 6 in a block of small values: saturates the scale
        let xd = up(
            &card,
            &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )?;
        let qd = card.alloc(m * k / 2)?;
        let qs = card.alloc(m * k / 16)?;
        let q = quant_config(k as u32, m as u32).map_err(|e| format!("{e:?}"))?;
        quant.launch(
            q.grid,
            q.block,
            0,
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&qd),
                Arg::Ptr(&qs),
                Arg::U32(k as u32),
                Arg::U32(m as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        let (want_data, want_scales) = quantise(&x, m, k);
        let got_data = down(&qd, m * k / 2)?;
        let got_scales = down(&qs, m * k / 16)?;
        let bad_data = got_data
            .iter()
            .zip(&want_data)
            .filter(|(a, b)| a != b)
            .count();
        let bad_scales = got_scales
            .iter()
            .zip(&want_scales)
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "nvfp4_quantize_f32 {m}x{k}: {bad_data} differing code bytes, {bad_scales} differing scale bytes"
        );

        // weights: random codes, scales in the range the resident layout admits
        let w_codes: Vec<u8> = (0..n * k / 2).map(|_| (rng.next() >> 33) as u8).collect();
        let w_scales: Vec<u8> = (0..n * k / 16)
            .map(|_| 20 + (rng.next() % 40) as u8)
            .collect();
        let scale2 = 0.0123f32;
        let wd = up(&card, &tile_major_repack(&w_codes, n, k))?;
        let ws = up(&card, &nvfp4_scale_tile_major_repack(&w_scales, n, k))?;
        let out = card.alloc(m * n * 4)?;
        let w_real = dequantise(&w_codes, &w_scales, n, k);
        let x_real = dequantise(&want_data, &want_scales, m, k);
        let want: Vec<f64> = (0..m * n)
            .map(|i| {
                let (token, row) = (i / n, i % n);
                (0..k)
                    .map(|c| w_real[row * k + c] * x_real[token * k + c])
                    .sum::<f64>()
                    * f64::from(scale2)
            })
            .collect();
        for (name, kernel, tokens) in [
            ("tm1", &gemm, m),
            ("tm4", &gemm4, m),
            ("tm4 (1 token)", &gemm4, 1),
            ("tiled", &tiled, m),
            ("tiled (9 tokens)", &tiled, 9),
        ] {
            let cfg = if name.starts_with("tiled") {
                launch_config_tiled(k as u32, n as u32, tokens as u32)
            } else {
                launch_config(k as u32, n as u32, tokens as u32)
            }
            .map_err(|e| format!("{e:?}"))?;
            kernel.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&wd),
                    Arg::Ptr(&ws),
                    Arg::Ptr(&qd),
                    Arg::Ptr(&qs),
                    Arg::Ptr(&out),
                    Arg::U32(k as u32),
                    Arg::U32(n as u32),
                    Arg::U32(tokens as u32),
                    Arg::U32(scale2.to_bits()),
                ],
                None,
            )?;
            card.synchronize()?;
            let got: Vec<f32> = down(&out, tokens * n * 4)?
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let mut worst = 0f64;
            for i in 0..tokens * n {
                let err = (f64::from(got[i]) - want[i]).abs() / want[i].abs().max(1e-9);
                worst = worst.max(err);
            }
            println!("nvfp4 {name}: {tokens} tokens, worst relative error {worst:.2e}");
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
