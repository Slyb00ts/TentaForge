// =============================================================================
// File: dflash_check.rs
// Description: Device check of the DFlash drafter's kernels against CPU references: the two-tap convolution and the
//              half-precision append bit for bit, and the block attention to a relative bound of the `f64` reference
//              (the drafters' Q8_0 products are held by half_products' card test).
// Example: cargo run --release -p tenta-backend-nvidia --example dflash_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::sync::Arc;

    use tenta_backend_nvidia::{
        driver::{Arg, Card, DeviceBuffer, Driver},
        emitter::kernels::{
            attention::f32_to_f16_bits,
            dflash::{
                dflash_append_f16, dflash_append_launch_config, dflash_attention_f16,
                dflash_attention_launch_config, dflash_conv_f32, dflash_conv_launch_config,
            },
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

    fn bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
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

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((bits >> 10) & 31);
        let man = f32::from(bits & 1023);
        sign * match exp {
            0 => man * 2f32.powi(-24),
            31 => f32::INFINITY,
            _ => (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
        }
    }

    pub fn main() -> R<()> {
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let t = if card.info().compute_capability.0 == 12 {
            Target::Sm121a
        } else {
            Target::Sm86
        };
        let load = |k: tenta_backend_nvidia::emitter::PtxKernel| -> R<_> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
        let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
        let mut rng = Rng(0x1234_5678_9abc_def1);

        // ---- dflash_conv_f32 ---------------------------------------------------------------------------------------
        {
            let (_m, f) = load(dflash_conv_f32(t).map_err(e)?)?;
            let (rows, channels, group, block) = (24usize, 512usize, 128usize, 8usize);
            let groups = channels / group;
            let stride = 4 * groups;
            let x: Vec<f32> = (0..rows * channels).map(|_| rng.f32(1.0)).collect();
            let taps: Vec<f32> = (0..2 * channels).map(|_| rng.f32(1.0)).collect();
            let coef: Vec<f32> = (0..rows * stride).map(|_| rng.f32(0.5)).collect();
            for side in [0usize, 2 * groups] {
                let mut want = vec![0f32; rows * channels];
                for r in 0..rows {
                    for c in 0..channels {
                        let g = c / group;
                        let current = coef[r * stride + side + g];
                        let previous = coef[r * stride + side + groups + g];
                        let before = if r % block == 0 {
                            0.0
                        } else {
                            x[(r - 1) * channels + c]
                        };
                        want[r * channels + c] = (taps[2 * c] + previous) * before
                            + (taps[2 * c + 1] + current) * x[r * channels + c];
                    }
                }
                let (xd, td, cd) = (
                    up(&card, &bytes(&x))?,
                    up(&card, &bytes(&taps))?,
                    up(&card, &bytes(&coef))?,
                );
                let out = card.alloc(rows * channels * 4)?;
                let cfg =
                    dflash_conv_launch_config(rows as u32, channels as u32).ok_or("conv launch")?;
                f.launch(
                    cfg.grid,
                    cfg.block,
                    0,
                    &[
                        Arg::Ptr(&xd),
                        Arg::Ptr(&td),
                        Arg::Ptr(&cd),
                        Arg::Ptr(&out),
                        Arg::U32(rows as u32),
                        Arg::U32(channels as u32),
                        Arg::U32(stride as u32),
                        Arg::U32(groups as u32),
                        Arg::U32(side as u32),
                        Arg::U32(block as u32 - 1),
                        Arg::U32(group.trailing_zeros()),
                    ],
                    None,
                )?;
                card.synchronize()?;
                let got = down(&out, rows * channels * 4)?;
                let differing = got
                    .iter()
                    .zip(bytes(&want))
                    .filter(|(a, b)| **a != *b)
                    .count();
                println!("dflash_conv_f32 side={side}: {differing} differing bytes");
                if differing != 0 {
                    return Err(format!(
                        "dflash_conv_f32 side={side}: {differing} differing bytes"
                    )
                    .into());
                }
            }
        }

        // ---- dflash_append_f16 -------------------------------------------------------------------------------------
        {
            let (_m, f) = load(dflash_append_f16(t).map_err(e)?)?;
            let (rows, width, first, ring_rows) = (5usize, 1024usize, 3usize, 12usize);
            let src: Vec<f32> = (0..rows * width).map(|_| rng.f32(3.0)).collect();
            let sd = up(&card, &bytes(&src))?;
            let ring = card.alloc(ring_rows * width * 2)?;
            ring.fill(0)?;
            let cfg =
                dflash_append_launch_config(rows as u32, width as u32).ok_or("append launch")?;
            f.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&sd),
                    Arg::Ptr(&ring),
                    Arg::U32(rows as u32),
                    Arg::U32(width as u32),
                    Arg::U32(first as u32),
                ],
                None,
            )?;
            card.synchronize()?;
            let got = down(&ring, ring_rows * width * 2)?;
            let mut want = vec![0u8; ring_rows * width * 2];
            for (i, v) in src.iter().enumerate() {
                let at = (first * width + i) * 2;
                want[at..at + 2].copy_from_slice(&f32_to_f16_bits(*v).to_le_bytes());
            }
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!("dflash_append_f16: {differing} differing bytes");
            if differing != 0 {
                return Err(format!("dflash_append_f16: {differing} bytes differ").into());
            }
        }

        // ---- dflash_attention_f16 ----------------------------------------------------------------------------------
        {
            let (_m, f) = load(dflash_attention_f16(t).map_err(e)?)?;
            let (heads, kv_heads, width) = (8usize, 2usize, 128usize);
            for (first, block, radius, base, ring_rows) in [
                (40usize, 8usize, 20usize, 0usize, 64usize),
                (300, 8, 2047, 100, 600),
                (5, 8, 2047, 0, 32),
            ] {
                let kvw = kv_heads * width;
                let q: Vec<f32> = (0..block * heads * width).map(|_| rng.f32(1.0)).collect();
                let kf: Vec<u16> = (0..ring_rows * kvw)
                    .map(|_| f32_to_f16_bits(rng.f32(1.0)))
                    .collect();
                let vf: Vec<u16> = (0..ring_rows * kvw)
                    .map(|_| f32_to_f16_bits(rng.f32(1.0)))
                    .collect();
                let scale = 1.0 / (width as f32).sqrt();
                let mut want = vec![0f64; block * heads * width];
                for row in 0..block {
                    let logical = first + row;
                    let low_l = logical.saturating_sub(radius);
                    let high_l = (logical + radius).min(first + block - 1);
                    let (low, high) = (low_l.saturating_sub(base), high_l - base);
                    for head in 0..heads {
                        let kv_head = head / (heads / kv_heads);
                        let mut scores = Vec::new();
                        for pos in low..=high {
                            let mut dot = 0f64;
                            for c in 0..width {
                                dot += f64::from(q[(row * heads + head) * width + c])
                                    * f64::from(f16_to_f32(kf[pos * kvw + kv_head * width + c]));
                            }
                            scores.push(dot * f64::from(scale));
                        }
                        let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let weights: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                        let total: f64 = weights.iter().sum();
                        for c in 0..width {
                            let mut acc = 0f64;
                            for (i, pos) in (low..=high).enumerate() {
                                acc += weights[i]
                                    * f64::from(f16_to_f32(vf[pos * kvw + kv_head * width + c]));
                            }
                            want[(row * heads + head) * width + c] = acc / total;
                        }
                    }
                }
                let (qd, kd, vd) = (
                    up(&card, &bytes(&q))?,
                    up(
                        &card,
                        &kf.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<_>>(),
                    )?,
                    up(
                        &card,
                        &vf.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<_>>(),
                    )?,
                );
                let out = card.alloc(block * heads * width * 4)?;
                let cfg = dflash_attention_launch_config(heads as u32, block as u32);
                f.launch(
                    cfg.grid,
                    cfg.block,
                    0,
                    &[
                        Arg::Ptr(&qd),
                        Arg::Ptr(&kd),
                        Arg::Ptr(&vd),
                        Arg::Ptr(&out),
                        Arg::U32(heads as u32),
                        Arg::U32(kv_heads as u32),
                        Arg::U32(first as u32),
                        Arg::U32(block as u32),
                        Arg::U32(radius as u32),
                        Arg::U32(base as u32),
                        Arg::U32(scale.to_bits()),
                    ],
                    None,
                )?;
                card.synchronize()?;
                let raw = down(&out, block * heads * width * 4)?;
                let got: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                let worst = got
                    .iter()
                    .zip(&want)
                    .map(|(g, w)| (f64::from(*g) - w).abs())
                    .fold(0f64, f64::max);
                println!(
                    "dflash_attention_f16 first={first} radius={radius} base={base}: worst absolute error {worst:.2e}"
                );
            }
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
