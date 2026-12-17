// =============================================================================
// File: dflash_check.rs
// Description: Device check of the DFlash drafter's kernels against CPU references: the Q8 step product and the two-tap
//              convolution bit for bit, the half-precision append bit for bit, and the block attention to a relative
//              bound of the `f64` reference.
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
                q8_launch_config, q8_small_launch_config, q8_small_paired, q8_step_gemm,
                q8_step_gemm_small,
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

        // ---- q8_step_gemm ------------------------------------------------------------------------------------------
        {
            let (_m, f) = load(q8_step_gemm(t).map_err(e)?)?;
            for (n, k, m) in [
                (96usize, 512usize, 37usize),
                (32, 256, 1),
                (64, 1024, 64),
                (128, 768, 8),
            ] {
                let steps = k / 256;
                let mut image = vec![0u8; n / 32 * steps * 32 * 272];
                let mut weights = vec![0f32; n * k];
                for group in 0..n / 32 {
                    for step in 0..steps {
                        for row in 0..32 {
                            let at = (group * steps * 32 + step * 32 + row) * 272;
                            for block in 0..8 {
                                let scale = 0.001 + (rng.next() % 1000) as f32 * 1e-5;
                                let bits = f32_to_f16_bits(scale);
                                image[at + block * 2..at + block * 2 + 2]
                                    .copy_from_slice(&bits.to_le_bytes());
                                let scale = f16_to_f32(bits);
                                for c in 0..32 {
                                    let code = (rng.next() % 255) as i32 - 127;
                                    image[at + 16 + block * 32 + c] = (code as i8 as u8) ^ 0x80;
                                    weights[(group * 32 + row) * k + step * 256 + block * 32 + c] =
                                        scale * code as f32;
                                }
                            }
                        }
                    }
                }
                let x: Vec<f32> = (0..m * k).map(|_| rng.f32(1.0)).collect();
                let mut want = vec![0f32; m * n];
                for tok in 0..m {
                    for row in 0..n {
                        let mut acc = 0f32;
                        for c in 0..k {
                            acc = weights[row * k + c].mul_add(x[tok * k + c], acc);
                        }
                        want[tok * n + row] = acc;
                    }
                }
                let (wd, xd) = (up(&card, &image)?, up(&card, &bytes(&x))?);
                let out = card.alloc(m * n * 4)?;
                let cfg = q8_launch_config(k as u32, n as u32, m as u32).ok_or("q8 launch")?;
                f.launch(
                    cfg.grid,
                    cfg.block,
                    0,
                    &[
                        Arg::Ptr(&wd),
                        Arg::Ptr(&xd),
                        Arg::Ptr(&out),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(m as u32),
                    ],
                    None,
                )?;
                card.synchronize()?;
                let got = down(&out, m * n * 4)?;
                let differing = got
                    .iter()
                    .zip(bytes(&want))
                    .filter(|(a, b)| **a != *b)
                    .count();
                println!("q8_step_gemm n={n} k={k} m={m}: {differing} differing bytes");
                if differing != 0 {
                    return Err(format!(
                        "q8_step_gemm n={n} k={k} m={m}: {differing} differing bytes"
                    )
                    .into());
                }
            }
        }

        // ---- q8_step_gemm at the drafter's prompt-chunk shapes: time and an output fingerprint ---------------------
        {
            let (_m, f) = load(q8_step_gemm(t).map_err(e)?)?;
            for (n, k, m) in [(5120usize, 5120usize, 1024usize), (1024, 5120, 1024)] {
                let steps = k / 256;
                let mut image = vec![0u8; n / 32 * steps * 32 * 272];
                for group in 0..n / 32 {
                    for step in 0..steps {
                        for row in 0..32 {
                            let at = (group * steps * 32 + step * 32 + row) * 272;
                            for block in 0..8 {
                                let bits =
                                    f32_to_f16_bits(0.001 + (rng.next() % 1000) as f32 * 1e-5);
                                image[at + block * 2..at + block * 2 + 2]
                                    .copy_from_slice(&bits.to_le_bytes());
                                for c in 0..32 {
                                    let code = (rng.next() % 255) as i32 - 127;
                                    image[at + 16 + block * 32 + c] = (code as i8 as u8) ^ 0x80;
                                }
                            }
                        }
                    }
                }
                let x: Vec<f32> = (0..m * k).map(|_| rng.f32(1.0)).collect();
                let (wd, xd) = (up(&card, &image)?, up(&card, &bytes(&x))?);
                let out = card.alloc(m * n * 4)?;
                let cfg = q8_launch_config(k as u32, n as u32, m as u32).ok_or("q8 launch")?;
                let mut best = f64::MAX;
                for _ in 0..6 {
                    let started = std::time::Instant::now();
                    f.launch(
                        cfg.grid,
                        cfg.block,
                        cfg.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&wd),
                            Arg::Ptr(&xd),
                            Arg::Ptr(&out),
                            Arg::U32(k as u32),
                            Arg::U32(n as u32),
                            Arg::U32(m as u32),
                        ],
                        None,
                    )?;
                    card.synchronize()?;
                    best = best.min(started.elapsed().as_secs_f64() * 1e3);
                }
                let got = down(&out, m * n * 4)?;
                let mut hash = 0xcbf2_9ce4_8422_2325u64;
                for byte in &got {
                    hash = (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
                }
                println!(
                    "q8_step_gemm timing n={n} k={k} m={m}: best {best:.2} ms ({:.2} TFLOP/s) output fnv {hash:016x}",
                    2.0 * (n * k * m) as f64 / best / 1e9
                );
            }
        }

        // ---- q8_step_gemm_small ------------------------------------------------------------------------------------
        {
            let (_m, single) = load(q8_step_gemm_small(t, false).map_err(e)?)?;
            let (_mp, paired) = load(q8_step_gemm_small(t, true).map_err(e)?)?;
            for (n, k, m) in [
                (96usize, 512usize, 8usize),
                (32, 256, 1),
                (64, 1024, 13),
                (128, 5120, 56),
                // the 12B drafter's products over a round's 15 and 16 rows: k and v, q, o, gate and up, down
                (1024, 3840, 15),
                (4096, 3840, 16),
                (3840, 4096, 15),
                (7680, 3840, 16),
                (3840, 7680, 15),
                // a hybrid drafter's of 5120 and 17408
                (5120, 5120, 16),
                (17408, 5120, 16),
                (5120, 17408, 16),
                // a round's few accepted rows: k and v, and the target taps' projection
                (1024, 3840, 2),
                (1024, 3840, 8),
                (3840, 23040, 3),
            ] {
                let steps = k / 256;
                let mut image = vec![0u8; n / 32 * steps * 32 * 272];
                let mut weights = vec![0f32; n * k];
                for group in 0..n / 32 {
                    for step in 0..steps {
                        for row in 0..32 {
                            let at = (group * steps * 32 + step * 32 + row) * 272;
                            for block in 0..8 {
                                let bits =
                                    f32_to_f16_bits(0.001 + (rng.next() % 1000) as f32 * 1e-5);
                                image[at + block * 2..at + block * 2 + 2]
                                    .copy_from_slice(&bits.to_le_bytes());
                                let scale = f16_to_f32(bits);
                                for c in 0..32 {
                                    let code = (rng.next() % 255) as i32 - 127;
                                    image[at + 16 + block * 32 + c] = (code as i8 as u8) ^ 0x80;
                                    weights[(group * 32 + row) * k + step * 256 + block * 32 + c] =
                                        scale * code as f32;
                                }
                            }
                        }
                    }
                }
                let x: Vec<f32> = (0..m * k).map(|_| rng.f32(1.0)).collect();
                let mut want = vec![0f32; m * n];
                for tok in 0..m {
                    for row in 0..n {
                        let mut partial = [0f32; 8];
                        for step in 0..steps {
                            for (block, p) in partial.iter_mut().enumerate() {
                                for c in 0..32 {
                                    let col = step * 256 + block * 32 + c;
                                    *p = weights[row * k + col].mul_add(x[tok * k + col], *p);
                                }
                            }
                        }
                        let mut total = 0f32;
                        for p in partial {
                            total += p;
                        }
                        want[tok * n + row] = total;
                    }
                }
                let (wd, xd) = (up(&card, &image)?, up(&card, &bytes(&x))?);
                let out = card.alloc(m * n * 4)?;
                let cfg = q8_small_launch_config(k as u32, n as u32, m as u32)
                    .ok_or("q8 small launch")?;
                let f = if q8_small_paired(n as u32) {
                    &paired
                } else {
                    &single
                };
                let launch = || {
                    f.launch(
                        cfg.grid,
                        cfg.block,
                        cfg.dynamic_shared_bytes,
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
                launch()?;
                card.synchronize()?;
                // diagnostic timing: the mean of 200 launches in a row
                let started = std::time::Instant::now();
                for _ in 0..200 {
                    launch()?;
                }
                card.synchronize()?;
                let micros = started.elapsed().as_secs_f64() * 1e6 / 200.0;
                println!(
                    "q8_step_gemm_small timing n={n} k={k} m={m}: {micros:.1} us ({:.0} GB/s of weights)",
                    (n * k) as f64 * 272.0 / 256.0 / micros / 1e3
                );
                let got = down(&out, m * n * 4)?;
                let differing = got
                    .iter()
                    .zip(bytes(&want))
                    .filter(|(a, b)| **a != *b)
                    .count();
                println!("q8_step_gemm_small n={n} k={k} m={m}: {differing} differing bytes");
                if differing != 0 {
                    return Err(format!(
                        "q8_step_gemm_small n={n} k={k} m={m}: {differing} differing bytes"
                    )
                    .into());
                }
            }
        }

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
