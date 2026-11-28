// =============================================================================
// File: whisper_kernels_check.rs
// Description: Device check of the Whisper kernels against their CPU definitions: the half-precision product (bias,
//              GELU, ragged shapes), LayerNorm with a bias, GELU, the three-tap im2col, the embedding gather and the
//              KV attention of rows of different seats and lengths.
// Example: cargo run --release -p tenta-backend-nvidia --example whisper_kernels_check
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::chunks_exact_to_as_chunks
)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            encoder_flash::{convert_launch_config, f32_to_f16_rows},
            f16_gemm::{
                FLAG_BIAS, FLAG_GELU, f16_gemm_launch_config, f16_gemm_tiled, f16_tile_major_repack,
            },
            whisper_kernels::{
                bias_add_f32, embedding_gather_f16_f32, gather_launch_config, gelu_erf_f32,
                gelu_reference, im2col3_f32, kv_attention_f16, kv_attention_launch_config,
                layer_norm_f32, layer_norm_launch_config,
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
        fn f32(&mut self) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }
    fn half(v: f32) -> u16 {
        // round to nearest even through the standard conversion
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let man = bits & 0x7f_ffff;
        if exp >= 31 {
            return sign | 0x7c00;
        }
        if exp <= 0 {
            if exp < -10 {
                return sign;
            }
            let m = (man | 0x80_0000) >> (1 - exp);
            let round = (m >> 13) & 1;
            let rem = m & 0x1fff;
            let r = (m >> 13) + u32::from(rem > 0x1000 || (rem == 0x1000 && round == 1));
            return sign | r as u16;
        }
        let mut h = (exp as u32) << 10 | (man >> 13);
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        sign | h as u16
    }
    fn unhalf(h: u16) -> f32 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((h >> 10) & 0x1f);
        let man = f32::from(h & 0x3ff);
        sign * if exp == 0 {
            man * 2f32.powi(-24)
        } else {
            (1.0 + man / 1024.0) * 2f32.powi(exp - 15)
        }
    }
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let up = |bytes: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let u32b = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let down = |b: &tenta_backend_nvidia::driver::DeviceBuffer,
                n: usize|
     -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut bytes = vec![0u8; n * 4];
        b.read(&mut bytes)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let t = if std::env::args().any(|a| a == "sm86") {
        Target::Sm86
    } else {
        Target::Sm121a
    };
    let (_a, gemm) = load(f16_gemm_tiled(t).map_err(e)?)?;
    let (_b, to_half) = load(f32_to_f16_rows(t).map_err(e)?)?;
    let (_c, layer_norm) = load(layer_norm_f32(t, false).map_err(e)?)?;
    let (_d, gelu) = load(gelu_erf_f32(t).map_err(e)?)?;
    let (_e, bias_add) = load(bias_add_f32(t).map_err(e)?)?;
    let (_f, im2col) = load(im2col3_f32(t).map_err(e)?)?;
    let (_g, gather) = load(embedding_gather_f16_f32(t).map_err(e)?)?;
    let (_h, attention) = load(kv_attention_f16(t, 64).map_err(e)?)?;

    // ---- the product ----
    let mut worst = 0f64;
    for (k, n, m, flags) in [
        (64usize, 16usize, 1usize, 0u32),
        (512, 300, 77, FLAG_BIAS),
        (1280, 1280, 64, FLAG_BIAS | FLAG_GELU),
        (96, 51, 1500, FLAG_GELU),
        (2048, 513, 5, FLAG_BIAS),
    ] {
        let wh: Vec<u16> = (0..n * k).map(|_| half(rng.f32() * 0.5)).collect();
        let wbytes: Vec<u8> = wh.iter().flat_map(|h| h.to_le_bytes()).collect();
        let x: Vec<f32> = (0..m * k).map(|_| rng.f32() * 3.0).collect();
        let bias: Vec<f32> = (0..n).map(|_| rng.f32()).collect();
        let wd = up(&f16_tile_major_repack(&wbytes, n, k))?;
        let xf = up(&f32b(&x))?;
        let xd = card.alloc(m * k * 2)?;
        let c = convert_launch_config((m * k) as u32).ok_or("convert")?;
        to_half.launch(
            c.grid,
            c.block,
            0,
            &[Arg::Ptr(&xf), Arg::Ptr(&xd), Arg::U32((m * k) as u32)],
            None,
        )?;
        let bd = up(&f32b(&bias))?;
        let out = card.alloc(m * n * 4)?;
        let g = f16_gemm_launch_config(k as u32, n as u32, m as u32).ok_or("launch")?;
        gemm.launch(
            g.grid,
            g.block,
            0,
            &[
                Arg::Ptr(&wd),
                Arg::Ptr(&xd),
                Arg::Ptr(&bd),
                Arg::Ptr(&out),
                Arg::U32(k as u32),
                Arg::U32(n as u32),
                Arg::U32(m as u32),
                Arg::U32(flags),
                Arg::U32(n as u32),
                Arg::U32(0),
            ],
            None,
        )?;
        card.synchronize()?;
        let got = down(&out, m * n)?;
        let mut largest = 0f64;
        for tok in 0..m {
            for row in 0..n {
                let mut sum = 0f64;
                for i in 0..k {
                    sum += f64::from(unhalf(wh[row * k + i]))
                        * f64::from(unhalf(half(x[tok * k + i])));
                }
                if flags & FLAG_BIAS != 0 {
                    sum += f64::from(bias[row]);
                }
                if flags & FLAG_GELU != 0 {
                    sum = gelu_reference(sum);
                }
                let diff = (f64::from(got[tok * n + row]) - sum).abs() / sum.abs().max(1.0);
                largest = largest.max(diff);
            }
        }
        worst = worst.max(largest);
        println!("f16 product k {k} n {n} m {m} flags {flags}: relative difference {largest:.2e}");
    }

    // ---- gelu ----
    {
        let n = 5000usize;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 2500.0) / 250.0).collect();
        let xd = up(&f32b(&x))?;
        let yd = card.alloc(n * 4)?;
        gelu.launch(
            [(n as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &[Arg::Ptr(&xd), Arg::Ptr(&yd), Arg::U32(n as u32)],
            None,
        )?;
        card.synchronize()?;
        let got = down(&yd, n)?;
        let largest = x
            .iter()
            .zip(&got)
            .map(|(x, g)| {
                (f64::from(*g) - gelu_reference(f64::from(*x))).abs()
                    / gelu_reference(f64::from(*x)).abs().max(1e-3)
            })
            .fold(0f64, f64::max);
        println!("gelu over [-10, 10): largest relative difference {largest:.2e}");
        worst = worst.max(largest);
    }

    // ---- layer norm and bias add ----
    for (rows, w) in [(3usize, 512usize), (7, 1280), (1, 384)] {
        let x: Vec<f32> = (0..rows * w).map(|_| rng.f32() * 4.0 + 1.5).collect();
        let gain: Vec<f32> = (0..w).map(|_| 0.5 + rng.f32().abs()).collect();
        let bias: Vec<f32> = (0..w).map(|_| rng.f32()).collect();
        let (xd, gd, bd) = (up(&f32b(&x))?, up(&f32b(&gain))?, up(&f32b(&bias))?);
        let yd = card.alloc(rows * w * 4)?;
        let c = layer_norm_launch_config(rows as u32).ok_or("ln")?;
        layer_norm.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&gd),
                Arg::Ptr(&bd),
                Arg::Ptr(&yd),
                Arg::U32(w as u32),
                Arg::U32(1e-5f32.to_bits()),
            ],
            None,
        )?;
        card.synchronize()?;
        let got = down(&yd, rows * w)?;
        let mut largest = 0f64;
        for r in 0..rows {
            let row = &x[r * w..(r + 1) * w];
            let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / w as f64;
            let var = row
                .iter()
                .map(|v| (f64::from(*v) - mean).powi(2))
                .sum::<f64>()
                / w as f64;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for i in 0..w {
                let want =
                    (f64::from(row[i]) - mean) * inv * f64::from(gain[i]) + f64::from(bias[i]);
                largest =
                    largest.max((f64::from(got[r * w + i]) - want).abs() / want.abs().max(1.0));
            }
        }
        println!("layer norm {rows}x{w}: relative difference {largest:.2e}");
        worst = worst.max(largest);
        // bias add
        let n = (rows * w) as u32;
        bias_add.launch(
            [n.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&bd),
                Arg::U32(w as u32),
                Arg::U32(n),
            ],
            None,
        )?;
        card.synchronize()?;
        let got = down(&xd, rows * w)?;
        let bad = (0..rows * w)
            .filter(|i| got[*i].to_bits() != (x[*i] + bias[i % w]).to_bits())
            .count();
        println!("bias add {rows}x{w}: {bad} differing");
        assert_eq!(bad, 0);
    }

    // ---- im2col, both layouts ----
    {
        let (channels, positions) = (5usize, 17usize);
        let x: Vec<f32> = (0..channels * positions).map(|i| i as f32 + 1.0).collect();
        let xd = up(&f32b(&x))?;
        for (stride, steps, cs, ps) in [(1usize, 17usize, positions, 1usize), (2, 9, 1, channels)] {
            let out = card.alloc(steps * channels * 3 * 4)?;
            let total = (steps * channels * 3) as u32;
            im2col.launch(
                [total.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(&xd),
                    Arg::Ptr(&out),
                    Arg::U32(channels as u32),
                    Arg::U32(steps as u32),
                    Arg::U32(stride as u32),
                    Arg::U32(positions as u32),
                    Arg::U32(cs as u32),
                    Arg::U32(ps as u32),
                    Arg::U32(channels as u32 - 1),
                ],
                None,
            )?;
            card.synchronize()?;
            let got = down(&out, steps * channels * 3)?;
            let mut bad = 0;
            for t in 0..steps {
                for c in 0..channels {
                    for tap in 0..3 {
                        let pos = (t * stride + tap) as i64 - 1;
                        let want = if pos < 0 || pos >= positions as i64 || c >= channels - 1 {
                            0.0
                        } else {
                            x[c * cs + pos as usize * ps]
                        };
                        if got[t * channels * 3 + c * 3 + tap] != want {
                            if bad < 4 {
                                println!(
                                    "  t {t} c {c} tap {tap}: got {} want {want}",
                                    got[t * channels * 3 + c * 3 + tap]
                                );
                            }
                            bad += 1;
                        }
                    }
                }
            }
            println!("im2col stride {stride}: {bad} differing");
            assert_eq!(bad, 0);
        }
    }

    // ---- the gather ----
    {
        let (vocab, w) = (50usize, 300usize);
        let table: Vec<u16> = (0..vocab * w).map(|_| half(rng.f32())).collect();
        let td = up(&table
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect::<Vec<u8>>())?;
        let ids = [3u32, 49, 0, 50];
        let idd = up(&u32b(&ids))?;
        let out = card.alloc(ids.len() * w * 4)?;
        let c = gather_launch_config(ids.len() as u32, w as u32).ok_or("gather")?;
        gather.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&td),
                Arg::Ptr(&idd),
                Arg::Ptr(&out),
                Arg::U32(w as u32),
                Arg::U32(vocab as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        let got = down(&out, ids.len() * w)?;
        let mut bad = 0;
        for (r, id) in ids.iter().enumerate() {
            for i in 0..w {
                let want = if (*id as usize) < vocab {
                    unhalf(table[*id as usize * w + i])
                } else {
                    f32::NAN
                };
                let g = got[r * w + i];
                if !(g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan())) {
                    bad += 1;
                }
            }
        }
        println!("gather: {bad} differing");
        assert_eq!(bad, 0);
    }

    // ---- the KV attention: rows of two seats at different lengths, 8 heads ----
    {
        let (heads, d, seats, cap) = (8usize, 64usize, 3usize, 1500usize);
        let width = heads * d;
        let kc: Vec<u16> = (0..seats * cap * width).map(|_| half(rng.f32())).collect();
        let vc: Vec<u16> = (0..seats * cap * width).map(|_| half(rng.f32())).collect();
        let rows = [(0usize, 1usize), (2, 448), (1, 1500), (2, 7)];
        let q: Vec<f32> = (0..rows.len() * width).map(|_| rng.f32() * 2.0).collect();
        let kd = up(&kc.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>())?;
        let vd = up(&vc.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>())?;
        let qd = up(&f32b(&q))?;
        let slots = up(&u32b(&rows.iter().map(|r| r.0 as u32).collect::<Vec<_>>()))?;
        let lens = up(&u32b(&rows.iter().map(|r| r.1 as u32).collect::<Vec<_>>()))?;
        let out = card.alloc(rows.len() * width * 2)?;
        let c = kv_attention_launch_config(rows.len() as u32, heads as u32).ok_or("attn")?;
        let scale = 1.0 / (d as f32).sqrt();
        attention.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&qd),
                Arg::Ptr(&kd),
                Arg::Ptr(&vd),
                Arg::Ptr(&slots),
                Arg::Ptr(&lens),
                Arg::Ptr(&out),
                Arg::U32(heads as u32),
                Arg::U32((cap * width) as u32),
                Arg::U32(scale.to_bits()),
            ],
            None,
        )?;
        card.synchronize()?;
        let mut half_out = vec![0u8; rows.len() * width * 2];
        out.read(&mut half_out)?;
        let got: Vec<f32> = half_out
            .chunks_exact(2)
            .map(|c| unhalf(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let mut largest = 0f64;
        for (r, (slot, len)) in rows.iter().enumerate() {
            for h in 0..heads {
                let mut scores = vec![0f64; *len];
                for p in 0..*len {
                    let mut s = 0f64;
                    for i in 0..d {
                        s += f64::from(q[r * width + h * d + i])
                            * f64::from(unhalf(kc[slot * cap * width + p * width + h * d + i]));
                    }
                    scores[p] = s * f64::from(scale);
                }
                let max = scores.iter().cloned().fold(f64::MIN, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for i in 0..d {
                    let mut o = 0f64;
                    for p in 0..*len {
                        o += exps[p]
                            * f64::from(unhalf(vc[slot * cap * width + p * width + h * d + i]));
                    }
                    let want = o / sum;
                    largest = largest.max(
                        (f64::from(got[r * width + h * d + i]) - want).abs() / want.abs().max(0.05),
                    );
                }
            }
        }
        println!("kv attention (4 rows, 8 heads): relative difference {largest:.2e}");
        worst = worst.max(largest);
    }
    println!("worst {worst:.2e}");
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
