// =============================================================================
// File: q8_check.rs
// Description: Device check of the Q8_0 path against a CPU model of its arithmetic, bit for bit: the activation
//              quantiser, the integer product for 1, 2, 4 and 8 token groups a warp (so a token's row is the same at
//              every width), and the Q8_0 embedding gather.
// Example: cargo run --release -p tenta-backend-nvidia --example q8_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::needless_range_loop, clippy::chunks_exact_to_as_chunks)]
mod real {
    use std::sync::Arc;

    use tenta_backend_nvidia::{
        driver::{Arg, Card, DeviceBuffer, Driver},
        emitter::kernels::q8_gemm::{
            embedding_gather_q8_f32, gemm_launch_config, q8_gemm_s8, q8_gemm_s8_tiled,
            q8_quantize_f32, q8_tile_major_repack, quantize_launch_config, tiled_launch_config,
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

    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    fn quantise(x: &[f32], m: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
        let mut codes = vec![0i8; m * k];
        let mut scales = vec![0f32; m * k / 32];
        for block in 0..m * k / 32 {
            let v = &x[block * 32..][..32];
            let amax = v.iter().fold(0f32, |a, x| a.max(x.abs()));
            let d = amax / 127.0;
            scales[block] = d;
            for (i, x) in v.iter().enumerate() {
                let y = if amax == 0.0 { 0.0 } else { x / d };
                codes[block * 32 + i] = (y.round_ties_even() as i32).clamp(-127, 127) as i8;
            }
        }
        (codes, scales)
    }

    pub fn main() -> R<()> {
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let t = if card.info().compute_capability == (12, 1) {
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
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        // 42 steps of 32: on sm_86 whole batches of loads and the steps past them at 1 and 2 groups, whole batches at 4,
        // one step at a time at 8
        let (k, n, m) = (1344usize, 96usize, 77usize);
        let x: Vec<f32> = (0..m * k)
            .map(|i| rng.f32(if (i / 32) % 5 == 0 { 40.0 } else { 1.0 }))
            .collect();
        let xd = up(
            &card,
            &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )?;
        let (_qm, quant) = load(q8_quantize_f32(t).map_err(e)?)?;
        let qc = card.alloc(m * k)?;
        let qs = card.alloc(m * k / 8)?;
        let cfg = quantize_launch_config(k as u32, m as u32).ok_or("quantise launch")?;
        quant.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&qc),
                Arg::Ptr(&qs),
                Arg::U32(k as u32),
                Arg::U32(m as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        let (want_codes, want_scales) = quantise(&x, m, k);
        let got_codes: Vec<i8> = down(&qc, m * k)?.into_iter().map(|b| b as i8).collect();
        let got_scales = floats(&down(&qs, m * k / 8)?);
        let code_diff = got_codes
            .iter()
            .zip(&want_codes)
            .filter(|(a, b)| a != b)
            .count();
        let scale_diff = got_scales
            .iter()
            .zip(&want_scales)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "q8_quantize_f32 {m}x{k}: {code_diff} differing codes, {scale_diff} differing scales"
        );
        if code_diff != 0 || scale_diff != 0 {
            return Err(format!("q8_quantize_f32 {m}x{k} differs from its definition").into());
        }

        // weights: codes and f16-grid scales
        let w_codes: Vec<u8> = (0..n * k).map(|_| (rng.next() >> 40) as u8).collect();
        let w_scales: Vec<f32> = (0..n * k / 32)
            .map(|_| 0.001 + (rng.next() % 1000) as f32 * 1e-5)
            .collect();
        let wd = up(&card, &q8_tile_major_repack(&w_codes, n, k))?;
        let ws = up(
            &card,
            &w_scales
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let steps = k / 32;
        let mut want = vec![0f32; m * n];
        for token in 0..m {
            for row in 0..n {
                let mut acc = 0f32;
                for s in 0..steps {
                    let dot: i32 = (0..32)
                        .map(|i| {
                            i32::from(w_codes[row * k + s * 32 + i] as i8)
                                * i32::from(want_codes[token * k + s * 32 + i])
                        })
                        .sum();
                    let p = w_scales[row * steps + s] * want_scales[token * steps + s];
                    acc = (dot as f32).mul_add(p, acc);
                }
                want[token * n + row] = acc;
            }
        }
        let out = card.alloc(m * n * 4)?;
        let mut first: Option<Vec<f32>> = None;
        for groups in [1u32, 2, 4, 8] {
            let (_gm, gemm) = load(q8_gemm_s8(t, groups).map_err(e)?)?;
            for tokens in [m, 1, 9] {
                let cfg = gemm_launch_config(k as u32, n as u32, tokens as u32, groups)
                    .ok_or("gemm launch")?;
                gemm.launch(
                    cfg.grid,
                    cfg.block,
                    0,
                    &[
                        Arg::Ptr(&wd),
                        Arg::Ptr(&ws),
                        Arg::Ptr(&qc),
                        Arg::Ptr(&qs),
                        Arg::Ptr(&out),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(tokens as u32),
                    ],
                    None,
                )?;
                card.synchronize()?;
                let got = floats(&down(&out, tokens * n * 4)?);
                let bad = got
                    .iter()
                    .zip(&want[..tokens * n])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!("q8_gemm_s8 groups {groups}, {tokens} tokens: {bad} differing outputs");
                if bad != 0 {
                    return Err(format!(
                        "q8_gemm_s8 groups {groups}, {tokens} tokens: {bad} outputs differ"
                    )
                    .into());
                }
                if tokens == m {
                    match &first {
                        None => first = Some(got),
                        Some(base) => {
                            let across = got
                                .iter()
                                .zip(base)
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count();
                            println!("  against groups 1: {across} differing");
                            if across != 0 {
                                return Err(format!(
                                    "groups {groups} differ from groups 1 at {tokens} tokens"
                                )
                                .into());
                            }
                        }
                    }
                }
            }
        }

        // the staged prompt kernel: the same bits at every token count, ragged tiles included
        let (_tm, tiled) = load(q8_gemm_s8_tiled(t).map_err(e)?)?;
        for tokens in [m, 1, 9, 63, 64, 65] {
            let cfg =
                tiled_launch_config(k as u32, n as u32, tokens as u32).ok_or("tiled launch")?;
            tiled.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&wd),
                    Arg::Ptr(&ws),
                    Arg::Ptr(&qc),
                    Arg::Ptr(&qs),
                    Arg::Ptr(&out),
                    Arg::U32(k as u32),
                    Arg::U32(n as u32),
                    Arg::U32(tokens as u32),
                ],
                None,
            )?;
            card.synchronize()?;
            let got = floats(&down(&out, tokens * n * 4)?);
            let bad = got
                .iter()
                .zip(&want[..tokens * n])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!("q8_gemm_s8_tiled, {tokens} tokens: {bad} differing outputs");
            if bad != 0 {
                return Err(
                    format!("q8_gemm_s8_tiled, {tokens} tokens: {bad} outputs differ").into(),
                );
            }
        }

        // the embedding gather
        let vocab = 50usize;
        let table: Vec<u8> = (0..vocab * k).map(|_| (rng.next() >> 40) as u8).collect();
        let table_scales: Vec<f32> = (0..vocab * k / 32)
            .map(|_| rng.f32(0.05).abs() + 0.001)
            .collect();
        let (td, ts) = (
            up(&card, &table)?,
            up(
                &card,
                &table_scales
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
        );
        let ids = [3u32, 49, 0, 77];
        let idd = up(
            &card,
            &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )?;
        let y = card.alloc(ids.len() * k * 4)?;
        let (_gm, gather) = load(embedding_gather_q8_f32(t).map_err(e)?)?;
        gather.launch(
            [(k as u32).div_ceil(256), ids.len() as u32, 1],
            [256, 1, 1],
            0,
            &[
                Arg::Ptr(&td),
                Arg::Ptr(&ts),
                Arg::Ptr(&idd),
                Arg::Ptr(&y),
                Arg::U32(k as u32),
                Arg::U32(vocab as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        let got = floats(&down(&y, ids.len() * k * 4)?);
        let mut bad = 0;
        for (row, id) in ids.iter().enumerate() {
            for c in 0..k {
                let want = if (*id as usize) < vocab {
                    f32::from(table[*id as usize * k + c] as i8)
                        * table_scales[*id as usize * k / 32 + c / 32]
                } else {
                    f32::NAN
                };
                let g = got[row * k + c];
                if !(g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan())) {
                    bad += 1;
                }
            }
        }
        println!("embedding_gather_q8_f32: {bad} differing values");
        if bad != 0 {
            return Err(format!("embedding_gather_q8_f32: {bad} values differ").into());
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
