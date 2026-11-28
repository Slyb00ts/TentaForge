// =============================================================================
// File: fp8_gemm_check.rs
// Description: Device check of the E4M3 W8A8 prompt product: `fp8_quantize_f32` byte for byte against its host
//              mirror (NaN row, zero row, huge and tiny elements included), `fp8_gemm_tiled_stages` against an
//              `f64` reference within the accumulation's rounding, and a token's row the same bits alone, inside a
//              wide product and at a shifted tile position.
// Example: cargo run --release -p tenta-backend-nvidia --example fp8_gemm_check
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            kv_e4m3::{e4m3_decode_bits, e4m3_encode_bits},
            q8_gemm::{
                FP8_ROW_FLOOR, fp8_gemm_tiled_stages, fp8_quantize_f32, fp8_quantize_launch_config,
                fp8_tiled_stages_launch_config, q8_tile_major_repack,
            },
        },
        kernel::Target,
    };
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let t = if card.info().compute_capability.0 == 12 {
        Target::Sm121a
    } else {
        Target::Sm89
    };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let unit = |v: u64| ((v >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
    let stages = 4u32;
    let quant_k = fp8_quantize_f32(t).map_err(e)?;
    let qmod = card.load_ptx(quant_k.image.text())?;
    let quant = qmod.function(&quant_k.descriptor.name)?;
    let gemm_k = fp8_gemm_tiled_stages(t, stages).map_err(e)?;
    let gmod = card.load_ptx(gemm_k.image.text())?;
    let gemm = gmod.function(&gemm_k.descriptor.name)?;
    let (n, k, m) = (384usize, 1024usize, 150usize);
    let mut x: Vec<f32> = (0..m * k).map(|_| unit(next()) * 6.0).collect();
    x[3] = 1.0e30;
    x[5 * k + 7] = f32::NAN; // token 5: NaN row
    x.iter_mut().skip(9 * k).take(k).for_each(|v| *v = 0.0); // token 9: zero row
    x.iter_mut().skip(11 * k).take(k).for_each(|v| *v *= 1.0e-9); // token 11: below the floor
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let xd = card.alloc(xb.len())?;
    xd.write(&xb)?;
    let (qc, qs) = (card.alloc(m * k)?, card.alloc(m * 4)?);
    let cfg = fp8_quantize_launch_config(k as u32, m as u32).ok_or("launch")?;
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
    let (mut codes, mut sb) = (vec![0u8; m * k], vec![0u8; m * 4]);
    qc.read(&mut codes)?;
    qs.read(&mut sb)?;
    let scales: Vec<f32> = sb
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut failures = 0usize;
    for tok in 0..m {
        let row = &x[tok * k..(tok + 1) * k];
        let peak = row.iter().fold(0.0f32, |a, v| {
            if a.is_nan() || v.is_nan() {
                f32::NAN
            } else {
                a.max(v.abs())
            }
        });
        let mut s = peak / 448.0;
        s = if s.is_nan() { s } else { s.max(FP8_ROW_FLOOR) };
        let same = scales[tok].to_bits() == s.to_bits() || (s.is_nan() && scales[tok].is_nan());
        let bad = row
            .iter()
            .zip(&codes[tok * k..])
            .filter(|(v, c)| e4m3_encode_bits(**v / s) != **c)
            .count();
        if !same || bad > 0 {
            failures += 1;
            println!(
                "QUANT MISMATCH token {tok}: scale {} vs {s}, {bad} codes",
                scales[tok]
            );
        }
    }
    println!("quantiser: {} of {m} tokens differ", failures);
    // weights: random E4M3 codes (never a NaN code) and a scale a row
    let w: Vec<u8> = (0..n * k)
        .map(|_| e4m3_encode_bits(unit(next()) * 4.0))
        .collect();
    let ws: Vec<f32> = (0..n)
        .map(|_| 0.001 + (next() % 1000) as f32 * 1e-5)
        .collect();
    let wd = card.alloc(n * k)?;
    wd.write(&q8_tile_major_repack(&w, n, k))?;
    let wsd = card.alloc(n * 4)?;
    wsd.write(&ws.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let out = card.alloc(m * n * 4)?;
    let g = fp8_tiled_stages_launch_config(k as u32, n as u32, m as u32, stages).ok_or("tiled")?;
    let launch = |codes: &tenta_backend_nvidia::driver::DeviceBuffer,
                  scale: &tenta_backend_nvidia::driver::DeviceBuffer,
                  tokens: usize,
                  out: &tenta_backend_nvidia::driver::DeviceBuffer|
     -> Result<(), Box<dyn std::error::Error>> {
        let g = fp8_tiled_stages_launch_config(k as u32, n as u32, tokens as u32, stages)
            .ok_or("tiled")?;
        gemm.launch(
            g.grid,
            g.block,
            g.dynamic_shared_bytes,
            &[
                Arg::Ptr(&wd),
                Arg::Ptr(&wsd),
                Arg::Ptr(codes),
                Arg::Ptr(scale),
                Arg::Ptr(out),
                Arg::U32(k as u32),
                Arg::U32(n as u32),
                Arg::U32(tokens as u32),
            ],
            None,
        )?;
        Ok(())
    };
    let _ = g;
    launch(&qc, &qs, m, &out)?;
    card.synchronize()?;
    let mut ob = vec![0u8; m * n * 4];
    out.read(&mut ob)?;
    let got: Vec<f32> = ob
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut worst = 0.0f64;
    let mut nan_ok = true;
    for tok in 0..m {
        for r in 0..n {
            let mut acc = 0.0f64;
            for c in 0..k {
                acc += f64::from(e4m3_decode_bits(codes[tok * k + c]).unwrap_or(f32::NAN))
                    * f64::from(e4m3_decode_bits(w[r * k + c]).unwrap_or(f32::NAN));
            }
            let want = acc * f64::from(scales[tok]) * f64::from(ws[r]);
            let have = f64::from(got[tok * n + r]);
            if want.is_nan() || scales[tok].is_nan() {
                nan_ok &= have.is_nan();
                continue;
            }
            // Ada's FP8 `mma` adds in a narrower accumulator than the GB10's (measured on the RTX 4090: worst relative error 1.25e-3 over the shape below, the products' bits are still the same alone and in any batch), so its bound is its own.
            let bound = if matches!(t, Target::Sm89) {
                2e-3
            } else {
                1e-4
            };
            let tol = bound * (1.0 + want.abs());
            let err = (have - want).abs() / (1.0 + want.abs());
            worst = worst.max(err);
            if (have - want).abs() > tol {
                failures += 1;
                if failures < 10 {
                    println!("GEMM MISMATCH token {tok} row {r}: {have} vs {want}");
                }
            }
        }
    }
    println!("product: worst relative error {worst:.3e}, NaN rows propagate: {nan_ok}");
    if !nan_ok {
        failures += 1;
    }
    // a token's row alone, in a pack of 64 starting elsewhere, and in the wide pass: the same bits
    for (first, count) in [(0usize, 1usize), (17, 1), (70, 64), (100, 33)] {
        let sub_codes = card.alloc(count * k)?;
        let sub_scales = card.alloc(count * 4)?;
        sub_codes.write(&codes[first * k..(first + count) * k])?;
        sub_scales.write(&sb[first * 4..(first + count) * 4])?;
        let sub_out = card.alloc(count * n * 4)?;
        launch(&sub_codes, &sub_scales, count, &sub_out)?;
        card.synchronize()?;
        let mut sob = vec![0u8; count * n * 4];
        sub_out.read(&mut sob)?;
        let differ = sob
            .iter()
            .zip(&ob[first * n * 4..])
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "tokens {first}..{}: {differ} bytes differ from the wide pass",
            first + count
        );
        failures += usize::from(differ > 0);
    }
    if failures > 0 {
        return Err(format!("{failures} failures").into());
    }
    println!("fp8 quantiser and product pass");
    if std::env::args().any(|a| a == "bench") {
        // the prefill pass's shapes (the 27B's matrices at 1,024 and 4,096 tokens) (random bytes: the speed does not depend on values)
        for (bn, bk, bm) in [
            (5120usize, 5120usize, 1024usize),
            (17408, 5120, 1024),
            (5120, 17408, 1024),
            (5120, 5120, 4096),
            (17408, 5120, 4096),
        ] {
            let wb = card.alloc(bn * bk)?;
            wb.write(&q8_tile_major_repack(&vec![0x38u8; bn * bk], bn, bk))?;
            let (bws, bxs) = (card.alloc(bn * 4)?, card.alloc(bm * 4)?);
            bws.write(&vec![0x3Cu8; bn * 4])?;
            bxs.write(&vec![0x3Cu8; bm * 4])?;
            let bx = card.alloc(bm * bk)?;
            bx.write(&vec![0x30u8; bm * bk])?;
            let bo = card.alloc(bm * bn * 4)?;
            for st in [3u32] {
                let kern = fp8_gemm_tiled_stages(t, st).map_err(e)?;
                let module = card.load_ptx(kern.image.text())?;
                let f = module.function(&kern.descriptor.name)?;
                let g = fp8_tiled_stages_launch_config(bk as u32, bn as u32, bm as u32, st)
                    .ok_or("tiled")?;
                let run = || -> Result<(), Box<dyn std::error::Error>> {
                    f.launch(
                        g.grid,
                        g.block,
                        g.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&wb),
                            Arg::Ptr(&bws),
                            Arg::Ptr(&bx),
                            Arg::Ptr(&bxs),
                            Arg::Ptr(&bo),
                            Arg::U32(bk as u32),
                            Arg::U32(bn as u32),
                            Arg::U32(bm as u32),
                        ],
                        None,
                    )?;
                    Ok(())
                };
                run()?;
                card.synchronize()?;
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let start = std::time::Instant::now();
                    for _ in 0..50 {
                        run()?;
                    }
                    card.synchronize()?;
                    best = best.min(start.elapsed().as_secs_f64() / 50.0);
                }
                println!(
                    "fp8_gemm {st} stages {bn}x{bk}x{bm}: {:.1} us, {:.1} TOP/s",
                    best * 1e6,
                    2.0 * (bn * bk * bm) as f64 / best / 1e12
                );
            }
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
