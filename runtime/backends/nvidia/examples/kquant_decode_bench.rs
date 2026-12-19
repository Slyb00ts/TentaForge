// =============================================================================
// File: kquant_decode_bench.rs
// Description: Times the decode products (Q4_K and Q6_K, and with `--shapes` also Q8_0's `q8_gemm_s8_decode_f16_scales`;
//              one to eight tokens) at the matrix shapes of a dense model, rotating over weight copies larger than the L2,
//              and prints the achieved weight GB/s. Diagnostic harness.
// Example: cargo run --release -p tenta-backend-nvidia --example kquant_decode_bench -- 1
//          cargo run --release -p tenta-backend-nvidia --example kquant_decode_bench -- 8 --shapes 4096x6656,6656x19968
//          (a shape is NxK: N rows of K; each is timed as Q4_K and as Q8_0)
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            kquant_gemm::{
                kquant_quantize_activations, product_launch_config, q4k_gemm, q6k_gemm,
                quantize_launch_config, repack_q4k, repack_q6k,
            },
            q8_gemm::{
                decode_launch_config, q8_gemm_s8_decode_f16_scales, q8_quantize_f32,
                q8_tile_major_repack,
            },
        },
        kernel::Target,
    };
    #[derive(Clone, Copy, PartialEq)]
    enum Kind {
        Q4k,
        Q6k,
        Q8,
    }
    let args: Vec<String> = std::env::args().collect();
    let m: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(1);
    let shapes: Option<Vec<(usize, usize)>> = args
        .iter()
        .position(|a| a == "--shapes")
        .and_then(|at| args.get(at + 1))
        .map(|list| {
            list.split(',')
                .filter_map(|s| {
                    let (n, k) = s.split_once('x')?;
                    Some((n.parse().ok()?, k.parse().ok()?))
                })
                .collect()
        });
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let t = if card.info().compute_capability.0 == 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // (name, rows, k, kind)
    let cases: Vec<(String, usize, usize, Kind)> = match &shapes {
        Some(list) => list
            .iter()
            .flat_map(|&(n, k)| {
                [
                    (format!("q4k {n}x{k}"), n, k, Kind::Q4k),
                    (format!("q8_0 {n}x{k}"), n, k, Kind::Q8),
                ]
            })
            .collect(),
        None => vec![
            ("attn_output q4 4096x4096".into(), 4096, 4096, Kind::Q4k),
            ("qkv q4 6144x4096".into(), 6144, 4096, Kind::Q4k),
            ("ffn_down q4 4096x14336".into(), 4096, 14336, Kind::Q4k),
            ("ffn_down q6 4096x14336".into(), 4096, 14336, Kind::Q6k),
            ("gate_up q4 28672x4096".into(), 28672, 4096, Kind::Q4k),
            ("head q6 32128x4096".into(), 32128, 4096, Kind::Q6k),
        ],
    };
    // the median of seven rounds of `copies * 20` launches over the rotated copies, in seconds a launch
    let time = |run: &dyn Fn(usize) -> Result<(), Box<dyn std::error::Error>>,
                copies: usize|
     -> Result<(f64, f64), Box<dyn std::error::Error>> {
        for i in 0..copies {
            run(i)?;
        }
        card.synchronize()?;
        let mut times = Vec::new();
        for _ in 0..7 {
            let reps = copies * 20;
            let started = Instant::now();
            for i in 0..reps {
                run(i % copies)?;
            }
            card.synchronize()?;
            times.push(started.elapsed().as_secs_f64() / reps as f64);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok((times[times.len() / 2], times[0]))
    };
    for (name, n, k, kind) in cases {
        let x: Vec<u8> = (0..m * k)
            .flat_map(|_| (((next() >> 40) as f32 / (1u64 << 24) as f32) - 0.5).to_le_bytes())
            .collect();
        let xd = card.alloc(x.len())?;
        xd.write(&x)?;
        let out = card.alloc(m * n * 4)?;
        if kind == Kind::Q8 {
            let qm = card.load_ptx(q8_quantize_f32(t).map_err(e)?.image.text())?;
            let quant = qm.function("q8_quantize_f32")?;
            let (xq, xs) = (card.alloc(m * k)?, card.alloc(m * k / 8)?);
            let cfg = tenta_backend_nvidia::emitter::kernels::q8_gemm::quantize_launch_config(
                k as u32, m as u32,
            )
            .ok_or("q8 quantise launch")?;
            quant.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&xd),
                    Arg::Ptr(&xq),
                    Arg::Ptr(&xs),
                    Arg::U32(k as u32),
                    Arg::U32(m as u32),
                ],
                None,
            )?;
            let codes: Vec<u8> = (0..n * k).map(|_| (next() >> 40) as u8).collect();
            let packed = q8_tile_major_repack(&codes, n, k);
            let scales: Vec<u8> = (0..n * k / 32)
                .flat_map(|_| half_bits(0.001 + (next() % 1000) as f32 * 1e-5).to_le_bytes())
                .collect();
            let copies = (96_000_000 / (packed.len() + scales.len())).max(1) + 1;
            let mut ws = Vec::new();
            for _ in 0..copies {
                let w = card.alloc(packed.len())?;
                w.write(&packed)?;
                let s = card.alloc(scales.len())?;
                s.write(&scales)?;
                ws.push((w, s));
            }
            let kernel = q8_gemm_s8_decode_f16_scales(t).map_err(e)?;
            let module = card.load_ptx(kernel.image.text())?;
            let f = module.function(&kernel.descriptor.name)?;
            let g = decode_launch_config(k as u32, n as u32, m as u32, n as u32)
                .ok_or("q8 decode launch")?;
            let run = |i: usize| -> Result<(), Box<dyn std::error::Error>> {
                f.launch(
                    g.grid,
                    g.block,
                    g.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&ws[i].0),
                        Arg::Ptr(&ws[i].1),
                        Arg::Ptr(&xq),
                        Arg::Ptr(&xs),
                        Arg::Ptr(&out),
                        Arg::Ptr(&out),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(m as u32),
                        Arg::U32(n as u32),
                    ],
                    None,
                )?;
                Ok(())
            };
            let (each, best) = time(&run, copies)?;
            println!(
                "{name} m={m} decode: {:.1} us (min {:.1}), {:.0} GB/s",
                each * 1e6,
                best * 1e6,
                (packed.len() + scales.len()) as f64 / each / 1e9
            );
            continue;
        }
        let q6 = kind == Kind::Q6k;
        let qm = card.load_ptx(kquant_quantize_activations(t).map_err(e)?.image.text())?;
        let quant = qm.function("kquant_quantize_f32")?;
        let (xq, xs, xa) = (
            card.alloc(m * k)?,
            card.alloc(m * k / 8)?,
            card.alloc(m * k / 8)?,
        );
        let cfg = quantize_launch_config(k as u32, m as u32).map_err(|x| format!("{x:?}"))?;
        quant.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&xq),
                Arg::Ptr(&xs),
                Arg::Ptr(&xa),
                Arg::U32(k as u32),
                Arg::U32(m as u32),
            ],
            None,
        )?;
        let block = if q6 { 210 } else { 144 };
        let raw: Vec<u8> = (0..n * (k / 256) * block)
            .map(|_| (next() >> 40) as u8)
            .collect();
        let packed = if q6 {
            repack_q6k(&raw, n, k)
        } else {
            repack_q4k(&raw, n, k)
        };
        let copies = (96_000_000 / packed.len()).max(1) + 1;
        let mut ws = Vec::new();
        for _ in 0..copies {
            let w = card.alloc(packed.len())?;
            w.write(&packed)?;
            ws.push(w);
        }
        for (rt, groups) in [(1u32, 1usize), (2, 1)] {
            let Ok(g) = product_launch_config(k as u32, n as u32, m as u32, rt, groups) else {
                continue;
            };
            let kernel = if q6 {
                q6k_gemm(t, rt, groups)
            } else {
                q4k_gemm(t, rt, groups)
            }
            .map_err(e)?;
            let module = card.load_ptx(kernel.image.text())?;
            let f = module.function(&kernel.descriptor.name)?;
            let run = |i: usize| -> Result<(), Box<dyn std::error::Error>> {
                f.launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(&ws[i]),
                        Arg::Ptr(&xq),
                        Arg::Ptr(&xs),
                        Arg::Ptr(&xa),
                        Arg::Ptr(&out),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(m as u32),
                    ],
                    None,
                )?;
                Ok(())
            };
            let (each, best) = time(&run, copies)?;
            println!(
                "{name} m={m} r{rt}_g{groups}: {:.1} us (min {:.1}), {:.0} GB/s",
                each * 1e6,
                best * 1e6,
                packed.len() as f64 / each / 1e9
            );
        }
    }
    Ok(())
}

/// The `f16` bits of a positive normal `f32` (round to nearest even), for the bench's block scales.
#[cfg(any(target_os = "linux", windows))]
fn half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    let rounded = (mantissa + 0xfff + ((mantissa >> 13) & 1)) >> 13;
    ((exponent as u32) << 10).wrapping_add(rounded) as u16
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
