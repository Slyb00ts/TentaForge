// =============================================================================
// File: kquant_decode_bench.rs
// Description: Times the K-quant decode products (Q4_K and Q6_K, one or eight tokens) at the matrix shapes of a
//              dense model, rotating over weight copies larger than the L2, and prints the achieved weight GB/s.
// Example: cargo run --release -p tenta-backend-nvidia --example kquant_decode_bench -- 1
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::kquant_gemm::{
            kquant_quantize_activations, product_launch_config, q4k_gemm, q6k_gemm,
            quantize_launch_config, repack_q4k, repack_q6k,
        },
        kernel::Target,
    };
    let m: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(1);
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
    // (name, rows, k, q6)
    let cases = [
        ("attn_output q4 4096x4096", 4096usize, 4096usize, false),
        ("qkv q4 6144x4096", 6144, 4096, false),
        ("ffn_down q4 4096x14336", 4096, 14336, false),
        ("ffn_down q6 4096x14336", 4096, 14336, true),
        ("gate_up q4 28672x4096", 28672, 4096, false),
        ("head q6 32128x4096", 32128, 4096, true),
    ];
    for (name, n, k, q6) in cases {
        let x: Vec<u8> = (0..m * k)
            .flat_map(|_| (((next() >> 40) as f32 / (1u64 << 24) as f32) - 0.5).to_le_bytes())
            .collect();
        let xd = card.alloc(x.len())?;
        xd.write(&x)?;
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
        let out = card.alloc(m * n * 4)?;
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
            let run = |w: &_| -> Result<(), Box<dyn std::error::Error>> {
                f.launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::Ptr(w),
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
            for w in &ws {
                run(w)?;
            }
            card.synchronize()?;
            let mut times = Vec::new();
            for _ in 0..7 {
                let reps = copies * 20;
                let started = Instant::now();
                for i in 0..reps {
                    run(&ws[i % copies])?;
                }
                card.synchronize()?;
                times.push(started.elapsed().as_secs_f64() / reps as f64);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let each = times[times.len() / 2];
            println!(
                "{name} m={m} r{rt}_g{groups}: {:.1} us (min {:.1}), {:.0} GB/s",
                each * 1e6,
                times[0] * 1e6,
                packed.len() as f64 / each / 1e9
            );
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
