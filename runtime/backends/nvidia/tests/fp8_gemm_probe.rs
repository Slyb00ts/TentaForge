// =============================================================================
// File: fp8_gemm_probe.rs
// Description: A measurement (a probe, no engine change): the GB10's E4M3 matrix unit's issue-rate ceiling (an
//              `mma.m16n8k32 e4m3` loop with independent accumulator chains) beside what `fp8_gemm_tiled_stages`
//              achieves at the Qwen 3.8 27B NVFP4 + FP8 release's FP8 shapes, at the prompt pass's row counts.
//              Hardware, run by hand; prints.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test fp8_gemm_probe -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss
)]

use std::sync::Arc;
use std::time::Instant;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::q8_gemm;
use tenta_backend_nvidia::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use tenta_backend_nvidia::kernel::{ArgKind, Target};

fn load(card: &Arc<Card>, kernel: Result<PtxKernel, EmitError>) -> (Arc<LoadedModule>, Function) {
    let kernel = kernel.expect("the kernel is emitted");
    let module = card.load_ptx(kernel.image.text()).expect("the module");
    let function = module
        .function(&kernel.descriptor.name)
        .expect("the function");
    (module, function)
}

fn upload(card: &Arc<Card>, data: &[u8]) -> DeviceBuffer {
    let buffer = card.alloc(data.len().max(16)).expect("a buffer");
    buffer.write(data).expect("write");
    buffer
}

/// `chains` independent accumulators a warp, each one `mma.m16n8k32 e4m3` a round, `iters` rounds.
fn e4m3_loop(chains: usize) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(Target::Sm121a, "e4m3_mma_loop")?;
    k.param("out", ArgKind::Ptr)?;
    k.param("iters", ArgKind::U32)?;
    let out = k.ld_param("out")?;
    let iters = k.ld_param("iters")?;
    let a = [(); 4].map(|()| k.reg(RegClass::B32));
    let b = [(); 2].map(|()| k.reg(RegClass::B32));
    let tid = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    for (i, r) in a.iter().chain(b.iter()).enumerate() {
        // small finite codes, so no accumulator overflows to infinity
        k.line(format!("and.b32 {r}, {tid}, 0x1f1f1f1f;"));
        k.line(format!(
            "xor.b32 {r}, {r}, {};",
            0x0101_0101_u32 * (i as u32 + 1)
        ));
    }
    let acc: Vec<[_; 4]> = (0..chains)
        .map(|_| [(); 4].map(|()| k.reg(RegClass::F32)))
        .collect();
    for c in &acc {
        for r in c {
            k.line(format!("mov.b32 {r}, 0f00000000;"));
        }
    }
    let (count, again) = (k.reg(RegClass::B32), k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {count}, 0;"));
    k.label("LOOP")?;
    for c in &acc {
        k.mma_e4m3_m16n8k32(*c, a, b)?;
    }
    k.line(format!("add.u32 {count}, {count}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {count}, {iters};"));
    k.line(format!("@{again} bra LOOP;"));
    let sum = k.reg(RegClass::F32);
    k.line(format!("mov.b32 {sum}, 0f00000000;"));
    for c in &acc {
        for r in c {
            k.line(format!("add.rn.f32 {sum}, {sum}, {r};"));
        }
    }
    let addr = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {addr}, {tid}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {sum};"));
    k.line("ret;");
    k.finish()
}

/// **The E4M3 matrix unit's issue-rate ceiling against the FP8 product at the release's shapes** (printed).
#[test]
#[ignore = "opens card 0; a measurement"]
fn the_fp8_product_against_the_matrix_units_ceiling() {
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let sms = card.info().multiprocessors;
    eprintln!("multiprocessors {sms}");
    let out = card.alloc(1 << 22).expect("out");
    for chains in [4_usize, 8, 16] {
        let (_m, f) = load(&card, e4m3_loop(chains));
        for warps in [4_u32, 8, 16] {
            let grid = [sms * 2, 1, 1];
            let block = [warps * 32, 1, 1];
            let rounds = 8000_u32;
            let launch = || {
                f.launch(grid, block, 0, &[Arg::Ptr(&out), Arg::U32(rounds)], None)
                    .expect("launch");
            };
            launch();
            card.synchronize().expect("wait");
            let started = Instant::now();
            for _ in 0..5 {
                launch();
            }
            card.synchronize().expect("wait");
            let seconds = started.elapsed().as_secs_f64() / 5.0;
            let mmas = f64::from(grid[0]) * f64::from(warps) * chains as f64 * f64::from(rounds);
            eprintln!(
                "e4m3 mma loop: chains {chains:2} warps {warps:2}: {:7.1} TFLOP/s",
                mmas * 8192.0 / seconds / 1e12
            );
        }
    }
    let t = Target::Sm121a;
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for stages in [q8_gemm::FP8_TILED_STAGES, 2, 4] {
        let (_g, gemm) = load(&card, q8_gemm::fp8_gemm_tiled_stages(t, stages));
        for (k, n) in [
            (5120_usize, 6144_usize),
            (5120, 10240),
            (6144, 5120),
            (5120, 12288),
            (5120, 1024),
            (5120, 17408),
            (17408, 5120),
        ] {
            // small codes (exponents well inside the range), one scale a row and a token
            let codes = |len: usize, next: &mut dyn FnMut() -> u64| -> Vec<u8> {
                (0..len).map(|_| (next() >> 33) as u8 & 0x3f).collect()
            };
            let w = codes(n * k, &mut next);
            let wd = upload(&card, &q8_gemm::q8_tile_major_repack(&w, n, k));
            let ws = upload(&card, &vec![0_u8; n * 4]);
            let xd = upload(&card, &codes(1024 * k, &mut next));
            let xs = upload(&card, &vec![0_u8; 1024 * 4]);
            let product = card.alloc(1024 * n * 4).expect("out");
            for m in [1024_u32, 462, 256] {
                let Some(config) =
                    q8_gemm::fp8_tiled_stages_launch_config(k as u32, n as u32, m, stages)
                else {
                    continue;
                };
                let launch = || {
                    gemm.launch(
                        config.grid,
                        config.block,
                        config.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&wd),
                            Arg::Ptr(&ws),
                            Arg::Ptr(&xd),
                            Arg::Ptr(&xs),
                            Arg::Ptr(&product),
                            Arg::U32(k as u32),
                            Arg::U32(n as u32),
                            Arg::U32(m),
                        ],
                        None,
                    )
                    .expect("launch");
                };
                for _ in 0..5 {
                    launch();
                }
                card.synchronize().expect("wait");
                let started = Instant::now();
                for _ in 0..100 {
                    launch();
                }
                card.synchronize().expect("wait");
                let us = started.elapsed().as_secs_f64() * 1e6 / 100.0;
                let flops = 2.0 * k as f64 * n as f64 * f64::from(m);
                eprintln!(
                    "fp8_gemm_tiled_stages stages {stages} K {k:5} N {n:5} M {m:4}: {us:8.1} us {:6.1} TFLOP/s (100 launches)",
                    flops / us / 1e6
                );
            }
        }
    }
}

/// **The 128-token FP8 tile against today's 64-token one** (printed): the same operands through both, the bytes
/// compared (every output), then each timed over a hundred launches after five, at the release's FP8 shapes and
/// the prompt pass's row counts.
#[test]
#[ignore = "opens card 0; a measurement"]
fn the_wide_fp8_tile_against_the_plain_one() {
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let t = Target::Sm121a;
    let (_p, plain) = load(
        &card,
        q8_gemm::fp8_gemm_tiled_stages(t, q8_gemm::FP8_TILED_STAGES),
    );
    let wides: Vec<(u32, (Arc<LoadedModule>, Function))> = [2_u32, 3]
        .into_iter()
        .map(|stages| (stages, load(&card, q8_gemm::fp8_gemm_tiled_wide(t, stages))))
        .collect();
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for (k, n) in [
        (5120_usize, 6144_usize),
        (5120, 10240),
        (6144, 5120),
        (5120, 12288),
        (5120, 1024),
        (5120, 17408),
        (17408, 5120),
    ] {
        let mut codes =
            |len: usize| -> Vec<u8> { (0..len).map(|_| (next() >> 33) as u8 & 0x3f).collect() };
        let w = codes(n * k);
        let wd = upload(&card, &q8_gemm::q8_tile_major_repack(&w, n, k));
        let scales = |len: usize, value: f32| -> Vec<u8> {
            (0..len)
                .flat_map(|i| (value * (1.0 + i as f32 * 0.001)).to_le_bytes())
                .collect()
        };
        let ws = upload(&card, &scales(n, 0.0123));
        let xd = upload(&card, &codes(1024 * k));
        let xs = upload(&card, &scales(1024, 0.37));
        let out = card.alloc(1024 * n * 4).expect("out");
        let run =
            |function: &Function, config: &tenta_backend_nvidia::kernel::LaunchConfig, m: u32| {
                function
                    .launch(
                        config.grid,
                        config.block,
                        config.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&wd),
                            Arg::Ptr(&ws),
                            Arg::Ptr(&xd),
                            Arg::Ptr(&xs),
                            Arg::Ptr(&out),
                            Arg::U32(k as u32),
                            Arg::U32(n as u32),
                            Arg::U32(m),
                        ],
                        None,
                    )
                    .expect("launch");
            };
        let answer =
            |function: &Function, config: &tenta_backend_nvidia::kernel::LaunchConfig, m: u32| {
                out.fill(0xee).expect("fill");
                run(function, config, m);
                card.synchronize().expect("wait");
                let mut host = vec![0_u8; m as usize * n * 4];
                out.read(&mut host).expect("read");
                host
            };
        let time =
            |function: &Function, config: &tenta_backend_nvidia::kernel::LaunchConfig, m: u32| {
                for _ in 0..5 {
                    run(function, config, m);
                }
                card.synchronize().expect("wait");
                let started = Instant::now();
                for _ in 0..100 {
                    run(function, config, m);
                }
                card.synchronize().expect("wait");
                started.elapsed().as_secs_f64() * 1e6 / 100.0
            };
        for m in [256_u32, 384, 385, 448, 462, 512, 576, 640, 768, 1024] {
            let plain_config = q8_gemm::fp8_tiled_stages_launch_config(
                k as u32,
                n as u32,
                m,
                q8_gemm::FP8_TILED_STAGES,
            )
            .expect("the plain launch");
            let reference = answer(&plain, &plain_config, m);
            let plain_us = time(&plain, &plain_config, m);
            let mut line = format!("K {k:5} N {n:5} M {m:4}: plain {plain_us:7.1} us");
            for (stages, (_, wide)) in &wides {
                let config = q8_gemm::fp8_wide_launch_config(k as u32, n as u32, m, *stages)
                    .expect("the wide launch");
                let differing = answer(wide, &config, m)
                    .iter()
                    .zip(&reference)
                    .filter(|(a, b)| a != b)
                    .count();
                let us = time(wide, &config, m);
                line += &format!(
                    " | wide x{stages} {us:7.1} us ({:+5.1} %, {differing} differing bytes, {} regs)",
                    (plain_us / us - 1.0) * 100.0,
                    wide.attributes().expect("attributes").registers
                );
            }
            eprintln!("{line}");
        }
    }
}

/// **The tensor-map FP8 tile against the wide one** (printed): `fp8_gemm_tiled_wide_tma` (a producer warp, bulk weight
/// copies and a swizzled tensor-map activation tile) at two and three stages of 128 codes against `fp8_gemm_tiled_wide` at the
/// engine's stage counts, the same operands; every output byte compared to the wide tile's, then each timed over a
/// hundred launches after five, at the release's FP8 shapes and the prompt pass's row counts.
#[test]
#[ignore = "opens card 0; a measurement"]
fn the_tensor_map_fp8_tile_against_the_wide_one() {
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let t = Target::Sm121a;
    let wides: Vec<(u32, (Arc<LoadedModule>, Function))> = [2_u32, 3]
        .into_iter()
        .map(|stages| (stages, load(&card, q8_gemm::fp8_gemm_tiled_wide(t, stages))))
        .collect();
    let mapped: Vec<(u32, (Arc<LoadedModule>, Function))> = [2_u32, 3]
        .into_iter()
        .map(|stages| {
            (
                stages,
                load(&card, q8_gemm::fp8_gemm_tiled_wide_tma(t, stages)),
            )
        })
        .collect();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let most = 1024_usize;
    for (k, n) in [
        (5120_usize, 6144_usize),
        (5120, 10240),
        (6144, 5120),
        (5120, 1024),
        (17408, 5120),
        (1024, 208),
    ] {
        let mut codes = |len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| match i % 1009 {
                    0 => 0x7f,
                    2 | 3 => 0x7e,
                    5..=40 => 0,
                    _ => (next() >> 33) as u8 & 0xbf,
                })
                .collect()
        };
        let w = codes(n * k);
        let wd = upload(&card, &q8_gemm::q8_tile_major_repack(&w, n, k));
        let scales = |len: usize, value: f32| -> Vec<u8> {
            (0..len)
                .flat_map(|i| (value * (1.0 + i as f32 * 0.001)).to_le_bytes())
                .collect()
        };
        let ws = upload(&card, &scales(n, 0.0123));
        let xd = upload(&card, &codes(most * k));
        let xs = upload(&card, &scales(most, 0.37));
        let map = card
            .encode_tensor_map_2d(
                &xd.view(0, xd.len()).unwrap(),
                k as u64,
                most as u64,
                k as u64,
                128,
                128,
                3,
            )
            .expect("the activation map");
        let xm = upload(&card, &map);
        let out = card.alloc(most * n * 4).expect("out");
        let run = |function: &Function,
                   config: &tenta_backend_nvidia::kernel::LaunchConfig,
                   x: &DeviceBuffer,
                   m: u32| {
            function
                .launch(
                    config.grid,
                    config.block,
                    config.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&wd),
                        Arg::Ptr(&ws),
                        Arg::Ptr(x),
                        Arg::Ptr(&xs),
                        Arg::Ptr(&out),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(m),
                    ],
                    None,
                )
                .expect("launch");
        };
        let answer = |function: &Function,
                      config: &tenta_backend_nvidia::kernel::LaunchConfig,
                      x: &DeviceBuffer,
                      m: u32| {
            out.fill(0xee).expect("fill");
            run(function, config, x, m);
            card.synchronize().expect("wait");
            let mut host = vec![0_u8; m as usize * n * 4];
            out.read(&mut host).expect("read");
            host
        };
        let time = |function: &Function,
                    config: &tenta_backend_nvidia::kernel::LaunchConfig,
                    x: &DeviceBuffer,
                    m: u32| {
            for _ in 0..5 {
                run(function, config, x, m);
            }
            card.synchronize().expect("wait");
            let started = Instant::now();
            for _ in 0..100 {
                run(function, config, x, m);
            }
            card.synchronize().expect("wait");
            started.elapsed().as_secs_f64() * 1e6 / 100.0
        };
        for m in [1_u32, 65, 256, 385, 462, 512, 768, 1000, 1024] {
            let mut line = format!("K {k:5} N {n:5} M {m:4}:");
            let mut reference: Option<Vec<u8>> = None;
            let mut best_wide = f64::MAX;
            for (stages, (_, wide)) in &wides {
                let config = q8_gemm::fp8_wide_launch_config(k as u32, n as u32, m, *stages)
                    .expect("the wide launch");
                let got = answer(wide, &config, &xd, m);
                let differing = reference
                    .as_ref()
                    .map_or(0, |r| got.iter().zip(r).filter(|(a, b)| a != b).count());
                reference.get_or_insert(got);
                let us = time(wide, &config, &xd, m);
                best_wide = best_wide.min(us);
                line += &format!(" wide x{stages} {us:7.1} us ({differing} differing) |");
            }
            let reference = reference.expect("a reference");
            for (stages, (_, tma)) in &mapped {
                let config = q8_gemm::fp8_wide_tma_launch_config(k as u32, n as u32, m, *stages)
                    .expect("the tensor-map launch");
                let differing = answer(tma, &config, &xm, m)
                    .iter()
                    .zip(&reference)
                    .filter(|(a, b)| a != b)
                    .count();
                let us = time(tma, &config, &xm, m);
                line += &format!(
                    " map x{stages} {us:7.1} us ({:+5.1} %, {differing} differing, {} regs) |",
                    (best_wide / us - 1.0) * 100.0,
                    tma.attributes().expect("attributes").registers
                );
            }
            eprintln!("{line}");
        }
    }
}
