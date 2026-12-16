// =============================================================================
// File: nvfp4_gemm_identity.rs
// Description: Every NVFP4 W4A4 product kernel a pass may take (the tile-major decode products, the tiled, deep and
//              wide tiles, the software-pipelined tiles) answers a row the same bytes at every row count where the
//              engine's choice or a launch's shape moves, and a row alone the bytes it has inside any pass, on the
//              card's own architecture. Hardware, run by hand.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test nvfp4_gemm_identity -- --ignored --nocapture --test-threads=1
//          (one test at a time: each opens the card)
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::type_complexity,
    clippy::chunks_exact_to_as_chunks
)]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::mxfp4_gemm as g;
use tenta_backend_nvidia::emitter::{EmitError, PtxKernel};
use tenta_backend_nvidia::kernel::{LaunchConfig, Target};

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

/// The row counts where the engine's choice among the kernels or a launch's shape moves: the decode product's
/// last (8) and the tile's first (9), a 64-token block's and a 128-token block's edges (63 to 65, 127 to 129: the
/// pipelined verify passes from 64 to 128 rows and the riders past each edge), the first pipelined pass
/// (256), tails of 1, 64, 65 and 127 tokens past whole 128-token tiles, the prompt's 462-row pass, a long
/// contraction's first pipelined pass (512), the tail of 64 rows from which a pass past 512 is pipelined (575, 576),
/// and a whole pass (1,024).
const ROW_COUNTS: [usize; 29] = [
    1, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257, 320, 321, 383, 384, 462, 511, 512, 513, 519,
    575, 576, 577, 1023, 1024, 1025, 1031, 1087,
];

/// **Every NVFP4 product kernel answers a row the same bytes, at every row count and alone** (the owner's rule
/// for a kernel chosen by a pass's row count). For the feed-forward's real shapes (Qwen 3.8's `K` 5,120 into 17,408
/// columns and 17,408 into 5,120, Gemma 4 31B's 5,376 into 21,504 and 21,504 into 5,376) and a small shape whose columns are not whole 128-row tiles, over weights and
/// activations with random codes, saturated codes, zero scale bytes and the E4M3 `NaN` scale byte, and a tensor
/// scale that is not a power of two: the tiled kernel's answer over 1,087 rows (a 1,024-row chunk and 63 riders) is the reference; at each row count
/// of [`ROW_COUNTS`] every kernel that takes the shape answers the reference's first rows byte for byte; and rows
/// taken alone (one-row passes over a copy of the row) answer the bytes they have inside the pass.
///
/// **Mutation.** Read a step's scale word from the other step (`sa[cb][i][1 - step]` in the pipelined body): the
/// pipelined kernels differ from the reference at every row count from 1.
#[test]
#[ignore = "opens card 0"]
fn every_nvfp4_product_kernel_answers_a_row_the_same_bytes() {
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    assert_eq!(
        card.info().compute_capability,
        (12, 1),
        "the block-scaled FP4 matrix unit is sm_121a's"
    );
    let t = Target::Sm121a;
    type Config = Box<dyn Fn(u32, u32, u32) -> Option<LaunchConfig>>;
    let ok = |c: Result<LaunchConfig, g::GemmShapeRefusal>| c.ok();
    let kernels: Vec<(&str, (Arc<LoadedModule>, Function), Config)> = vec![
        (
            "decode",
            load(&card, g::nvfp4_w4a4_gemm_tile_major(t, 1)),
            Box::new(move |k, n, m| ok(g::launch_config(k, n, m))),
        ),
        (
            "decode x4",
            load(&card, g::nvfp4_w4a4_gemm_tile_major(t, 4)),
            Box::new(move |k, n, m| {
                (k / 64)
                    .is_multiple_of(4)
                    .then(|| ok(g::launch_config(k, n, m)))?
            }),
        ),
        (
            "decode x12",
            load(&card, g::nvfp4_w4a4_gemm_tile_major(t, 12)),
            Box::new(move |k, n, m| {
                (k / 64)
                    .is_multiple_of(12)
                    .then(|| ok(g::launch_config(k, n, m)))?
            }),
        ),
        (
            "decode x16",
            load(&card, g::nvfp4_w4a4_gemm_tile_major(t, 16)),
            Box::new(move |k, n, m| {
                (k / 64)
                    .is_multiple_of(16)
                    .then(|| ok(g::launch_config(k, n, m)))?
            }),
        ),
        (
            "tiled",
            load(&card, g::nvfp4_w4a4_gemm_tiled(t)),
            Box::new(move |k, n, m| ok(g::launch_config_tiled(k, n, m))),
        ),
        (
            "deep",
            load(&card, g::nvfp4_w4a4_gemm_tiled_deep(t)),
            Box::new(move |k, n, m| ok(g::launch_config_tiled_deep(k, n, m, true))),
        ),
        (
            "wide",
            load(&card, g::nvfp4_w4a4_gemm_tiled_wide(t)),
            Box::new(move |k, n, m| ok(g::launch_config_tiled_wide(k, n, m, true))),
        ),
        (
            "pipelined 128:3:2",
            load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 3, 2)),
            Box::new(move |k, n, m| ok(g::launch_config_nvfp4_pipelined(k, n, m, 128, 3))),
        ),
        (
            "pipelined 128:3:1",
            load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 3, 1)),
            Box::new(move |k, n, m| ok(g::launch_config_nvfp4_pipelined(k, n, m, 128, 3))),
        ),
    ];
    let mut state = 0x243f_6a88_85a3_08d3_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let most = *ROW_COUNTS.last().expect("a row count");
    let scale2 = 0.012_3_f32;
    let mut compared = 0_usize;
    for (k, n) in [
        (5120_usize, 17_408_usize),
        (17_408, 5120),
        (5376, 21_504),
        (21_504, 5376),
        (1024, 208),
        (768, 208),
        (1280, 208),
        (2048, 208),
    ] {
        // codes: random nibbles, with runs of the saturated code (7 and its negative, 0xf)
        let mut codes = |len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| match (i / 97) % 11 {
                    0 => 0x77,
                    1 => 0xff,
                    _ => (next() >> 33) as u8,
                })
                .collect()
        };
        let w_codes = codes(n * k / 2);
        let x_codes = codes(most * k / 2);
        // scale bytes: unsigned E4M3 of a plausible range; every ninth row holds a zero scale byte and every
        // thirteenth the `NaN` byte 0x7f
        let mut scales = |rows: usize| -> Vec<u8> {
            let a_row = k / 16;
            (0..rows * a_row)
                .map(|i| match ((i / a_row) % 9, (i / a_row) % 13, i % a_row) {
                    (3, _, 5) => 0,
                    (_, 4, 7) => 0x7f,
                    _ => 20 + (next() % 60) as u8,
                })
                .collect()
        };
        let w_scales = scales(n);
        let x_scales = scales(most);
        let wd = upload(&card, &g::tile_major_repack(&w_codes, n, k));
        let ws = upload(&card, &g::nvfp4_scale_tile_major_repack(&w_scales, n, k));
        let (xd, xs) = (upload(&card, &x_codes), upload(&card, &x_scales));
        let out = card.alloc(most * n * 4).expect("the output");
        let run = |function: &Function,
                   config: &LaunchConfig,
                   x: (&DeviceBuffer, &DeviceBuffer),
                   m: usize| {
            out.fill(0xee).expect("fill");
            function
                .launch(
                    config.grid,
                    config.block,
                    config.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&wd),
                        Arg::Ptr(&ws),
                        Arg::Ptr(x.0),
                        Arg::Ptr(x.1),
                        Arg::Ptr(&out),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(m as u32),
                        Arg::U32(scale2.to_bits()),
                    ],
                    None,
                )
                .expect("the launch");
            card.synchronize().expect("the wait");
            let mut host = vec![0_u8; m * n * 4];
            out.read(&mut host).expect("read");
            host
        };
        let tiled = kernels
            .iter()
            .find(|(name, _, _)| *name == "tiled")
            .expect("the tiled kernel");
        let reference = run(
            &tiled.1.1,
            &tiled.2(k as u32, n as u32, most as u32).expect("the tiled launch"),
            (&xd, &xs),
            most,
        );
        // the operands reach the answer: numbers, and the `NaN` of a `NaN` scale byte
        let values = || {
            reference
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        assert!(
            values().any(f32::is_nan),
            "K {k} N {n}: no NaN reached an output"
        );
        assert!(
            values().filter(|v| v.is_finite() && *v != 0.0).count() > most * n / 2,
            "K {k} N {n}: the outputs are not numbers"
        );
        for m in ROW_COUNTS {
            for (name, (_, function), config) in &kernels {
                let Some(config) = config(k as u32, n as u32, m as u32) else {
                    continue;
                };
                let got = run(function, &config, (&xd, &xs), m);
                let differing = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
                assert_eq!(
                    differing, 0,
                    "K {k} N {n}: {name} over {m} rows differs from the tiled kernel's rows in {differing} bytes"
                );
                compared += 1;
            }
        }
        // rows alone: a copy of the row as a one-row pass, through every kernel
        for row in [0_usize, 1, 7, 100, 461, 1023] {
            let alone = (
                upload(&card, &x_codes[row * k / 2..(row + 1) * k / 2]),
                upload(&card, &x_scales[row * k / 16..(row + 1) * k / 16]),
            );
            for (name, (_, function), config) in &kernels {
                let Some(config) = config(k as u32, n as u32, 1) else {
                    continue;
                };
                let got = run(function, &config, (&alone.0, &alone.1), 1);
                assert!(
                    got == reference[row * n * 4..(row + 1) * n * 4],
                    "K {k} N {n}: row {row} alone through {name} is not the row inside the pass"
                );
                compared += 1;
            }
        }
        eprintln!("K {k} N {n}: every kernel equal at every row count and alone");
    }
    eprintln!("{compared} passes compared");
}

/// **The row counts the BF16-output products are held at**: the verify widths where the engine's choice moves (one row,
/// eight, Gemma 4's crossing at 48, the pipelined tile's first verify pass at 64 and its edges 63 and 65, 96, the tile's
/// end at 127, 128 and 129) and two tiles (255, 256).
const BF16_ROW_COUNTS: [usize; 14] = [1, 8, 9, 48, 63, 64, 65, 96, 127, 128, 129, 255, 256, 257];

/// **Every BF16-output NVFP4 product answers a row the same bytes, at every verify width and alone** (Gemma 4's `down`
/// product on the BF16 activation road, ADR-0050 amendment of 2026-12-13; the review of 905b81bae): over Gemma 4 31B's
/// `down` (21,504 into 5,376) and a small shape whose columns are not whole 128-row tiles, operands drawn as
/// [`every_nvfp4_product_kernel_answers_a_row_the_same_bytes`] draws them, the tiled BF16 kernel's answer over 257 rows
/// is the reference; at each of [`BF16_ROW_COUNTS`] every BF16-output kernel that takes the shape answers its first rows
/// byte for byte, and rows taken alone answer the bytes they have inside the pass.
#[test]
#[ignore = "opens card 0"]
fn every_bf16_output_nvfp4_product_answers_a_row_the_same_bytes() {
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    assert_eq!(
        card.info().compute_capability,
        (12, 1),
        "the block-scaled FP4 matrix unit is sm_121a's"
    );
    let t = Target::Sm121a;
    type Config = Box<dyn Fn(u32, u32, u32) -> Option<LaunchConfig>>;
    let ok = |c: Result<LaunchConfig, g::GemmShapeRefusal>| c.ok();
    let unrolled = |unroll: u32| -> Config {
        Box::new(move |k, n, m| {
            (k / 64)
                .is_multiple_of(unroll)
                .then(|| g::launch_config(k, n, m).ok())?
        })
    };
    let kernels: Vec<(&str, (Arc<LoadedModule>, Function), Config)> = vec![
        (
            "decode",
            load(&card, g::nvfp4_w4a4_gemm_tile_major_bf16(t, 1)),
            unrolled(1),
        ),
        (
            "decode x4",
            load(&card, g::nvfp4_w4a4_gemm_tile_major_bf16(t, 4)),
            unrolled(4),
        ),
        (
            "decode x12",
            load(&card, g::nvfp4_w4a4_gemm_tile_major_bf16(t, 12)),
            unrolled(12),
        ),
        (
            "decode x16",
            load(&card, g::nvfp4_w4a4_gemm_tile_major_bf16(t, 16)),
            unrolled(16),
        ),
        (
            "tiled",
            load(&card, g::nvfp4_w4a4_gemm_tiled_bf16(t)),
            Box::new(move |k, n, m| ok(g::launch_config_tiled(k, n, m))),
        ),
        (
            "deep",
            load(&card, g::nvfp4_w4a4_gemm_tiled_deep_bf16(t)),
            Box::new(move |k, n, m| ok(g::launch_config_tiled_deep(k, n, m, true))),
        ),
        (
            "wide",
            load(&card, g::nvfp4_w4a4_gemm_tiled_wide_bf16(t)),
            Box::new(move |k, n, m| ok(g::launch_config_tiled_wide(k, n, m, true))),
        ),
        (
            "pipelined 128:3:2",
            load(&card, g::nvfp4_w4a4_gemm_pipelined_bf16(t, 128, 3, 2)),
            Box::new(move |k, n, m| ok(g::launch_config_nvfp4_pipelined(k, n, m, 128, 3))),
        ),
    ];
    let mut state = 0x1319_8a2e_0370_7344_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let most = *BF16_ROW_COUNTS.last().expect("a row count");
    let scale2 = 0.012_3_f32;
    let mut compared = 0_usize;
    for (k, n) in [
        (21_504_usize, 5376_usize),
        (5120, 17_408),
        (1024, 208),
        (768, 208),
        (1280, 208),
        (2048, 208),
    ] {
        let mut codes = |len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| match (i / 97) % 11 {
                    0 => 0x77,
                    1 => 0xff,
                    _ => (next() >> 33) as u8,
                })
                .collect()
        };
        let w_codes = codes(n * k / 2);
        let x_codes = codes(most * k / 2);
        let mut scales = |rows: usize| -> Vec<u8> {
            let a_row = k / 16;
            (0..rows * a_row)
                .map(|i| match ((i / a_row) % 9, (i / a_row) % 13, i % a_row) {
                    (3, _, 5) => 0,
                    (_, 4, 7) => 0x7f,
                    _ => 20 + (next() % 60) as u8,
                })
                .collect()
        };
        let w_scales = scales(n);
        let x_scales = scales(most);
        let wd = upload(&card, &g::tile_major_repack(&w_codes, n, k));
        let ws = upload(&card, &g::nvfp4_scale_tile_major_repack(&w_scales, n, k));
        let (xd, xs) = (upload(&card, &x_codes), upload(&card, &x_scales));
        let out = card.alloc(most * n * 2).expect("the output");
        let run = |function: &Function,
                   config: &LaunchConfig,
                   x: (&DeviceBuffer, &DeviceBuffer),
                   m: usize| {
            out.fill(0xee).expect("fill");
            function
                .launch(
                    config.grid,
                    config.block,
                    config.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&wd),
                        Arg::Ptr(&ws),
                        Arg::Ptr(x.0),
                        Arg::Ptr(x.1),
                        Arg::Ptr(&out),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(m as u32),
                        Arg::U32(scale2.to_bits()),
                    ],
                    None,
                )
                .expect("the launch");
            card.synchronize().expect("the wait");
            let mut host = vec![0_u8; m * n * 2];
            out.read(&mut host).expect("read");
            host
        };
        let tiled = kernels
            .iter()
            .find(|(name, _, _)| *name == "tiled")
            .expect("the tiled kernel");
        let reference = run(
            &tiled.1.1,
            &tiled.2(k as u32, n as u32, most as u32).expect("the tiled launch"),
            (&xd, &xs),
            most,
        );
        let values = || {
            reference
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
        };
        assert!(
            values().any(f32::is_nan),
            "K {k} N {n}: no NaN reached an output"
        );
        assert!(
            values().filter(|v| v.is_finite() && *v != 0.0).count() > most * n / 2,
            "K {k} N {n}: the outputs are not numbers"
        );
        for m in BF16_ROW_COUNTS {
            for (name, (_, function), config) in &kernels {
                let Some(config) = config(k as u32, n as u32, m as u32) else {
                    continue;
                };
                let got = run(function, &config, (&xd, &xs), m);
                let differing = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
                assert_eq!(
                    differing, 0,
                    "K {k} N {n}: {name} over {m} rows differs from the tiled kernel's rows in {differing} bytes"
                );
                compared += 1;
            }
        }
        for row in [0_usize, 1, 47, 63, 64, 128, 256] {
            let alone = (
                upload(&card, &x_codes[row * k / 2..(row + 1) * k / 2]),
                upload(&card, &x_scales[row * k / 16..(row + 1) * k / 16]),
            );
            for (name, (_, function), config) in &kernels {
                let Some(config) = config(k as u32, n as u32, 1) else {
                    continue;
                };
                let got = run(function, &config, (&alone.0, &alone.1), 1);
                assert!(
                    got == reference[row * n * 2..(row + 1) * n * 2],
                    "K {k} N {n}: row {row} alone through {name} is not the row inside the pass"
                );
                compared += 1;
            }
        }
        eprintln!("K {k} N {n}: every BF16-output kernel equal at every row count and alone");
    }
    eprintln!("{compared} BF16-output passes compared");
}

/// **What each NVFP4 prompt kernel costs at the feed-forward's shapes** (a measurement, printed): the tiled, deep
/// and wide tiles and the pipelined ones, twenty launches each after five, at 1,024 and 462 rows.
#[test]
#[ignore = "opens card 0; a measurement"]
fn the_time_of_each_nvfp4_prompt_kernel() {
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let t = Target::Sm121a;
    let kernels: Vec<(
        &str,
        (Arc<LoadedModule>, Function),
        Box<dyn Fn(u32, u32, u32) -> Option<LaunchConfig>>,
    )> = vec![
        (
            "tiled",
            load(&card, g::nvfp4_w4a4_gemm_tiled(t)),
            Box::new(|k, n, m| g::launch_config_tiled(k, n, m).ok()),
        ),
        (
            "deep",
            load(&card, g::nvfp4_w4a4_gemm_tiled_deep(t)),
            Box::new(|k, n, m| g::launch_config_tiled_deep(k, n, m, true).ok()),
        ),
        (
            "wide",
            load(&card, g::nvfp4_w4a4_gemm_tiled_wide(t)),
            Box::new(|k, n, m| g::launch_config_tiled_wide(k, n, m, true).ok()),
        ),
        (
            "pipelined 128:3:2",
            load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 3, 2)),
            Box::new(|k, n, m| g::launch_config_nvfp4_pipelined(k, n, m, 128, 3).ok()),
        ),
        (
            "pipelined 128:3:1",
            load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 3, 1)),
            Box::new(|k, n, m| g::launch_config_nvfp4_pipelined(k, n, m, 128, 3).ok()),
        ),
        (
            "pipelined 128:2:2",
            load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 2, 2)),
            Box::new(|k, n, m| g::launch_config_nvfp4_pipelined(k, n, m, 128, 2).ok()),
        ),
        (
            "pipelined 128:2:1",
            load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 2, 1)),
            Box::new(|k, n, m| g::launch_config_nvfp4_pipelined(k, n, m, 128, 2).ok()),
        ),
        (
            "pipelined 128:4:2",
            load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 4, 2)),
            Box::new(|k, n, m| g::launch_config_nvfp4_pipelined(k, n, m, 128, 4).ok()),
        ),
        (
            "pipelined 64:3:2",
            load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 64, 3, 2)),
            Box::new(|k, n, m| g::launch_config_nvfp4_pipelined(k, n, m, 64, 3).ok()),
        ),
        (
            "pipelined 64:4:2",
            load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 64, 4, 2)),
            Box::new(|k, n, m| g::launch_config_nvfp4_pipelined(k, n, m, 64, 4).ok()),
        ),
    ];
    let mut state = 0x1357_9bdf_2468_ace0_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for (k, n) in [(5120_usize, 17_408_usize), (17_408, 5120)] {
        let w: Vec<u8> = (0..n * k / 2).map(|_| (next() >> 33) as u8).collect();
        let wd = upload(&card, &g::tile_major_repack(&w, n, k));
        let ws = upload(
            &card,
            &(0..n * k / 16)
                .map(|_| 20 + (next() % 60) as u8)
                .collect::<Vec<_>>(),
        );
        let xd = upload(
            &card,
            &(0..1024 * k / 2)
                .map(|_| (next() >> 33) as u8)
                .collect::<Vec<_>>(),
        );
        let xs = upload(
            &card,
            &(0..1024 * k / 16)
                .map(|_| 20 + (next() % 60) as u8)
                .collect::<Vec<_>>(),
        );
        let out = card.alloc(1024 * n * 4).expect("the output");
        for m in [
            1024_u32, 462, 129, 192, 256, 257, 320, 321, 384, 512, 513, 544, 576, 577, 640,
        ] {
            for (name, (_, function), config) in &kernels {
                let Some(config) = config(k as u32, n as u32, m) else {
                    continue;
                };
                let launch = || {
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
                                Arg::U32(0.012_3_f32.to_bits()),
                            ],
                            None,
                        )
                        .expect("the launch");
                };
                for _ in 0..5 {
                    launch();
                }
                card.synchronize().expect("the wait");
                let started = std::time::Instant::now();
                for _ in 0..100 {
                    launch();
                }
                card.synchronize().expect("the wait");
                eprintln!(
                    "K {k} N {n} M {m}: {name:18} {:8.1} us",
                    started.elapsed().as_secs_f64() * 1e6 / 100.0
                );
            }
        }
    }
}

/// **Diagnostic**: the NVFP4 decode tile (`nvfp4_w4a4_gemm_tm<unroll>`, the same bits at every unroll) at Gemma 4 31B's
/// feed-forward shapes, one and eight rows, as GB/s of its weights' bytes (codes and scales) read once.
#[test]
#[ignore = "opens card 0; a measurement"]
fn the_time_of_the_nvfp4_decode_tile() {
    const COPIES: usize = 300;
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let t = Target::Sm121a;
    let kernels: Vec<(u32, (Arc<LoadedModule>, Function))> = [1_u32, 4, 8, 12, 16]
        .iter()
        .map(|&u| (u, load(&card, g::nvfp4_w4a4_gemm_tile_major(t, u))))
        .collect();
    let mut state = 0x2468_ace0_1357_9bdf_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // Gemma 4 31B's feed-forward, then Qwen3.8 27B's (its gate and up products as one, and its down product)
    for (k, n) in [
        (5376_usize, 21_504_usize),
        (21_504, 5376),
        (5120, 34_816),
        (17_408, 5120),
    ] {
        let w: Vec<u8> = (0..n * k / 2).map(|_| (next() >> 33) as u8).collect();
        // COPIES copies of the matrix (19.5 GB, past every cache), launched in turn, so each launch reads its weights from memory and not the L2
        let tiles = g::tile_major_repack(&w, n, k);
        let scales: Vec<u8> = (0..n * k / 16).map(|_| 20 + (next() % 60) as u8).collect();
        let copies: Vec<(DeviceBuffer, DeviceBuffer)> = (0..COPIES)
            .map(|_| (upload(&card, &tiles), upload(&card, &scales)))
            .collect();
        let xd = upload(
            &card,
            &(0..8 * k / 2)
                .map(|_| (next() >> 33) as u8)
                .collect::<Vec<_>>(),
        );
        let xs = upload(
            &card,
            &(0..8 * k / 16)
                .map(|_| 20 + (next() % 60) as u8)
                .collect::<Vec<_>>(),
        );
        let out = card.alloc(8 * n * 4).expect("the output");
        let bytes = (n * k / 2 + n * k / 16) as f64;
        for m in [1_u32, 8] {
            let mut answers: Vec<Vec<u8>> = Vec::new();
            for (unroll, (_, function)) in &kernels {
                let Ok(config) = g::launch_config_deep(k as u32, n as u32, m, *unroll, true) else {
                    continue;
                };
                let turn = std::cell::Cell::new(0_usize);
                let launch = || {
                    let (wd, ws) = &copies[turn.get() % copies.len()];
                    turn.set(turn.get() + 1);
                    function
                        .launch(
                            config.grid,
                            config.block,
                            config.dynamic_shared_bytes,
                            &[
                                Arg::Ptr(wd),
                                Arg::Ptr(ws),
                                Arg::Ptr(&xd),
                                Arg::Ptr(&xs),
                                Arg::Ptr(&out),
                                Arg::U32(k as u32),
                                Arg::U32(n as u32),
                                Arg::U32(m),
                                Arg::U32(0.012_3_f32.to_bits()),
                            ],
                            None,
                        )
                        .expect("the launch");
                };
                for _ in 0..5 {
                    launch();
                }
                card.synchronize().expect("the wait");
                let started = std::time::Instant::now();
                for _ in 0..200 {
                    launch();
                }
                card.synchronize().expect("the wait");
                // one more launch on the first copy, the answer compared across the kernels
                turn.set(0);
                let us_end = started.elapsed();
                launch();
                card.synchronize().expect("the wait");
                let us = us_end.as_secs_f64() * 1e6 / 200.0;
                eprintln!(
                    "diagnostic: K {k} N {n} M {m}: tm{unroll:<2} {us:7.1} us {:6.1} GB/s",
                    bytes / us / 1e3
                );
                let mut answer = vec![0_u8; m as usize * n * 4];
                out.read(&mut answer).expect("the output");
                answers.push(answer);
            }
            assert!(
                answers.windows(2).all(|pair| pair[0] == pair[1]),
                "K {k} N {n} M {m}: the layouts' answers differ"
            );
        }
    }
}

/// **Diagnostic**: the NVFP4 products a verify pass takes (`nvfp4_w4a4_gemm_tiled`, and the decode tile `tm12` beside it)
/// at Gemma 4 31B's feed-forward shapes and verify widths of 16 to 128 rows, as GB/s of their weights' bytes (codes and
/// scales) read once.
#[test]
#[ignore = "opens card 0; a measurement"]
fn the_time_of_the_nvfp4_verify_products() {
    const COPIES: usize = 200;
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let t = Target::Sm121a;
    let (_a, tiled) = load(&card, g::nvfp4_w4a4_gemm_tiled(t));
    let (_b, decode) = load(&card, g::nvfp4_w4a4_gemm_tile_major(t, 12));
    let (_w, wide) = load(&card, g::nvfp4_w4a4_gemm_tiled_wide(t));
    let (_p2, pipelined2) = load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 3, 2));
    let (_p1, pipelined1) = load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 3, 1));
    let mut state = 0x1357_9bdf_2468_ace0_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for (k, n) in [(5376_usize, 21_504_usize), (21_504, 5376)] {
        let w: Vec<u8> = (0..n * k / 2).map(|_| (next() >> 33) as u8).collect();
        let tiles = g::tile_major_repack(&w, n, k);
        let scales: Vec<u8> = (0..n * k / 16).map(|_| 20 + (next() % 60) as u8).collect();
        let copies: Vec<(DeviceBuffer, DeviceBuffer)> = (0..COPIES)
            .map(|_| (upload(&card, &tiles), upload(&card, &scales)))
            .collect();
        let most = 128_usize;
        let xd = upload(
            &card,
            &(0..most * k / 2)
                .map(|_| (next() >> 33) as u8)
                .collect::<Vec<_>>(),
        );
        let xs = upload(
            &card,
            &(0..most * k / 16)
                .map(|_| 20 + (next() % 60) as u8)
                .collect::<Vec<_>>(),
        );
        let out = card.alloc(most * n * 4).expect("the output");
        let bytes = (n * k / 2 + n * k / 16) as f64;
        for m in [16_u32, 32, 64, 128] {
            for (name, function, config) in [
                (
                    "tiled",
                    &tiled,
                    g::launch_config_tiled(k as u32, n as u32, m),
                ),
                (
                    "tm12",
                    &decode,
                    g::launch_config_deep(k as u32, n as u32, m, 12, true),
                ),
                (
                    "wide",
                    &wide,
                    g::launch_config_tiled_wide(k as u32, n as u32, m, true),
                ),
                (
                    "pipe:2",
                    &pipelined2,
                    g::launch_config_nvfp4_pipelined(k as u32, n as u32, m, 128, 3),
                ),
                (
                    "pipe:1",
                    &pipelined1,
                    g::launch_config_nvfp4_pipelined(k as u32, n as u32, m, 128, 3),
                ),
            ] {
                let Ok(config) = config else { continue };
                let turn = std::cell::Cell::new(0_usize);
                let launch = || {
                    let (wd, ws) = &copies[turn.get() % copies.len()];
                    turn.set(turn.get() + 1);
                    function
                        .launch(
                            config.grid,
                            config.block,
                            config.dynamic_shared_bytes,
                            &[
                                Arg::Ptr(wd),
                                Arg::Ptr(ws),
                                Arg::Ptr(&xd),
                                Arg::Ptr(&xs),
                                Arg::Ptr(&out),
                                Arg::U32(k as u32),
                                Arg::U32(n as u32),
                                Arg::U32(m),
                                Arg::U32(0.012_3_f32.to_bits()),
                            ],
                            None,
                        )
                        .expect("the launch");
                };
                for _ in 0..5 {
                    launch();
                }
                card.synchronize().expect("the wait");
                let started = std::time::Instant::now();
                for _ in 0..200 {
                    launch();
                }
                card.synchronize().expect("the wait");
                let us = started.elapsed().as_secs_f64() * 1e6 / 200.0;
                eprintln!(
                    "diagnostic: K {k} N {n} M {m}: {name:6} grid {:?} {us:7.1} us {:6.1} GB/s",
                    config.grid,
                    bytes / us / 1e3
                );
            }
        }
    }
}

/// **The fused feed-forward kernel answers the bytes of the two products followed by the quantiser.**
/// `nvfp4_w4a4_gemm_pipelined_silu` (gate and up in one kernel, `silu(gate) * up` quantised in its epilogue, no `f32`
/// row) against `nvfp4_w4a4_gemm_pipelined` for the gate and for the up weights and then
/// `nvfp4_silu_quantize_f32` over their two rows: the NVFP4 code bytes and the E4M3 block scales, byte for byte, at
/// the feed-forward's real shape and a small one, at row counts across a launch's edges, each weight with its own
/// tensor scale. The operands give blocks of every kind the quantiser distinguishes: numbers, a `NaN` (the `NaN`
/// scale byte in the activations and in a weight row: scale byte `0x7f`, zero codes), all-zero blocks (sixteen gate
/// rows whose scales are zero: scale zero, zero codes) and blocks under the least E4M3 (sixteen up rows of the
/// smallest scale).
///
/// **Mutation.** Take a block's largest magnitude over the lane's own two values alone (drop the butterfly): the
/// scale bytes differ.
#[test]
#[ignore = "opens card 0"]
fn the_fused_feed_forward_equals_the_two_products_and_the_quantiser() {
    use tenta_backend_nvidia::emitter::kernels::mxfp4_quantize as q;
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let t = Target::Sm121a;
    let (_a, product) = load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 3, 2));
    let (_b, quantiser) = load(&card, q::nvfp4_silu_quantize_f32(t));
    let (_c, fused) = load(&card, g::nvfp4_w4a4_gemm_pipelined_silu(t, 128, 3));
    let mut state = 0x6a09_e667_f3bc_c908_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (gate_scale2, up_scale2) = (0.012_3_f32, 0.004_56_f32);
    let mut compared = 0_usize;
    for (k, n) in [(5120_usize, 17_408_usize), (1024, 320)] {
        let most = 1024_usize;
        let mut codes =
            |len: usize| -> Vec<u8> { (0..len).map(|_| (next() >> 33) as u8).collect() };
        let (gate_codes, up_codes, x_codes) =
            (codes(n * k / 2), codes(n * k / 2), codes(most * k / 2));
        let a_row = k / 16;
        // weight row `row`'s scale bytes: `special` picks whole rows of zeros or of the least scale
        let mut scales = |rows: usize, special: &dyn Fn(usize) -> Option<u8>| -> Vec<u8> {
            (0..rows * a_row)
                .map(
                    |i| match (special(i / a_row), (i / a_row) % 37, i % a_row) {
                        (Some(byte), _, _) => byte,
                        (None, 5, 9) => 0x7f,
                        // scales of 0.25 to 2, so the gate is of the order of one and the blocks spread over the codes
                        _ => 40 + (next() % 24) as u8,
                    },
                )
                .collect()
        };
        let gate_scales = scales(n, &|row| (16..32).contains(&(row % 256)).then_some(0));
        let up_scales = scales(n, &|row| (96..112).contains(&(row % 256)).then_some(1));
        let x_scales = scales(most, &|_| None);
        let gd = upload(&card, &g::tile_major_repack(&gate_codes, n, k));
        let ud = upload(&card, &g::tile_major_repack(&up_codes, n, k));
        let (gs, us) = (
            upload(&card, &g::nvfp4_scale_tile_major_repack(&gate_scales, n, k)),
            upload(&card, &g::nvfp4_scale_tile_major_repack(&up_scales, n, k)),
        );
        let (xd, xs) = (upload(&card, &x_codes), upload(&card, &x_scales));
        let gate_out = card.alloc(most * n * 4).expect("the gate row");
        let up_out = card.alloc(most * n * 4).expect("the up row");
        let buffers = || {
            (
                card.alloc(most * n / 2).expect("codes"),
                card.alloc(most * n / 16).expect("scales"),
            )
        };
        let (want_codes, want_scales) = buffers();
        let (got_codes, got_scales) = buffers();
        let read = |buffer: &DeviceBuffer, len: usize| {
            let mut host = vec![0_u8; len];
            buffer.read(&mut host).expect("read");
            host
        };
        for m in [
            1_usize, 8, 63, 64, 65, 96, 127, 128, 129, 256, 257, 321, 462, 512, 576, 1023, 1024,
        ] {
            for buffer in [&want_codes, &want_scales, &got_codes, &got_scales] {
                buffer.fill(0xee).expect("fill");
            }
            let config = g::launch_config_nvfp4_pipelined(k as u32, n as u32, m as u32, 128, 3)
                .expect("the product's launch");
            for (data, scale, out, scale2) in [
                (&gd, &gs, &gate_out, gate_scale2),
                (&ud, &us, &up_out, up_scale2),
            ] {
                product
                    .launch(
                        config.grid,
                        config.block,
                        config.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(data),
                            Arg::Ptr(scale),
                            Arg::Ptr(&xd),
                            Arg::Ptr(&xs),
                            Arg::Ptr(out),
                            Arg::U32(k as u32),
                            Arg::U32(n as u32),
                            Arg::U32(m as u32),
                            Arg::U32(scale2.to_bits()),
                        ],
                        None,
                    )
                    .expect("a product");
            }
            let quantise = q::launch_config(n as u32, m as u32).expect("the quantiser's launch");
            quantiser
                .launch(
                    quantise.grid,
                    quantise.block,
                    0,
                    &[
                        Arg::Ptr(&gate_out),
                        Arg::Ptr(&up_out),
                        Arg::Ptr(&want_codes),
                        Arg::Ptr(&want_scales),
                        Arg::U32(n as u32),
                        Arg::U32(m as u32),
                    ],
                    None,
                )
                .expect("the quantiser");
            let config =
                g::launch_config_nvfp4_pipelined_silu(k as u32, n as u32, m as u32, 128, 3)
                    .expect("the fused launch");
            fused
                .launch(
                    config.grid,
                    config.block,
                    config.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&gd),
                        Arg::Ptr(&gs),
                        Arg::Ptr(&ud),
                        Arg::Ptr(&us),
                        Arg::Ptr(&xd),
                        Arg::Ptr(&xs),
                        Arg::Ptr(&got_codes),
                        Arg::Ptr(&got_scales),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(m as u32),
                        Arg::U32(gate_scale2.to_bits()),
                        Arg::U32(up_scale2.to_bits()),
                    ],
                    None,
                )
                .expect("the fused kernel");
            card.synchronize().expect("the wait");
            let (wc, ws) = (read(&want_codes, m * n / 2), read(&want_scales, m * n / 16));
            let (gc, gsb) = (read(&got_codes, m * n / 2), read(&got_scales, m * n / 16));
            // every kind of block is there
            assert!(ws.contains(&0x7f), "K {k} N {n} M {m}: no NaN block");
            assert!(ws.contains(&0), "K {k} N {n} M {m}: no zero block");
            let numbers = ws
                .iter()
                .filter(|b| !matches!(**b, 0 | 0x7e | 0x7f))
                .count();
            assert!(
                numbers > ws.len() / 3,
                "K {k} N {n} M {m}: {numbers} of {} blocks are numbers under the saturated scale",
                ws.len()
            );
            let differing = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x != y).count();
            assert_eq!(
                differing(&gsb, &ws),
                0,
                "K {k} N {n} M {m}: the scale bytes differ"
            );
            assert_eq!(
                differing(&gc, &wc),
                0,
                "K {k} N {n} M {m}: the code bytes differ"
            );
            // nothing past the pass's rows is written
            assert!(
                read(&got_codes, most * n / 2)[m * n / 2..]
                    .iter()
                    .all(|b| *b == 0xee),
                "K {k} N {n} M {m}: codes written past the pass"
            );
            assert!(
                read(&got_scales, most * n / 16)[m * n / 16..]
                    .iter()
                    .all(|b| *b == 0xee),
                "K {k} N {n} M {m}: scales written past the pass"
            );
            compared += 1;
        }
        eprintln!("K {k} N {n}: the fused kernel equals the products and the quantiser");
    }
    eprintln!("{compared} passes compared");
}

/// **The fused GeGLU feed-forward kernel answers the bytes of the two products, the GeGLU and the quantiser.**
/// `nvfp4_w4a4_gemm_pipelined_geglu` (Gemma 4's gate and up in one kernel, `gelu_tanh(gate) * up` divided by the down
/// product's global scale and quantised in its epilogue) against `nvfp4_w4a4_gemm_pipelined` for the gate and for the up
/// weights, `gemma4_geglu_f32` writing their `f32` rows and `nvfp4_quantize_global_f32` under that global scale: the
/// NVFP4 code bytes and the E4M3 block scales, byte for byte, at Gemma 4 31B's feed-forward shape and a small one, at row
/// counts across a launch's edges, under a global scale that is not a power of two and under 1.0. The operands give
/// `NaN` blocks, zero blocks and blocks of numbers, as in [`the_fused_feed_forward_equals_the_two_products_and_the_quantiser`].
///
/// **Mutation.** Multiply by the global scale instead of dividing: the codes differ.
#[test]
#[ignore = "opens card 0"]
fn the_fused_geglu_equals_the_two_products_the_geglu_and_the_quantiser() {
    use tenta_backend_nvidia::emitter::kernels::gemma4_kernels as gk;
    use tenta_backend_nvidia::emitter::kernels::mxfp4_quantize as q;
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let t = Target::Sm121a;
    let (_a, product) = load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 3, 2));
    let (_b, geglu) = load(&card, gk::gemma4_geglu_f32(t, gk::ActivationBlocks::F32));
    let (_c, quantiser) = load(&card, q::nvfp4_quantize_global_f32(t));
    let (_d, fused) = load(&card, g::nvfp4_w4a4_gemm_pipelined_geglu(t, 128, 3));
    let mut state = 0x3c6e_f372_fe94_f82b_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (gate_scale2, up_scale2) = (0.012_3_f32, 0.004_56_f32);
    let mut compared = 0_usize;
    for (k, n) in [(5376_usize, 21_504_usize), (1024, 320)] {
        let most = 1024_usize;
        let mut codes =
            |len: usize| -> Vec<u8> { (0..len).map(|_| (next() >> 33) as u8).collect() };
        let (gate_codes, up_codes, x_codes) =
            (codes(n * k / 2), codes(n * k / 2), codes(most * k / 2));
        let a_row = k / 16;
        let mut scales = |rows: usize, special: &dyn Fn(usize) -> Option<u8>| -> Vec<u8> {
            (0..rows * a_row)
                .map(
                    |i| match (special(i / a_row), (i / a_row) % 37, i % a_row) {
                        (Some(byte), _, _) => byte,
                        (None, 5, 9) => 0x7f,
                        _ => 40 + (next() % 24) as u8,
                    },
                )
                .collect()
        };
        let gate_scales = scales(n, &|row| (16..32).contains(&(row % 256)).then_some(0));
        let up_scales = scales(n, &|row| (96..112).contains(&(row % 256)).then_some(1));
        let x_scales = scales(most, &|_| None);
        let gd = upload(&card, &g::tile_major_repack(&gate_codes, n, k));
        let ud = upload(&card, &g::tile_major_repack(&up_codes, n, k));
        let (gs, us) = (
            upload(&card, &g::nvfp4_scale_tile_major_repack(&gate_scales, n, k)),
            upload(&card, &g::nvfp4_scale_tile_major_repack(&up_scales, n, k)),
        );
        let (xd, xs) = (upload(&card, &x_codes), upload(&card, &x_scales));
        let gate_out = card.alloc(most * n * 4).expect("the gate row");
        let up_out = card.alloc(most * n * 4).expect("the up row");
        let buffers = || {
            (
                card.alloc(most * n / 2).expect("codes"),
                card.alloc(most * n / 16).expect("scales"),
            )
        };
        let (want_codes, want_scales) = buffers();
        let (got_codes, got_scales) = buffers();
        let read = |buffer: &DeviceBuffer, len: usize| {
            let mut host = vec![0_u8; len];
            buffer.read(&mut host).expect("read");
            host
        };
        for global in [0.037_1_f32, 1.0] {
            for m in [
                1_usize, 63, 64, 65, 96, 127, 128, 129, 256, 257, 321, 462, 512, 576, 1023, 1024,
            ] {
                for buffer in [&want_codes, &want_scales, &got_codes, &got_scales] {
                    buffer.fill(0xee).expect("fill");
                }
                let config = g::launch_config_nvfp4_pipelined(k as u32, n as u32, m as u32, 128, 3)
                    .expect("the product's launch");
                for (data, scale, out, scale2) in [
                    (&gd, &gs, &gate_out, gate_scale2),
                    (&ud, &us, &up_out, up_scale2),
                ] {
                    product
                        .launch(
                            config.grid,
                            config.block,
                            config.dynamic_shared_bytes,
                            &[
                                Arg::Ptr(data),
                                Arg::Ptr(scale),
                                Arg::Ptr(&xd),
                                Arg::Ptr(&xs),
                                Arg::Ptr(out),
                                Arg::U32(k as u32),
                                Arg::U32(n as u32),
                                Arg::U32(m as u32),
                                Arg::U32(scale2.to_bits()),
                            ],
                            None,
                        )
                        .expect("a product");
                }
                // the GeGLU's f32 rows over the gate's, as the program writes them
                let c = gk::geglu_launch_config(n as u32, m as u32, n as u32, n as u32)
                    .expect("the GeGLU's launch");
                geglu
                    .launch(
                        c.grid,
                        c.block,
                        0,
                        &[
                            Arg::Ptr(&gate_out),
                            Arg::Ptr(&up_out),
                            Arg::Ptr(&gate_out),
                            Arg::Ptr(&gate_out),
                            Arg::U32(n as u32),
                            Arg::U32(n as u32),
                            Arg::U32(n as u32),
                            Arg::U32(m as u32),
                        ],
                        None,
                    )
                    .expect("the GeGLU");
                let quantise =
                    q::launch_config(n as u32, m as u32).expect("the quantiser's launch");
                quantiser
                    .launch(
                        quantise.grid,
                        quantise.block,
                        0,
                        &[
                            Arg::Ptr(&gate_out),
                            Arg::Ptr(&want_codes),
                            Arg::Ptr(&want_scales),
                            Arg::U32(n as u32),
                            Arg::U32(m as u32),
                            Arg::U32(global.to_bits()),
                        ],
                        None,
                    )
                    .expect("the quantiser");
                let config =
                    g::launch_config_nvfp4_pipelined_silu(k as u32, n as u32, m as u32, 128, 3)
                        .expect("the fused launch");
                fused
                    .launch(
                        config.grid,
                        config.block,
                        config.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&gd),
                            Arg::Ptr(&gs),
                            Arg::Ptr(&ud),
                            Arg::Ptr(&us),
                            Arg::Ptr(&xd),
                            Arg::Ptr(&xs),
                            Arg::Ptr(&got_codes),
                            Arg::Ptr(&got_scales),
                            Arg::U32(k as u32),
                            Arg::U32(n as u32),
                            Arg::U32(m as u32),
                            Arg::U32(gate_scale2.to_bits()),
                            Arg::U32(up_scale2.to_bits()),
                            Arg::U32(global.to_bits()),
                        ],
                        None,
                    )
                    .expect("the fused kernel");
                card.synchronize().expect("the wait");
                let (wc, ws) = (read(&want_codes, m * n / 2), read(&want_scales, m * n / 16));
                let (gc, gsb) = (read(&got_codes, m * n / 2), read(&got_scales, m * n / 16));
                assert!(ws.contains(&0x7f), "K {k} N {n} M {m}: no NaN block");
                assert!(ws.contains(&0), "K {k} N {n} M {m}: no zero block");
                let numbers = ws
                    .iter()
                    .filter(|b| !matches!(**b, 0 | 0x7e | 0x7f))
                    .count();
                assert!(
                    numbers > ws.len() / 3,
                    "K {k} N {n} M {m} global {global}: {numbers} of {} blocks are numbers",
                    ws.len()
                );
                let differing =
                    |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x != y).count();
                assert_eq!(
                    differing(&gsb, &ws),
                    0,
                    "K {k} N {n} M {m} global {global}: the scale bytes differ"
                );
                assert_eq!(
                    differing(&gc, &wc),
                    0,
                    "K {k} N {n} M {m} global {global}: the code bytes differ"
                );
                assert!(
                    read(&got_codes, most * n / 2)[m * n / 2..]
                        .iter()
                        .all(|b| *b == 0xee),
                    "K {k} N {n} M {m}: codes written past the pass"
                );
                assert!(
                    read(&got_scales, most * n / 16)[m * n / 16..]
                        .iter()
                        .all(|b| *b == 0xee),
                    "K {k} N {n} M {m}: scales written past the pass"
                );
                compared += 1;
            }
        }
        eprintln!("K {k} N {n}: the fused GeGLU equals the products, the GeGLU and the quantiser");
    }
    eprintln!("{compared} passes compared");
}

/// **The NVFP4 quantiser and product answer the definition** (`tenta_numerics::nvfp4`, ADR-0012 amendment of
/// 2026-12-11) at Gemma 4 31B's feed-forward contractions: `nvfp4_quantize_global_f32` writes the codes and scales
/// `quantise` writes, byte for byte, under a release's global scales (one not a power of two) and under 1.0, where its
/// bytes are `nvfp4_quantize_f32`'s too; and the tiled product (every product kernel answers its bytes,
/// [`every_nvfp4_product_kernel_answers_a_row_the_same_bytes`]) under the tensor scale `weight_scale_2 * input_scale`
/// is within `1e-5` of the terms' magnitudes of `product_reference`, the bound of the block-scaled MXFP4 product. The
/// activations span sixteen binades a block and hold zero blocks and a `NaN`.
///
/// **Mutation.** Multiply by the global scale instead of dividing: the codes differ under every scale but 1.0.
#[test]
#[ignore = "opens card 0"]
fn the_nvfp4_quantiser_and_product_answer_the_definition() {
    use tenta_backend_nvidia::emitter::kernels::mxfp4_quantize as q;
    use tenta_numerics::nvfp4;
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let t = Target::Sm121a;
    let (_a, global) = load(&card, q::nvfp4_quantize_global_f32(t));
    let (_b, plain) = load(&card, q::nvfp4_quantize_f32(t));
    let (_c, product) = load(&card, g::nvfp4_w4a4_gemm_tiled(t));
    let mut state = 0xbb67_ae85_84ca_a73b_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let m = 48_usize;
    let weight_global = 1.733_4e-4_f32;
    for (k, n) in [(5376_usize, 21_504_usize), (21_504, 5376)] {
        // activations: a binade a block from 2^-8 to 2^7, every eleventh block zero, one NaN
        let mut x: Vec<f32> = (0..m * k)
            .map(|i| {
                let block = i / 16;
                if block % 11 == 5 {
                    return 0.0;
                }
                let unit = (next() >> 40) as f32 / (1 << 24) as f32 - 0.5;
                unit * f32::from_bits(((block % 16) as u32 + 119) << 23)
            })
            .collect();
        x[3 * k + 77] = f32::NAN;
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xd = upload(&card, &x_bytes);
        let (codes, scales) = (
            card.alloc(m * k / 2).expect("codes"),
            card.alloc(m * k / 16).expect("scales"),
        );
        let quantise_on = |function: &Function, input_global: Option<f32>| -> (Vec<u8>, Vec<u8>) {
            let config = q::launch_config(k as u32, m as u32).expect("the quantiser's launch");
            let mut args = vec![
                Arg::Ptr(&xd),
                Arg::Ptr(&codes),
                Arg::Ptr(&scales),
                Arg::U32(k as u32),
                Arg::U32(m as u32),
            ];
            if let Some(value) = input_global {
                args.push(Arg::U32(value.to_bits()));
            }
            function
                .launch(
                    config.grid,
                    config.block,
                    config.dynamic_shared_bytes,
                    &args,
                    None,
                )
                .expect("the launch");
            card.synchronize().expect("the wait");
            let (mut c, mut s) = (vec![0_u8; m * k / 2], vec![0_u8; m * k / 16]);
            codes.read(&mut c).expect("read");
            scales.read(&mut s).expect("read");
            (c, s)
        };
        for input_global in [1.0_f32, 0.047_8, 0.351_190_48] {
            let got = quantise_on(&global, Some(input_global));
            let mut want = (vec![0_u8; m * k / 2], vec![0_u8; m * k / 16]);
            nvfp4::quantise(&x, input_global, &mut want.0, &mut want.1);
            assert!(
                got == want,
                "K {k}: the quantiser under {input_global} is not the definition's bytes"
            );
            if input_global == 1.0 {
                assert!(
                    quantise_on(&plain, None) == got,
                    "K {k}: the quantiser under 1.0 is not nvfp4_quantize_f32's bytes"
                );
            }
        }
        // the product over the activations quantised under a release's scale
        let input_global = 0.047_8_f32;
        let (x_codes, x_scales) = quantise_on(&global, Some(input_global));
        let w_codes: Vec<u8> = (0..n * k / 2).map(|_| (next() >> 33) as u8).collect();
        let w_scales: Vec<u8> = (0..n * k / 16).map(|_| 20 + (next() % 60) as u8).collect();
        let (wd, ws) = (
            upload(&card, &g::tile_major_repack(&w_codes, n, k)),
            upload(&card, &g::nvfp4_scale_tile_major_repack(&w_scales, n, k)),
        );
        let (xc, xs) = (upload(&card, &x_codes), upload(&card, &x_scales));
        let out = card.alloc(m * n * 4).expect("the output");
        let config =
            g::launch_config_tiled(k as u32, n as u32, m as u32).expect("the tiled launch");
        product
            .launch(
                config.grid,
                config.block,
                config.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&wd),
                    Arg::Ptr(&ws),
                    Arg::Ptr(&xc),
                    Arg::Ptr(&xs),
                    Arg::Ptr(&out),
                    Arg::U32(k as u32),
                    Arg::U32(n as u32),
                    Arg::U32(m as u32),
                    Arg::U32((weight_global * input_global).to_bits()),
                ],
                None,
            )
            .expect("the launch");
        card.synchronize().expect("the wait");
        let mut host = vec![0_u8; m * n * 4];
        out.read(&mut host).expect("read");
        // a weight row as ggml blocks: four scale bytes, then the 32 code bytes of their four groups
        let ggml_row = |column: usize| -> Vec<u8> {
            let (codes, scales) = (
                &w_codes[column * k / 2..(column + 1) * k / 2],
                &w_scales[column * k / 16..(column + 1) * k / 16],
            );
            scales
                .chunks_exact(4)
                .zip(codes.chunks_exact(32))
                .flat_map(|(s, c)| s.iter().chain(c).copied())
                .collect()
        };
        let mut checked = 0_usize;
        for row in 0..m {
            let (row_codes, row_scales) = (
                &x_codes[row * k / 2..(row + 1) * k / 2],
                &x_scales[row * k / 16..(row + 1) * k / 16],
            );
            for column in (row % 7..n).step_by(97) {
                let weights = ggml_row(column);
                let exact = nvfp4::product_reference(
                    &weights,
                    weight_global,
                    row_codes,
                    row_scales,
                    input_global,
                );
                let magnitude = nvfp4::product_magnitude(
                    &weights,
                    weight_global,
                    row_codes,
                    row_scales,
                    input_global,
                );
                let at = (row * n + column) * 4;
                let value = f64::from(f32::from_le_bytes(host[at..at + 4].try_into().unwrap()));
                if exact.is_nan() {
                    assert!(
                        value.is_nan(),
                        "K {k}: row {row} column {column} is {value}, not NaN"
                    );
                } else {
                    assert!(
                        (value - exact).abs() <= 1e-5 * magnitude + 1e-30,
                        "K {k}: row {row} column {column} is {value}, exact {exact}, magnitude {magnitude}"
                    );
                }
                checked += 1;
            }
        }
        eprintln!(
            "K {k} N {n}: the quantiser's bytes are the definition's; {checked} products within the bound"
        );
    }
}

/// **Diagnostic**: the NVFP4 feed-forward at verify widths over its two roads, at Gemma 4 31B's shape (5,376 into
/// 21,504, GeGLU) and Qwen 3.8's (5,120 into 17,408, SiLU): the 64-token tile's gate and up products, the activation
/// and its quantiser (`gemma4_geglu_f32` then `nvfp4_quantize_global_f32`, or `nvfp4_silu_quantize_f32`) and the down
/// product, against the fused pipelined kernel and the pipelined down product. Microseconds a layer, every layer's
/// weights read from memory.
#[test]
#[ignore = "opens card 0; a measurement"]
fn the_time_of_the_feed_forward_roads_at_verify_widths() {
    use tenta_backend_nvidia::emitter::kernels::gemma4_kernels as gk;
    use tenta_backend_nvidia::emitter::kernels::mxfp4_quantize as q;
    const COPIES: usize = 24;
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let t = Target::Sm121a;
    let (_a, tiled) = load(&card, g::nvfp4_w4a4_gemm_tiled(t));
    let (_b, pipelined) = load(&card, g::nvfp4_w4a4_gemm_pipelined(t, 128, 3, 2));
    let (_c, geglu) = load(&card, gk::gemma4_geglu_f32(t, gk::ActivationBlocks::F32));
    let (_d, quantiser) = load(&card, q::nvfp4_quantize_global_f32(t));
    let (_e, fused_geglu) = load(&card, g::nvfp4_w4a4_gemm_pipelined_geglu(t, 128, 3));
    let (_f, silu_quantiser) = load(&card, q::nvfp4_silu_quantize_f32(t));
    let (_h, fused_silu) = load(&card, g::nvfp4_w4a4_gemm_pipelined_silu(t, 128, 3));
    let mut state = 0x0bad_5eed_1234_5678_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let s2 = 0.012_3_f32.to_bits();
    let global = 0.037_1_f32.to_bits();
    let product = |f: &Function,
                   c: LaunchConfig,
                   w: &(DeviceBuffer, DeviceBuffer),
                   x: (&DeviceBuffer, &DeviceBuffer),
                   o: &DeviceBuffer,
                   (kk, nn, m): (u32, u32, u32)| {
        f.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&w.0),
                Arg::Ptr(&w.1),
                Arg::Ptr(x.0),
                Arg::Ptr(x.1),
                Arg::Ptr(o),
                Arg::U32(kk),
                Arg::U32(nn),
                Arg::U32(m),
                Arg::U32(s2),
            ],
            None,
        )
        .expect("a product");
    };
    for (model, k, n, gemma) in [
        ("gemma4", 5376_usize, 21_504_usize, true),
        ("qwen3.8", 5120, 17_408, false),
    ] {
        let mut bytes =
            |len: usize| -> Vec<u8> { (0..len).map(|_| (next() >> 33) as u8).collect() };
        let scales_of = |b: Vec<u8>| -> Vec<u8> { b.into_iter().map(|x| 40 + x % 24).collect() };
        // a layer's three matrices, copied so a run reads them from memory as the program does
        let layers: Vec<[(DeviceBuffer, DeviceBuffer); 3]> = (0..COPIES)
            .map(|_| {
                [(n, k), (n, k), (k, n)].map(|(rows, cols)| {
                    (
                        upload(
                            &card,
                            &g::tile_major_repack(&bytes(rows * cols / 2), rows, cols),
                        ),
                        upload(&card, &scales_of(bytes(rows * cols / 16))),
                    )
                })
            })
            .collect();
        let most = 128_usize;
        let (xd, xs) = (
            upload(&card, &bytes(most * k / 2)),
            upload(&card, &scales_of(bytes(most * k / 16))),
        );
        let gate_out = card.alloc(most * n * 4).expect("gate");
        let up_out = card.alloc(most * n * 4).expect("up");
        let (ad, asc) = (
            card.alloc(most * n / 2).expect("codes"),
            card.alloc(most * n / 16).expect("scales"),
        );
        let out = card.alloc(most * k * 4).expect("out");
        let (ku, nu) = (k as u32, n as u32);
        for m in [16_u32, 32, 40, 41, 48, 56, 64, 65, 96, 128] {
            let two = |l: &[(DeviceBuffer, DeviceBuffer); 3]| {
                let c = g::launch_config_tiled(ku, nu, m).expect("tiled");
                product(&tiled, c, &l[0], (&xd, &xs), &gate_out, (ku, nu, m));
                product(&tiled, c, &l[1], (&xd, &xs), &up_out, (ku, nu, m));
                let c = q::launch_config(nu, m).expect("quantise");
                if gemma {
                    let gc = gk::geglu_launch_config(nu, m, nu, nu).expect("geglu");
                    geglu
                        .launch(
                            gc.grid,
                            gc.block,
                            0,
                            &[
                                Arg::Ptr(&gate_out),
                                Arg::Ptr(&up_out),
                                Arg::Ptr(&gate_out),
                                Arg::Ptr(&gate_out),
                                Arg::U32(nu),
                                Arg::U32(nu),
                                Arg::U32(nu),
                                Arg::U32(m),
                            ],
                            None,
                        )
                        .expect("geglu");
                    quantiser
                        .launch(
                            c.grid,
                            c.block,
                            0,
                            &[
                                Arg::Ptr(&gate_out),
                                Arg::Ptr(&ad),
                                Arg::Ptr(&asc),
                                Arg::U32(nu),
                                Arg::U32(m),
                                Arg::U32(global),
                            ],
                            None,
                        )
                        .expect("quantise");
                } else {
                    silu_quantiser
                        .launch(
                            c.grid,
                            c.block,
                            0,
                            &[
                                Arg::Ptr(&gate_out),
                                Arg::Ptr(&up_out),
                                Arg::Ptr(&ad),
                                Arg::Ptr(&asc),
                                Arg::U32(nu),
                                Arg::U32(m),
                            ],
                            None,
                        )
                        .expect("quantise");
                }
                let c = g::launch_config_tiled(nu, ku, m).expect("down");
                product(&tiled, c, &l[2], (&ad, &asc), &out, (nu, ku, m));
            };
            let one = |l: &[(DeviceBuffer, DeviceBuffer); 3]| {
                let c = g::launch_config_nvfp4_pipelined_silu(ku, nu, m, 128, 3).expect("fused");
                let mut args = vec![
                    Arg::Ptr(&l[0].0),
                    Arg::Ptr(&l[0].1),
                    Arg::Ptr(&l[1].0),
                    Arg::Ptr(&l[1].1),
                    Arg::Ptr(&xd),
                    Arg::Ptr(&xs),
                    Arg::Ptr(&ad),
                    Arg::Ptr(&asc),
                    Arg::U32(ku),
                    Arg::U32(nu),
                    Arg::U32(m),
                    Arg::U32(s2),
                    Arg::U32(s2),
                ];
                if gemma {
                    args.push(Arg::U32(global));
                }
                let fused = if gemma { &fused_geglu } else { &fused_silu };
                fused
                    .launch(c.grid, c.block, c.dynamic_shared_bytes, &args, None)
                    .expect("fused");
                let c = g::launch_config_nvfp4_pipelined(nu, ku, m, 128, 3).expect("down");
                product(&pipelined, c, &l[2], (&ad, &asc), &out, (nu, ku, m));
            };
            let roads: [(&str, &dyn Fn(&[(DeviceBuffer, DeviceBuffer); 3])); 2] =
                [("two-kernel", &two), ("fused", &one)];
            for (name, road) in roads {
                for l in &layers[..2] {
                    road(l);
                }
                card.synchronize().expect("the wait");
                let runs = 5 * COPIES;
                let started = std::time::Instant::now();
                for i in 0..runs {
                    road(&layers[i % COPIES]);
                }
                card.synchronize().expect("the wait");
                let us = started.elapsed().as_secs_f64() * 1e6 / runs as f64;
                eprintln!("diagnostic: {model} feed-forward M {m}: {name:10} {us:7.1} us a layer");
            }
        }
    }
}
