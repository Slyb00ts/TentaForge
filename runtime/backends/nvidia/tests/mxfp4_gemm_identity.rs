// =============================================================================
// File: mxfp4_gemm_identity.rs
// Description: Every MXFP4 W4A4 product kernel a pass may take (`engine::block_scaled_kernel`'s: the tile-major decode
//              products, the tiled, deep, wide and 256-element tiles, the software-pipelined tiles) answers a row the same bytes at every row count where the
//              engine's choice or a launch's shape moves, and a row alone the bytes it has inside any pass, on the
//              card's own architecture. Hardware, run by hand.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test mxfp4_gemm_identity -- --ignored --nocapture --test-threads=1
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
/// last (8) and the tile's first (9), a 64-token block's and a 128-token block's edges, the first pipelined pass
/// (256), tails of 1, 64, 65 and 127 tokens past whole 128-token tiles, the prompt's 462-row pass, a long
/// contraction's first pipelined pass (512), the tail of 64 rows from which a pass past 512 is pipelined (575, 576),
/// and a whole pass (1,024).
const ROW_COUNTS: [usize; 21] = [
    1, 8, 9, 128, 129, 255, 256, 257, 320, 321, 383, 384, 462, 511, 512, 513, 575, 576, 577, 1023,
    1024,
];

/// **Every MXFP4 product kernel answers a row the same bytes, at every row count and alone** (the owner's rule for a
/// kernel chosen by a pass's row count: Qwen 3.8's and Gemma 4's MXFP4 matrices take one by
/// `engine::block_scaled_kernel`). For Gemma 4 31B's contractions (its hidden width 5,376 into the feed-forward's 21,504
/// rows and back, its full layers' 16,384 query columns into the hidden width) and a small shape whose columns are not
/// whole 128-row tiles, over weights and activations with random codes, saturated codes, a zero scale byte and the E8M0
/// `NaN` byte: the tiled kernel's answer over 1,024 rows is the reference; at each row count of [`ROW_COUNTS`] every
/// kernel that takes the shape answers the reference's first rows byte for byte; and rows taken alone (one-row passes
/// over a copy of the row) answer the bytes they have inside the pass.
///
/// **Mutation.** Swap the two 32-element blocks' scale bytes of a k-step in any one kernel: it differs from the
/// reference at every row count.
#[test]
#[ignore = "opens card 0"]
fn every_mxfp4_product_kernel_answers_a_row_the_same_bytes() {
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
            load(&card, g::mxfp4_w4a4_gemm_tile_major(t, 1)),
            Box::new(move |k, n, m| ok(g::launch_config(k, n, m))),
        ),
        (
            "decode x4",
            load(&card, g::mxfp4_w4a4_gemm_tile_major(t, 4)),
            Box::new(move |k, n, m| {
                (k / 64)
                    .is_multiple_of(4)
                    .then(|| ok(g::launch_config(k, n, m)))?
            }),
        ),
        (
            "tiled",
            load(&card, g::mxfp4_w4a4_gemm_tiled(t)),
            Box::new(move |k, n, m| ok(g::launch_config_tiled(k, n, m))),
        ),
        (
            "deep",
            load(&card, g::mxfp4_w4a4_gemm_tiled_deep(t)),
            Box::new(move |k, n, m| ok(g::launch_config_tiled_deep(k, n, m, false))),
        ),
        (
            "wide",
            load(&card, g::mxfp4_w4a4_gemm_tiled_wide(t)),
            Box::new(move |k, n, m| ok(g::launch_config_tiled_wide(k, n, m, false))),
        ),
        (
            "k256",
            load(&card, g::mxfp4_w4a4_gemm_tiled_k256(t)),
            Box::new(move |k, n, m| ok(g::launch_config_tiled_k256(k, n, m))),
        ),
        (
            "pipelined 128:3:2:2",
            load(&card, g::mxfp4_w4a4_gemm_pipelined(t, 128, 3, 2, 2)),
            Box::new(move |k, n, m| ok(g::launch_config_pipelined(k, n, m, 128, 3, 2))),
        ),
        (
            "pipelined 128:3:2:1",
            load(&card, g::mxfp4_w4a4_gemm_pipelined(t, 128, 3, 2, 1)),
            Box::new(move |k, n, m| ok(g::launch_config_pipelined(k, n, m, 128, 3, 2))),
        ),
        (
            "pipelined 64:3:4:2",
            load(&card, g::mxfp4_w4a4_gemm_pipelined(t, 64, 3, 4, 2)),
            Box::new(move |k, n, m| ok(g::launch_config_pipelined(k, n, m, 64, 3, 4))),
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
    let mut compared = 0_usize;
    for (k, n) in [
        (5376_usize, 21_504_usize),
        (21_504, 5376),
        (16_384, 5376),
        (1024, 208),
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
        // scale bytes: E8M0 of a plausible range (2^-8 to 2^7); every ninth row holds a zero scale byte (2^-127) and
        // every thirteenth the `NaN` byte 0xff
        let mut scales = |rows: usize| -> Vec<u8> {
            let a_row = k / 32;
            (0..rows * a_row)
                .map(|i| match ((i / a_row) % 9, (i / a_row) % 13, i % a_row) {
                    (3, _, 5) => 0,
                    (_, 4, 7) => 0xff,
                    _ => 119 + (next() % 16) as u8,
                })
                .collect()
        };
        let w_scales = scales(n);
        let x_scales = scales(most);
        let wd = upload(&card, &g::tile_major_repack(&w_codes, n, k));
        let ws = upload(&card, &w_scales);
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
                    ],
                    None,
                )
                .expect("the launch");
            card.synchronize().expect("the wait");
            let mut host = vec![0_u8; m * n * 4];
            out.read(&mut host).expect("read");
            host
        };
        let tiled = &kernels[2];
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
                upload(&card, &x_scales[row * k / 32..(row + 1) * k / 32]),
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
