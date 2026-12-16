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
            "decode x12",
            load(&card, g::mxfp4_w4a4_gemm_tile_major(t, 12)),
            Box::new(move |k, n, m| {
                (k / 64)
                    .is_multiple_of(12)
                    .then(|| ok(g::launch_config(k, n, m)))?
            }),
        ),
        (
            "decode x16",
            load(&card, g::mxfp4_w4a4_gemm_tile_major(t, 16)),
            Box::new(move |k, n, m| {
                (k / 64)
                    .is_multiple_of(16)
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

/// **The fused MXFP4 feed-forward products answer the bytes of the two products followed by their quantiser**: the SiLU's
/// (`mxfp4_w4a4_gemm_pipelined_silu` against `mxfp4_silu_quantize_f32`) and Gemma 4's GeGLU
/// (`mxfp4_w4a4_gemm_pipelined_geglu` against `gemma4_geglu_mx_f32`), in both fused shapes, at row counts across the
/// engine's choice (from 129 rows a pass takes the fused kernel, below it the products and the quantiser) and the tiles'
/// tails, over a contraction and a width of the 31B's and a small pair. One gate row carries a NaN block, so its column
/// is NaN for every token and its blocks are the non-finite block on both roads.
///
/// **Mutation.** Drop the GeGLU epilogue's `mul.rn` by `up`: the codes differ at the first row count.
#[test]
#[ignore = "opens card 0"]
fn the_fused_feed_forwards_equal_the_two_products_and_their_quantiser() {
    use tenta_backend_nvidia::emitter::kernels::{
        gemma4_kernels::{ActivationBlocks, geglu_launch_config, gemma4_geglu_f32},
        mxfp4_quantize as q,
    };
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let t = Target::Sm121a;
    let (_a, product) = load(&card, g::mxfp4_w4a4_gemm_pipelined(t, 128, 3, 2, 2));
    let (_b, silu) = load(&card, q::mxfp4_silu_quantize_f32(t));
    let (_c, geglu) = load(&card, gemma4_geglu_f32(t, ActivationBlocks::Mxfp4));
    let mut state = 0xbb67_ae85_84ca_a73b_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut compared = 0_usize;
    for (k, n) in [(5376_usize, 21_504_usize), (1024, 320)] {
        let most = 1024_usize;
        let mut bytes = |len: usize, base: u8, spread: u64| -> Vec<u8> {
            (0..len).map(|_| base + (next() % spread) as u8).collect()
        };
        let (gate_codes, up_codes, x_codes) = (
            bytes(n * k / 2, 0, 256),
            bytes(n * k / 2, 0, 256),
            bytes(most * k / 2, 0, 256),
        );
        let mut gate_scales = bytes(n * k / 32, 112, 16);
        // row 37's first block is NaN: its column is NaN for every token
        gate_scales[37 * k / 32] = 0xff;
        let (up_scales, x_scales) = (bytes(n * k / 32, 112, 16), bytes(most * k / 32, 112, 16));
        let gd = upload(&card, &g::tile_major_repack(&gate_codes, n, k));
        let ud = upload(&card, &g::tile_major_repack(&up_codes, n, k));
        let (gs, us) = (upload(&card, &gate_scales), upload(&card, &up_scales));
        let (xd, xs) = (upload(&card, &x_codes), upload(&card, &x_scales));
        let gate_out = card.alloc(most * n * 4).expect("the gate rows");
        let up_out = card.alloc(most * n * 4).expect("the up rows");
        let buffers = || {
            (
                card.alloc(most * n / 2).expect("codes"),
                card.alloc(most * n / 32).expect("scales"),
            )
        };
        let (want_codes, want_scales) = buffers();
        let (got_codes, got_scales) = buffers();
        let read = |buffer: &DeviceBuffer, len: usize| {
            let mut host = vec![0_u8; len];
            buffer.read(&mut host).expect("read");
            host
        };
        for gelu in [false, true] {
            for (tokens, stages, ksteps) in [(128_u32, 3_u32, 2_u32), (64, 3, 4)] {
                let build = if gelu {
                    g::mxfp4_w4a4_gemm_pipelined_geglu
                } else {
                    g::mxfp4_w4a4_gemm_pipelined_silu
                };
                let (_d, fused) = load(&card, build(t, tokens, stages, ksteps));
                for m in [1_usize, 63, 128, 129, 200, 256, 321, 1023, 1024] {
                    let (ku, nu, mu) = (k as u32, n as u32, m as u32);
                    for buffer in [&want_codes, &want_scales, &got_codes, &got_scales] {
                        buffer.fill(0xee).expect("fill");
                    }
                    let config = g::launch_config_pipelined(ku, nu, mu, 128, 3, 2)
                        .expect("the product's launch");
                    for (data, scale, out) in [(&gd, &gs, &gate_out), (&ud, &us, &up_out)] {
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
                                    Arg::U32(ku),
                                    Arg::U32(nu),
                                    Arg::U32(mu),
                                ],
                                None,
                            )
                            .expect("a product");
                    }
                    if gelu {
                        let c = geglu_launch_config(nu, mu, nu, nu).expect("the GeGLU's launch");
                        geglu
                            .launch(
                                c.grid,
                                c.block,
                                0,
                                &[
                                    Arg::Ptr(&gate_out),
                                    Arg::Ptr(&up_out),
                                    Arg::Ptr(&want_codes),
                                    Arg::Ptr(&want_scales),
                                    Arg::U32(nu),
                                    Arg::U32(nu),
                                    Arg::U32(nu),
                                    Arg::U32(mu),
                                ],
                                None,
                            )
                            .expect("the GeGLU");
                    } else {
                        let c = q::launch_config(nu, mu).expect("the quantiser's launch");
                        silu.launch(
                            c.grid,
                            c.block,
                            0,
                            &[
                                Arg::Ptr(&gate_out),
                                Arg::Ptr(&up_out),
                                Arg::Ptr(&want_codes),
                                Arg::Ptr(&want_scales),
                                Arg::U32(nu),
                                Arg::U32(mu),
                            ],
                            None,
                        )
                        .expect("the quantiser");
                    }
                    let c = g::launch_config_pipelined_silu(ku, nu, mu, tokens, stages, ksteps)
                        .expect("the fused launch");
                    fused
                        .launch(
                            c.grid,
                            c.block,
                            c.dynamic_shared_bytes,
                            &[
                                Arg::Ptr(&gd),
                                Arg::Ptr(&gs),
                                Arg::Ptr(&ud),
                                Arg::Ptr(&us),
                                Arg::Ptr(&xd),
                                Arg::Ptr(&xs),
                                Arg::Ptr(&got_codes),
                                Arg::Ptr(&got_scales),
                                Arg::U32(ku),
                                Arg::U32(nu),
                                Arg::U32(mu),
                            ],
                            None,
                        )
                        .expect("the fused kernel");
                    card.synchronize().expect("the wait");
                    let (wc, ws) = (read(&want_codes, m * n / 2), read(&want_scales, m * n / 32));
                    let (gc, gsb) = (read(&got_codes, m * n / 2), read(&got_scales, m * n / 32));
                    let what = format!(
                        "{} {tokens}:{stages}:{ksteps} K {k} N {n} M {m}",
                        if gelu { "geglu" } else { "silu" }
                    );
                    assert!(ws.contains(&0xff), "{what}: no NaN block");
                    assert_eq!(wc, gc, "{what}: the codes differ");
                    assert_eq!(ws, gsb, "{what}: the scales differ");
                    compared += wc.len() + ws.len();
                }
            }
        }
    }
    println!("{compared} bytes compared");
}
