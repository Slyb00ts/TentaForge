// =============================================================================
// File: fp8_gemm_identity.rs
// Description: The FP8 (E4M3) product's tiles, `fp8_gemm_tiled_stages` (64 tokens a block), `fp8_gemm_tiled_wide`
//              (128) and `fp8_gemm_tiled_wide_tma` (128, fed over a tensor map, 128 codes a stage), answer a row the same bytes at every row count where the engine's choice
//              or a launch's shape moves, and a row alone the bytes it has inside any pass, on the card's own
//              architecture. Hardware, run by hand.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test fp8_gemm_identity -- --ignored --nocapture
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::chunks_exact_to_as_chunks,
    clippy::type_complexity
)]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::q8_gemm;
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

/// The row counts where the choice between the tiles or a launch's shape moves: a 64-token block's and a
/// 128-token block's edges, the choice's bounds (384, 385, 512, 768, 769), tails of 64 and 65 rows past whole
/// 128-token tiles, the prompt's 462-row pass, and a whole pass.
const ROW_COUNTS: [usize; 28] = [
    1, 8, 9, 63, 64, 65, 127, 128, 129, 256, 383, 384, 385, 448, 449, 462, 511, 512, 513, 575, 576,
    577, 640, 767, 768, 769, 1023, 1024,
];

/// **Every FP8 tile answers a row the same bytes, at every row count and alone** (the 64-token tile and the 128-token
/// tile at both stage counts the engine chooses, `FP8_WIDE_STAGES`). At the release's FP8 shapes
/// (`K` 5,120 into 6,144 and into 1,024, 6,144 into 5,120, 17,408 into 5,120) and a small one whose columns are not
/// whole 128-row tiles, over codes with the E4M3 `NaN` (0x7f, 0xff), the saturated 448 (0x7e, 0xfe) and zeros, row
/// and token scales that are not powers of two with some zero: the 64-token tile's answer over 1,024 rows is the
/// reference; at each row count of [`ROW_COUNTS`] every tile answers the reference's first rows byte for byte; and
/// rows taken alone through each answer the bytes they have inside the pass.
///
/// **Mutation.** Read the second activation piece from the first piece's token row (drop the `threads / 4` offset in
/// `q8_tiled`): the wide tile differs from 65 rows.
#[test]
#[ignore = "opens card 0"]
fn both_fp8_tiles_answer_a_row_the_same_bytes() {
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    assert_eq!(
        card.info().compute_capability,
        (12, 1),
        "the wide tile is sm_121a's"
    );
    let t = Target::Sm121a;
    type Config = Box<dyn Fn(u32, u32, u32) -> Option<LaunchConfig>>;
    let kernels: Vec<(&str, (Arc<LoadedModule>, Function), Config)> = vec![
        (
            "64-token tile",
            load(
                &card,
                q8_gemm::fp8_gemm_tiled_stages(t, q8_gemm::FP8_TILED_STAGES),
            ),
            Box::new(|k, n, m| {
                q8_gemm::fp8_tiled_stages_launch_config(k, n, m, q8_gemm::FP8_TILED_STAGES)
            }),
        ),
        (
            "128-token tile, three stages",
            load(&card, q8_gemm::fp8_gemm_tiled_wide(t, 3)),
            Box::new(|k, n, m| q8_gemm::fp8_wide_launch_config(k, n, m, 3)),
        ),
        (
            "128-token tile, two stages",
            load(&card, q8_gemm::fp8_gemm_tiled_wide(t, 2)),
            Box::new(|k, n, m| q8_gemm::fp8_wide_launch_config(k, n, m, 2)),
        ),
    ];
    // the tensor-map tile reads its activation codes over a map of them (`Buffers::f8c_maps`' encoding)
    let mapped = load(&card, q8_gemm::fp8_gemm_tiled_wide_tma(t, 3));
    let map_of = |codes: &DeviceBuffer, k: usize, rows: usize| -> DeviceBuffer {
        let codes = codes.view(0, k * rows).expect("the codes");
        let map = card
            .encode_tensor_map_2d(&codes, k as u64, rows as u64, k as u64, 128, 128, 3)
            .expect("the activation map");
        upload(&card, &map)
    };
    let mut state = 0x853c_49e6_748f_ea9b_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let most = *ROW_COUNTS.last().expect("a row count");
    let mut compared = 0_usize;
    for (k, n) in [
        (5120_usize, 6144_usize),
        (5120, 1024),
        (6144, 5120),
        (17_408, 5120),
        (1024, 208),
    ] {
        // rows of `k` codes: the `NaN` codes in one row of 13, the saturated codes and runs of zeros in every row
        let mut codes = |len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| match ((i / k) % 13, i % k % 1009) {
                    (4, 0) => 0x7f,
                    (4, 1) => 0xff,
                    (_, 2 | 3) => 0x7e,
                    (_, 4) => 0xfe,
                    (_, 5..=40) => 0,
                    _ => (next() >> 33) as u8 & 0xbf,
                })
                .collect()
        };
        let (w, x) = (codes(n * k), codes(most * k));
        let scales = |len: usize, base: f32| -> Vec<u8> {
            (0..len)
                .flat_map(|i| {
                    let value = if i % 97 == 13 {
                        0.0
                    } else {
                        base * (1.0 + i as f32 * 0.0007)
                    };
                    value.to_le_bytes()
                })
                .collect()
        };
        let wd = upload(&card, &q8_gemm::q8_tile_major_repack(&w, n, k));
        let ws = upload(&card, &scales(n, 0.0123));
        let (xd, xs) = (upload(&card, &x), upload(&card, &scales(most, 0.37)));
        let out = card.alloc(most * n * 4).expect("out");
        let run = |function: &Function,
                   config: &LaunchConfig,
                   operands: (&DeviceBuffer, &DeviceBuffer),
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
                        Arg::Ptr(operands.0),
                        Arg::Ptr(operands.1),
                        Arg::Ptr(&out),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(m as u32),
                    ],
                    None,
                )
                .expect("launch");
            card.synchronize().expect("wait");
            let mut host = vec![0_u8; m * n * 4];
            out.read(&mut host).expect("read");
            host
        };
        let plain = &kernels[0];
        let reference = run(
            &plain.1.1,
            &plain.2(k as u32, n as u32, most as u32).expect("the plain launch"),
            (&xd, &xs),
            most,
        );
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
            values().any(|v| v == 0.0),
            "K {k} N {n}: no zero scale reached an output"
        );
        assert!(
            values().filter(|v| v.is_finite() && *v != 0.0).count() > most * n / 2,
            "K {k} N {n}: the outputs are not numbers"
        );
        for m in ROW_COUNTS {
            for (name, (_, function), config) in &kernels {
                let config = config(k as u32, n as u32, m as u32).expect("a launch");
                let got = run(function, &config, (&xd, &xs), m);
                let differing = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
                assert_eq!(
                    differing, 0,
                    "K {k} N {n}: the {name} over {m} rows differs from the reference's rows in {differing} bytes"
                );
                compared += 1;
            }
            let config = q8_gemm::fp8_wide_tma_launch_config(k as u32, n as u32, m as u32, 3)
                .expect("the tensor-map launch");
            let got = run(&mapped.1, &config, (&map_of(&xd, k, most), &xs), m);
            let differing = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
            assert_eq!(
                differing, 0,
                "K {k} N {n}: the tensor-map tile over {m} rows differs from the reference's rows in {differing} bytes"
            );
            compared += 1;
        }
        for row in [0_usize, 1, 63, 64, 127, 461, 1023] {
            let alone = (
                upload(&card, &x[row * k..(row + 1) * k]),
                upload(&card, &scales(most, 0.37)[row * 4..(row + 1) * 4]),
            );
            for (name, (_, function), config) in &kernels {
                let config = config(k as u32, n as u32, 1).expect("a launch");
                let got = run(function, &config, (&alone.0, &alone.1), 1);
                assert!(
                    got == reference[row * n * 4..(row + 1) * n * 4],
                    "K {k} N {n}: row {row} alone through the {name} is not the row inside the pass"
                );
                compared += 1;
            }
            let config = q8_gemm::fp8_wide_tma_launch_config(k as u32, n as u32, 1, 3)
                .expect("the tensor-map launch");
            let got = run(&mapped.1, &config, (&map_of(&alone.0, k, 1), &alone.1), 1);
            assert!(
                got == reference[row * n * 4..(row + 1) * n * 4],
                "K {k} N {n}: row {row} alone through the tensor-map tile is not the row inside the pass"
            );
            compared += 1;
        }
        eprintln!("K {k} N {n}: every tile equal at every row count and alone");
    }
    eprintln!("{compared} passes compared");
}

/// **A tensor map written again into the same bytes is read as written** (the review of `4308833c7`, its High: the
/// producer acquires the map through the tensor-map proxy at system scope): one 128-byte map allocation is overwritten
/// 24 times, in turn with maps over three activation buffers of different codes, and after each write the map tile
/// answers, byte for byte, what the wide tile answers over the buffer that map names (`K` 5,120 into 1,024, 256 rows).
///
/// **Mutation.** Point a write at the buffer before (a stale map): the answer after it is that buffer's.
#[test]
#[ignore = "opens card 0"]
fn a_map_written_again_in_place_is_read_as_written() {
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    assert_eq!(
        card.info().compute_capability,
        (12, 1),
        "the map tile is sm_121a's"
    );
    let t = Target::Sm121a;
    let (_wide_module, wide) = load(&card, q8_gemm::fp8_gemm_tiled_wide(t, 3));
    let (_map_module, mapped) = load(&card, q8_gemm::fp8_gemm_tiled_wide_tma(t, 3));
    let (k, n, m) = (5120_usize, 1024_usize, 256_usize);
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut codes = |len: usize| -> Vec<u8> {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 33) as u8 & 0xbf
            })
            .collect()
    };
    let scales = |len: usize, base: f32| -> Vec<u8> {
        (0..len)
            .flat_map(|i| (base * (1.0 + i as f32 * 0.0007)).to_le_bytes())
            .collect()
    };
    let wd = upload(&card, &q8_gemm::q8_tile_major_repack(&codes(n * k), n, k));
    let ws = upload(&card, &scales(n, 0.0123));
    let xs = upload(&card, &scales(m, 0.37));
    let inputs: Vec<DeviceBuffer> = (0..3).map(|_| upload(&card, &codes(m * k))).collect();
    let out = card.alloc(m * n * 4).expect("out");
    let run = |function: &Function, config: &LaunchConfig, x: &DeviceBuffer| -> Vec<u8> {
        out.fill(0xee).expect("fill");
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
                    Arg::U32(m as u32),
                ],
                None,
            )
            .expect("launch");
        card.synchronize().expect("wait");
        let mut host = vec![0_u8; m * n * 4];
        out.read(&mut host).expect("read");
        host
    };
    let wide_config =
        q8_gemm::fp8_wide_launch_config(k as u32, n as u32, m as u32, 3).expect("the wide launch");
    let answers: Vec<Vec<u8>> = inputs.iter().map(|x| run(&wide, &wide_config, x)).collect();
    assert!(
        answers[0] != answers[1] && answers[1] != answers[2] && answers[0] != answers[2],
        "the inputs do not tell their answers apart"
    );
    let map_config = q8_gemm::fp8_wide_tma_launch_config(k as u32, n as u32, m as u32, 3)
        .expect("the map launch");
    let held = card
        .alloc(q8_gemm::FP8_TENSOR_MAP_BYTES)
        .expect("the map's bytes");
    for round in 0..24 {
        let which = round % 3;
        let codes = inputs[which].view(0, k * m).expect("the codes");
        let map = card
            .encode_tensor_map_2d(&codes, k as u64, m as u64, k as u64, 128, 128, 3)
            .expect("the map");
        assert_eq!(map.len(), q8_gemm::FP8_TENSOR_MAP_BYTES);
        held.write(&map).expect("the map written in place");
        assert!(
            run(&mapped, &map_config, &held) == answers[which],
            "round {round}: the map over input {which} answered another input"
        );
    }
}
