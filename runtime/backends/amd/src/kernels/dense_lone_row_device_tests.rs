// =============================================================================
// File: dense_lone_row_device_tests.rs
// Description: The dense engine's lone decode row read flat: SiluHalfFlat or HalfFlat and the Q4_K/Q6_K single-token products answer every bit the tiled conversion and the tile-column products answer, over Bielik 7B's down and output shapes; and the Q6_K tile-column form answering the sixteen-token tile's column zero at the heads' widths, on card 1.
// Example: cargo test -p tenta-backend-amd --release --lib dense_lone_row -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What the dense engine's lone decode row relies on.** A pass of one row converted its gated
//! activation and its attention output into the sixteen-token half tile (`SiluHalf`, `PrefillHalf`) and
//! read token zero of it (`Q4GemmF16T1c`, `Q6GemmF16T1c`). It now writes the one row flat
//! (`SiluHalfFlat`, `HalfFlat`: the same per-element instructions) and reads it with the flat
//! single-token products (`Q4GemmF16T1`, `Q6GemmF16T1`: the tile-column programs' arithmetic, read from
//! a row instead of a tile's column). Card 1 only (`discovery::Device::Second`).

use super::dense_interleave_device_tests::{activation_tile, plane, plane_bytes, upload};
use super::program::{Dispatch, Program};
use super::qwen::{
    DispatchRunner, RESIDENT_ROW_GROUP, gemm_arguments, half_arguments, silu_half_arguments,
    sliced_workgroups,
};
use super::resident::{Kind, Plane};
use crate::submit::NativeContext;

fn card() -> DispatchRunner {
    let context = NativeContext::open(crate::discovery::Device::Second).expect("card 1");
    DispatchRunner::open_unprobed_on(context).expect("the card opens")
}

/// A value in about `[-6, 6]`, every few a large one, so the logistic meets both of its tails.
fn value(seed: u64, index: usize) -> f32 {
    let mut x = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(index as u64);
    x ^= x >> 29;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 32;
    let base = ((x % 12_001) as f32 - 6_000.0) / 1_000.0;
    if x.is_multiple_of(97) {
        base * 7.0
    } else {
        base
    }
}

fn floats(count: usize, seed: u64) -> Vec<u8> {
    (0..count)
        .flat_map(|index| value(seed, index).to_le_bytes())
        .collect()
}

/// One row's product over `plane`, read from the tile's column zero or from a flat row.
pub(super) fn single(
    plane: Plane,
    weights: u64,
    output: u64,
    activation: u64,
    flat: bool,
) -> Dispatch {
    Dispatch {
        program: match (plane.kind, flat) {
            (Kind::Q4, false) => Program::Q4GemmF16T1c,
            (Kind::Q6, false) => Program::Q6GemmF16T1c,
            (Kind::Q4, true) => Program::Q4GemmF16T1,
            (Kind::Q6, true) => Program::Q6GemmF16T1,
            _ => unreachable!("a Q4_K or Q6_K plane"),
        },
        workgroups: (plane.rows / RESIDENT_ROW_GROUP) as u32,
        barrier: true,
        arguments: gemm_arguments(
            output,
            weights,
            activation,
            plane.rows,
            plane.columns,
            1,
            0,
            false,
            plane.group_shift,
        ),
    }
}

/// The conversion of one row into the products' half form: the gated activation of `gate` and `up`
/// (`up` is `None` for the attention output's plain conversion), tiled over sixteen columns or flat.
fn convert(width: usize, output: u64, input: u64, up: Option<u64>, flat: bool) -> Dispatch {
    match (up, flat) {
        (Some(up), false) => Dispatch {
            program: Program::SiluHalf,
            workgroups: sliced_workgroups(width, 16),
            barrier: true,
            arguments: silu_half_arguments(output, input, up, width),
        },
        (Some(up), true) => Dispatch {
            program: Program::SiluHalfFlat,
            workgroups: width.div_ceil(2_048) as u32,
            barrier: true,
            arguments: silu_half_arguments(output, input, up, width),
        },
        (None, false) => Dispatch {
            program: Program::PrefillHalf,
            workgroups: sliced_workgroups(width, 16),
            barrier: true,
            arguments: half_arguments(output, input, width),
        },
        (None, true) => Dispatch {
            program: Program::HalfFlat,
            workgroups: width.div_ceil(2_048) as u32,
            barrier: true,
            arguments: half_arguments(output, input, width),
        },
    }
}

/// **A lone row read flat answers the tile column's bits** over Bielik 7B's down (`Q4_K` and `Q6_K`,
/// behind the gated activation), the 11B's wider down, and an output (`Q4_K` and `Q6_K`, behind the attention
/// output's conversion), at both
/// group shifts the products read (row-major, as Bielik's planes lie, and interleaved): the tiled
/// conversion over a pass of sixteen whose column zero is the row, then the tile-column product,
/// against the flat conversion of the row, then the flat product. 0 of 4,096 results differ a shape.
///
/// **Mutation caught.** The flat row read by the tile-column product (the conversion's layout and
/// the product's disagreeing) moves every result.
#[test]
#[ignore = "opens /dev/kfd on card 1"]
fn a_lone_row_read_flat_answers_the_tile_columns_bits() {
    let mut runner = card();
    let shapes: [(&str, Kind, usize, usize, bool); 5] = [
        ("down", Kind::Q4, 4_096, 11_264, true),
        ("down q6", Kind::Q6, 4_096, 11_264, true),
        // Bielik 11B's down, whose gated activation takes seven flat workgroups
        ("down 11b", Kind::Q4, 4_096, 14_336, true),
        ("output", Kind::Q4, 4_096, 4_096, false),
        ("output q6", Kind::Q6, 4_096, 4_096, false),
    ];
    for (shape, (name, kind, rows, columns, gated)) in shapes.into_iter().enumerate() {
        let bytes = plane_bytes(kind, rows, columns, 0x51_0000 + shape as u64);
        // sixteen rows of the gate and up, so the tiled conversion's other columns hold numbers too
        let gate = upload(&runner, &floats(16 * columns, 0x61 + shape as u64));
        let up = upload(&runner, &floats(16 * columns, 0x71 + shape as u64));
        let tile = activation_tile(&mut runner, columns, 16, 0x81);
        // a tile's bytes, so the mutation's tile-column product reads inside it
        let row = runner
            .allocate_device((16 * columns * 2) as u64)
            .expect("a buffer");
        for shift in [0_u32, 5] {
            let plane = plane(kind, rows, columns, shift);
            let laid = if shift == 0 {
                bytes.clone()
            } else {
                super::dense_interleave_device_tests::interleave(kind, rows, columns, &bytes)
            };
            let weights = upload(&runner, &laid);
            let mut answers = Vec::new();
            for flat in [false, true] {
                let output = runner
                    .allocate_device((16 * rows * 4) as u64)
                    .expect("a buffer");
                let target = if flat { row.va() } else { tile.va() };
                let up = gated.then(|| up.va());
                runner
                    .submit(&[
                        convert(columns, target, gate.va(), up, flat),
                        single(plane, weights.va(), output.va(), target, flat),
                    ])
                    .expect("the pass runs");
                answers.push(output.read_f32(0, rows).expect("read"));
            }
            let differing = answers[0]
                .iter()
                .zip(&answers[1])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let finite = answers[1].iter().all(|value| value.is_finite());
            // the mutation: the flat row handed to the tile-column product
            let output = runner
                .allocate_device((16 * rows * 4) as u64)
                .expect("a buffer");
            runner
                .submit(&[single(plane, weights.va(), output.va(), row.va(), false)])
                .expect("the pass runs");
            let crossed = output.read_f32(0, rows).expect("read");
            let mutated = crossed
                .iter()
                .zip(&answers[0])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "dense_lone_row shape=\"{name}\" shift={shift} differing={differing} finite={finite} \
                 mutation_differing={mutated}"
            );
            assert!(finite, "{name}: every result finite");
            assert_eq!(differing, 0, "{name} at shift {shift}");
            assert!(mutated > rows / 2, "{name}: the mutation is caught");
        }
    }
}

/// **The `Q6_K` tile-column form answers the sixteen-token tile's column zero** (`Q6GemmF16T1c` walks a step
/// ahead since 2026-12-06): over 4,096 rows at 256 and 512 columns (one and two steps: the walk's first step is its
/// last, or its two sets each run once), Gemma 4 12B's head width (3,840 columns, fifteen steps, so the walk ends on an
/// odd step), Bielik's 4,096 (sixteen) and the 31B's 5,376 (twenty-one), row-major and at a group shift of five,
/// the one-row form over a sixteen-token tile against `Q6GemmF16T16`'s column zero over the same tile (the tile's
/// program is not changed). 0 of 4,096 results differ a shape, and the flat form over the same row's bytes agrees.
#[test]
#[ignore = "opens /dev/kfd on card 1"]
fn a_q6_tile_column_answers_the_sixteen_token_tiles_column_zero() {
    let mut runner = card();
    for (shape, columns) in [256_usize, 512, 3_840, 4_096, 5_376]
        .into_iter()
        .enumerate()
    {
        let rows = 4_096;
        let bytes = plane_bytes(Kind::Q6, rows, columns, 0x54_0000 + shape as u64);
        // sixteen rows of activations: the tile's column zero and the flat row are the first
        let source = upload(&runner, &floats(16 * columns, 0x95 + shape as u64));
        let tile = runner
            .allocate_device((16 * columns * 2) as u64)
            .expect("a buffer");
        let row = runner
            .allocate_device((16 * columns * 2) as u64)
            .expect("a buffer");
        runner
            .submit(&[
                convert(columns, tile.va(), source.va(), None, false),
                convert(columns, row.va(), source.va(), None, true),
            ])
            .expect("the activations are written");
        for shift in [0_u32, 5] {
            let plane = plane(Kind::Q6, rows, columns, shift);
            let laid = if shift == 0 {
                bytes.clone()
            } else {
                super::dense_interleave_device_tests::interleave(Kind::Q6, rows, columns, &bytes)
            };
            let weights = upload(&runner, &laid);
            let outputs: Vec<_> = (0..3)
                .map(|_| {
                    runner
                        .allocate_device((16 * rows * 4) as u64)
                        .expect("a buffer")
                })
                .collect();
            runner
                .submit(&[
                    super::dense_interleave_device_tests::product(
                        plane,
                        weights.va(),
                        outputs[0].va(),
                        tile.va(),
                        16,
                    ),
                    single(plane, weights.va(), outputs[1].va(), tile.va(), false),
                    single(plane, weights.va(), outputs[2].va(), row.va(), true),
                ])
                .expect("the passes run");
            let answers: Vec<Vec<f32>> = outputs
                .iter()
                .map(|output| output.read_f32(0, rows).expect("read"))
                .collect();
            let differ = |at: usize| {
                answers[0]
                    .iter()
                    .zip(&answers[at])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            };
            let finite = answers[0].iter().all(|value| value.is_finite());
            let (column, flat) = (differ(1), differ(2));
            println!(
                "q6_tile_column columns={columns} shift={shift} column_differing={column} \
                 flat_differing={flat} finite={finite}"
            );
            assert!(finite, "{columns} columns: every result finite");
            assert_eq!(
                column, 0,
                "the tile column at {columns} columns, shift {shift}"
            );
            assert_eq!(flat, 0, "the flat row at {columns} columns, shift {shift}");
        }
    }
}

/// **The tied `Q6_K` heads' one-row read, the tile-column form against the flat form and the sixteen-token tile** (a
/// diagnostic, never a gate): Bielik 7B's head (32,000 x 4,096, row-major as served and
/// interleaved) and Gemma 4 31B's (262,144 x 5,376, row-major and interleaved at a group shift of five, as the engine
/// lays it), each plane past the card's last-level cache, eight products a submission, best of five; microseconds a
/// product and the plane's gigabytes a second.
#[test]
#[ignore = "opens /dev/kfd on card 1; a diagnostic"]
fn q6_heads_one_row_read_rates() {
    const PASSES: usize = 8;
    let mut runner = card();
    for (name, rows, columns, shift) in [
        ("bielik head", 32_000_usize, 4_096_usize, 0_u32),
        ("bielik head interleaved", 32_000, 4_096, 5),
        ("gemma4 31b head", 262_144, 5_376, 0),
        ("gemma4 31b head interleaved", 262_144, 5_376, 5),
    ] {
        let row_major = plane_bytes(Kind::Q6, rows, columns, 0x55_0000);
        let bytes = if shift == 0 {
            row_major
        } else {
            super::dense_interleave_device_tests::interleave(Kind::Q6, rows, columns, &row_major)
        };
        let weights = upload(&runner, &bytes);
        let tile = activation_tile(&mut runner, columns, 16, 0x96);
        let output = runner
            .allocate_device((16 * rows * 4) as u64)
            .expect("a buffer");
        let plane = plane(Kind::Q6, rows, columns, shift);
        let mut time = |passes: &[Dispatch]| -> f64 {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let took = runner.submit(passes).expect("the passes run");
                best = best.min(took.as_secs_f64() / PASSES as f64);
            }
            best
        };
        let column: Vec<Dispatch> = (0..PASSES)
            .map(|_| single(plane, weights.va(), output.va(), tile.va(), false))
            .collect();
        let flat: Vec<Dispatch> = (0..PASSES)
            .map(|_| single(plane, weights.va(), output.va(), tile.va(), true))
            .collect();
        let tiled: Vec<Dispatch> = (0..PASSES)
            .map(|_| {
                super::dense_interleave_device_tests::product(
                    plane,
                    weights.va(),
                    output.va(),
                    tile.va(),
                    16,
                )
            })
            .collect();
        let (column, flat, tiled) = (time(&column), time(&flat), time(&tiled));
        let rate = |seconds: f64| bytes.len() as f64 / seconds / 1e9;
        println!(
            "q6_head_read_rate shape=\"{name}\" t1c_us={:.1} t1c_gbs={:.0} t1_us={:.1} t1_gbs={:.0} t16_us={:.1} \
             t16_gbs={:.0}",
            column * 1e6,
            rate(column),
            flat * 1e6,
            rate(flat),
            tiled * 1e6,
            rate(tiled)
        );
    }
}

/// **What the lone row's conversion and product cost, tiled against flat** (a diagnostic, never a gate): Bielik
/// 7B's down and output shapes, row-major, four planes cycled through sixteen conversion-and-product pairs a
/// submission, the two layouts' submissions alternated over ten, each its best; microseconds a pair.
#[test]
#[ignore = "opens /dev/kfd on card 1; a diagnostic"]
fn a_lone_rows_conversion_and_product_priced_tiled_against_flat() {
    const PLANES: usize = 4;
    const PASSES: usize = 16;
    let mut runner = card();
    let shapes: [(&str, Kind, usize, usize, bool); 3] = [
        ("down", Kind::Q4, 4_096, 11_264, true),
        ("down q6", Kind::Q6, 4_096, 11_264, true),
        ("output", Kind::Q4, 4_096, 4_096, false),
    ];
    for (shape, (name, kind, rows, columns, gated)) in shapes.into_iter().enumerate() {
        let planes: Vec<_> = (0..PLANES)
            .map(|at| {
                upload(
                    &runner,
                    &plane_bytes(
                        kind,
                        rows,
                        columns,
                        (0x52_0000 + shape * PLANES + at) as u64,
                    ),
                )
            })
            .collect();
        let gate = upload(&runner, &floats(16 * columns, 0x91));
        let up = upload(&runner, &floats(16 * columns, 0x92));
        let tile = activation_tile(&mut runner, columns, 16, 0x93);
        let output = runner
            .allocate_device((16 * rows * 4) as u64)
            .expect("a buffer");
        let plane = plane(kind, rows, columns, 0);
        let passes: Vec<Vec<Dispatch>> = [false, true]
            .into_iter()
            .map(|flat| {
                (0..PASSES)
                    .flat_map(|pass| {
                        [
                            convert(columns, tile.va(), gate.va(), gated.then(|| up.va()), flat),
                            single(
                                plane,
                                planes[pass % PLANES].va(),
                                output.va(),
                                tile.va(),
                                flat,
                            ),
                        ]
                    })
                    .collect()
            })
            .collect();
        let mut figures = [f64::MAX; 2];
        for round in 0..10 {
            let layout = round % 2;
            let took = runner.submit(&passes[layout]).expect("the passes run");
            figures[layout] = figures[layout].min(took.as_secs_f64() / PASSES as f64);
        }
        println!(
            "dense_lone_row_priced shape=\"{name}\" tiled_us={:.1} flat_us={:.1}",
            figures[0] * 1e6,
            figures[1] * 1e6
        );
    }
}

/// **The one-row products' read rate over Bielik 7B's shapes, past the card's last-level cache** (a diagnostic,
/// never a gate): eight planes cycled (more bytes than the cache holds on every shape), sixteen products a
/// submission, best of five; the flat single-token form, the sixteen-token tile over the same plane, and the
/// gate and up as two products beside each other under one barrier.
#[test]
#[ignore = "opens /dev/kfd on card 1; a diagnostic"]
fn bielik_one_row_read_rates_past_the_cache() {
    const PLANES: usize = 8;
    const PASSES: usize = 16;
    let mut runner = card();
    let shapes: [(&str, Kind, usize, usize); 6] = [
        ("qkv", Kind::Q4, 6_144, 4_096),
        ("output", Kind::Q4, 4_096, 4_096),
        ("gate+up", Kind::Q4, 22_528, 4_096),
        ("gate", Kind::Q4, 11_264, 4_096),
        ("down", Kind::Q4, 4_096, 11_264),
        ("down q6", Kind::Q6, 4_096, 11_264),
    ];
    for (shape, (name, kind, rows, columns)) in shapes.into_iter().enumerate() {
        let bytes = plane_bytes(kind, rows, columns, 0x53_0000 + shape as u64);
        let planes: Vec<_> = (0..PLANES).map(|_| upload(&runner, &bytes)).collect();
        let tile = activation_tile(&mut runner, columns, 16, 0x94);
        let output = runner
            .allocate_device((16 * rows * 4) as u64)
            .expect("a buffer");
        let plane = plane(kind, rows, columns, 0);
        let plane_bytes = bytes.len() as f64;
        let mut time = |passes: &[Dispatch], products: usize| -> f64 {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let took = runner.submit(passes).expect("the passes run");
                best = best.min(took.as_secs_f64() / products as f64);
            }
            best
        };
        let flat: Vec<Dispatch> = (0..PASSES)
            .map(|pass| {
                single(
                    plane,
                    planes[pass % PLANES].va(),
                    output.va(),
                    tile.va(),
                    true,
                )
            })
            .collect();
        let tiled: Vec<Dispatch> = (0..PASSES)
            .map(|pass| {
                super::dense_interleave_device_tests::product(
                    plane,
                    planes[pass % PLANES].va(),
                    output.va(),
                    tile.va(),
                    16,
                )
            })
            .collect();
        // two products beside each other: the second under no barrier of its own. Both write the same output
        // (as every product here does): a diagnostic times the reads and never reads what was written.
        let beside: Vec<Dispatch> = (0..PASSES)
            .map(|pass| {
                let mut dispatch = single(
                    plane,
                    planes[pass % PLANES].va(),
                    output.va(),
                    tile.va(),
                    true,
                );
                dispatch.barrier = pass % 2 == 1;
                dispatch
            })
            .collect();
        let (flat, tiled, beside) = (
            time(&flat, PASSES),
            time(&tiled, PASSES),
            time(&beside, PASSES),
        );
        let rate = |seconds: f64| plane_bytes / seconds / 1e9;
        println!(
            "bielik_read_rate shape=\"{name}\" bytes={} flat_us={:.1} flat_gbs={:.0} beside_us={:.1} beside_gbs={:.0} \
             t16_us={:.1} t16_gbs={:.0}",
            bytes.len(),
            flat * 1e6,
            rate(flat),
            beside * 1e6,
            rate(beside),
            tiled * 1e6,
            rate(tiled)
        );
    }
}
