// =============================================================================
// File: lone_row_device_tests.rs
// Description: The lone decode row's Q4_K product (Q4LoneRow over the flat half row, Q4LoneRowC over token zero of the half tile; plan role 23, ADR-0050 amendment of 2026-12-07) held bit for bit to its host definition over Bielik's shapes, on card 1.
// Example: cargo test -p tenta-backend-amd --release --lib lone_row_device -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The definition** ([`lone_row_q4k_definition`]) is the order `kernel-forge`'s `lone_row_q4k` module writes: a row's
//! steps are split over `LONE_ROW_WAVES_PER_ROW` waves (wave `w` its steps `w`, `w + W`, …); lane `l` of a wave holds
//! the sum of values `8l .. 8l + 7` of each of its wave's steps, each weight `fma(d·sc, q, −dmin·m)` and each term
//! `fma(w, x, acc)` in `f32`, ascending from `+0.0`; a wave's 32 lanes are added by the xor tree 16, 8, 4, 2, 1, the
//! row's wave sums by the pairwise tree (`(s0 + s1) + (s2 + s3)` for four), and the row adds what the output holds
//! where the product accumulates. Results below `f32`'s least normal are
//! zero, as the kernel descriptor's denormal mode flushes them.

use super::program::{Dispatch, Program};
use super::qwen::{
    DispatchRunner, LONE_ROW_ROWS_PER_GROUP, LONE_ROW_WAVES_PER_ROW, gemm_arguments, half_arguments,
};
use super::resident::Kind;
use crate::submit::NativeContext;

fn card() -> DispatchRunner {
    let context = NativeContext::open(crate::discovery::Device::Second).expect("card 1");
    DispatchRunner::open_unprobed_on(context).expect("the card opens")
}

/// An `f32` result as the card's denormal mode leaves it.
fn flushed(value: f32) -> f32 {
    if value.is_subnormal() {
        0.0_f32.copysign(value)
    } else {
        value
    }
}

/// `Q4_K`'s six-bit scale and minimum of sub-block `j` from a block's twelve scale bytes (llama.cpp's
/// `get_scale_min_k4`).
fn scale_min(scales: &[u8], j: usize) -> (u32, u32) {
    if j < 4 {
        (u32::from(scales[j] & 63), u32::from(scales[j + 4] & 63))
    } else {
        (
            u32::from((scales[j + 4] & 0xf) | ((scales[j - 4] >> 6) << 4)),
            u32::from((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)),
        )
    }
}

/// **How a variant of the definition reads** (the mutations the test holds the card against).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// The program's order.
    Defined,
    /// The xor tree's distances reversed (1, 2, 4, 8, 16).
    TreeReversed,
    /// A lane's eight values of a step taken descending.
    ValuesDescending,
    /// A row's steps walked by one wave (the program before the wave split).
    OneWave,
}

/// **The lone decode row's `Q4_K` product, defined on the host**: `plane` row-major (`rows` of `columns / 256` blocks
/// of 144 bytes), `activation` the row's values (each exactly a half), `residual` what the output holds where the
/// product accumulates.
pub(crate) fn lone_row_q4k_definition(
    plane: &[u8],
    rows: usize,
    columns: usize,
    activation: &[f32],
    residual: Option<&[f32]>,
    order: Order,
) -> Vec<f32> {
    let steps = columns / 256;
    let values: Vec<usize> = match order {
        Order::ValuesDescending => (0..8).rev().collect(),
        _ => (0..8).collect(),
    };
    let tree: [usize; 5] = match order {
        Order::TreeReversed => [1, 2, 4, 8, 16],
        _ => [16, 8, 4, 2, 1],
    };
    let waves = match order {
        Order::OneWave => 1,
        _ => LONE_ROW_WAVES_PER_ROW,
    };
    (0..rows)
        .map(|row| {
            let mut sums = vec![0.0_f32; waves];
            for (share, wave_sum) in sums.iter_mut().enumerate() {
                let mut lanes = [0.0_f32; 32];
                for step in (share..steps).step_by(waves) {
                    let block = &plane[(row * steps + step) * 144..][..144];
                    let d = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let dmin = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                    for (lane, sum) in lanes.iter_mut().enumerate() {
                        let (sub, part) = (lane / 4, lane % 4);
                        let (sc, m) = scale_min(&block[4..16], sub);
                        let scaled = flushed(d * sc as f32);
                        let least = flushed(dmin * m as f32);
                        for &value in &values {
                            let byte = block[16 + 32 * (sub / 2) + 8 * part + value];
                            let code = if sub % 2 == 0 { byte & 0xf } else { byte >> 4 };
                            let weight = flushed(scaled.mul_add(f32::from(code), -least));
                            let x = activation[step * 256 + 8 * lane + value];
                            *sum = flushed(weight.mul_add(x, *sum));
                        }
                    }
                }
                for distance in tree {
                    let before = lanes;
                    for (lane, sum) in lanes.iter_mut().enumerate() {
                        *sum = flushed(before[lane] + before[lane ^ distance]);
                    }
                }
                *wave_sum = lanes[0];
            }
            // the row's wave sums by the pairwise tree
            let mut width = waves;
            while width > 1 {
                let stride = waves / width;
                for pair in 0..width / 2 {
                    let low = 2 * pair * stride;
                    sums[low] = flushed(sums[low] + sums[low + stride]);
                }
                width /= 2;
            }
            let total = sums[0];
            residual.map_or(total, |held| flushed(held[row] + total))
        })
        .collect()
}

/// A value of the row: about `[-6, 6]` with a few large ones and a few negative zeros, every one a half.
fn value(seed: u64, index: usize) -> f32 {
    let mut x = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(index as u64);
    x ^= x >> 29;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 32;
    let raw = match x % 61 {
        0 => -0.0,
        1 => ((x >> 8) % 1_000) as f32 * 1.0e-6,
        2 => ((x >> 8) % 3_000) as f32 * 0.01,
        _ => ((x % 12_001) as f32 - 6_000.0) / 1_000.0,
    };
    tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(raw))
}

/// The product's dispatch over `rows` of `columns`, reading the flat row or token zero of the tile.
#[allow(clippy::too_many_arguments)]
fn lone(
    rows: usize,
    columns: usize,
    shift: u32,
    weights: u64,
    output: u64,
    activation: u64,
    column: bool,
    accumulate: bool,
) -> Dispatch {
    Dispatch {
        program: if column {
            Program::Q4LoneRowC
        } else {
            Program::Q4LoneRow
        },
        workgroups: rows.div_ceil(LONE_ROW_ROWS_PER_GROUP) as u32,
        barrier: true,
        arguments: gemm_arguments(
            output, weights, activation, rows, columns, 1, 0, accumulate, shift,
        ),
    }
}

/// **The lone decode row's `Q4_K` product answers its host definition bit for bit** over Bielik 7B's lone-row
/// shapes (the joined query, key and value, the output, the joined gate and up, the down) and the 11B's down, and over
/// one, two, three and nine steps (a row's second wave with no step, one step a wave, the waves' shares unequal, a
/// wave's walk past its four register sets by one with the other's ending on them whole); row-major and
/// at a group shift of five; reading the flat row the attention output's conversion writes (`HalfFlat`) and token zero
/// of the tile the normalization's half form writes (`PrefillHalf`, the same layout), both from the same values, so
/// the two programs answer the same bits; and once accumulating into a residual. Every result is within 2^-16 of the
/// sum of its terms' sizes of the exact `f64` product.
///
/// **Mutations held:** the definition with the xor tree reversed, with a step's values descending and with a row's
/// steps walked by one wave (the order before the wave split) must each differ from the card in more than a quarter of
/// the results of the Bielik shapes (each regroups a few roundings of a row: two to three rows in five move), so the
/// test reads the order.
#[test]
#[ignore = "opens /dev/kfd on card 1"]
fn a_lone_rows_q4k_product_is_its_definition_bit_for_bit() {
    let mut runner = card();
    let shapes: [(&str, usize, usize); 9] = [
        ("one step", 64, 256),
        ("two steps", 64, 512),
        ("three steps", 96, 768),
        ("nine steps", 64, 2_304),
        ("query key value", 6_144, 4_096),
        ("output", 4_096, 4_096),
        ("gate up", 22_528, 4_096),
        ("down", 4_096, 11_264),
        ("down 11b", 4_096, 14_336),
    ];
    for (index, (name, rows, columns)) in shapes.into_iter().enumerate() {
        let bytes = super::dense_interleave_device_tests::plane_bytes(
            Kind::Q4,
            rows,
            columns,
            0x77_0000 + index as u64,
        );
        let values: Vec<f32> = (0..16 * columns)
            .map(|at| value(0x41 + index as u64, at))
            .collect();
        let floats: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let source = super::dense_interleave_device_tests::upload(&runner, &floats);
        let (flat, tile) = (
            runner
                .allocate_device((16 * columns * 2) as u64)
                .expect("a buffer"),
            runner
                .allocate_device((16 * columns * 2) as u64)
                .expect("a buffer"),
        );
        runner
            .submit(&[
                Dispatch {
                    program: Program::HalfFlat,
                    workgroups: columns.div_ceil(2_048) as u32,
                    barrier: true,
                    arguments: half_arguments(flat.va(), source.va(), columns),
                },
                Dispatch {
                    program: Program::PrefillHalf,
                    workgroups: super::qwen::sliced_workgroups(columns, 16),
                    barrier: true,
                    arguments: half_arguments(tile.va(), source.va(), columns),
                },
            ])
            .expect("the half rows are written");
        let row = &values[..columns];
        let want = lone_row_q4k_definition(&bytes, rows, columns, row, None, Order::Defined);
        // the exact product's bound: each result within 2^-16 of its terms' sizes
        for (at, got) in want.iter().enumerate() {
            let (mut exact, mut size) = (0.0_f64, 0.0_f64);
            let steps = columns / 256;
            for step in 0..steps {
                let block = &bytes[(at * steps + step) * 144..][..144];
                let d = f64::from(tenta_quant::fp16_to_f32(u16::from_le_bytes([
                    block[0], block[1],
                ])));
                let dmin = f64::from(tenta_quant::fp16_to_f32(u16::from_le_bytes([
                    block[2], block[3],
                ])));
                for element in 0..256 {
                    let (sub, within) = (element / 32, element % 32);
                    let (sc, m) = scale_min(&block[4..16], sub);
                    let byte = block[16 + 32 * (sub / 2) + within];
                    let code = if sub % 2 == 0 { byte & 0xf } else { byte >> 4 };
                    let weight = d * f64::from(sc) * f64::from(code) - dmin * f64::from(m);
                    let term = weight * f64::from(row[step * 256 + element]);
                    exact += term;
                    size += term.abs();
                }
            }
            assert!(
                (f64::from(*got) - exact).abs() <= size * 2f64.powi(-16),
                "{name} row {at}: {got} against {exact}"
            );
        }
        for shift in [0_u32, 5] {
            let laid = if shift == 0 {
                bytes.clone()
            } else {
                super::dense_interleave_device_tests::interleave(Kind::Q4, rows, columns, &bytes)
            };
            let weights = super::dense_interleave_device_tests::upload(&runner, &laid);
            let mut answers = Vec::new();
            for column in [false, true] {
                let output = runner.allocate_device((rows * 4) as u64).expect("a buffer");
                let activation = if column { tile.va() } else { flat.va() };
                runner
                    .submit(&[lone(
                        rows,
                        columns,
                        shift,
                        weights.va(),
                        output.va(),
                        activation,
                        column,
                        false,
                    )])
                    .expect("the product runs");
                answers.push(output.read_f32(0, rows).expect("read"));
            }
            let differing = |got: &[f32], want: &[f32]| {
                got.iter()
                    .zip(want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            };
            let (flat_differing, column_differing) =
                (differing(&answers[0], &want), differing(&answers[1], &want));
            // accumulating into a residual
            let residual: Vec<f32> = (0..rows).map(|at| value(0x99, at)).collect();
            let mut output = runner.allocate_device((rows * 4) as u64).expect("a buffer");
            output
                .write(
                    0,
                    &residual
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .expect("the residual");
            runner
                .submit(&[lone(
                    rows,
                    columns,
                    shift,
                    weights.va(),
                    output.va(),
                    flat.va(),
                    false,
                    true,
                )])
                .expect("the product runs");
            let accumulated = output.read_f32(0, rows).expect("read");
            let added = lone_row_q4k_definition(
                &bytes,
                rows,
                columns,
                row,
                Some(&residual),
                Order::Defined,
            );
            let residual_differing = differing(&accumulated, &added);
            let (reversed, descending, one_wave) = (
                differing(
                    &answers[0],
                    &lone_row_q4k_definition(&bytes, rows, columns, row, None, Order::TreeReversed),
                ),
                differing(
                    &answers[0],
                    &lone_row_q4k_definition(
                        &bytes,
                        rows,
                        columns,
                        row,
                        None,
                        Order::ValuesDescending,
                    ),
                ),
                differing(
                    &answers[0],
                    &lone_row_q4k_definition(&bytes, rows, columns, row, None, Order::OneWave),
                ),
            );
            println!(
                "lone_row_q4k shape=\"{name}\" rows={rows} columns={columns} shift={shift} \
                 flat_differing={flat_differing} column_differing={column_differing} \
                 residual_differing={residual_differing} mutation_tree_differing={reversed} \
                 mutation_order_differing={descending} mutation_one_wave_differing={one_wave}"
            );
            assert_eq!(
                (flat_differing, column_differing, residual_differing),
                (0, 0, 0),
                "{name} at shift {shift}"
            );
            if rows >= 4_096 {
                // each mutation regroups a few roundings of a row: two to three rows in five move
                assert!(reversed > rows / 4, "{name}: the reversed tree is caught");
                assert!(
                    descending > rows / 4,
                    "{name}: the descending order is caught"
                );
                assert!(one_wave > rows / 4, "{name}: the one-wave walk is caught");
            }
        }
    }
}

/// **The lone decode row's `Q4_K` products priced against the tile's one-row column** over Bielik 7B's shapes, past
/// the card's last-level cache (a diagnostic, never a gate): eight planes cycled, sixteen products a submission, best
/// of five; `Q4LoneRowC` against `Q4GemmF16T1c` over token zero of the tile, `Q4LoneRow` against `Q4GemmF16T1` over
/// the flat row. The figure is a product's microseconds.
#[test]
#[ignore = "opens /dev/kfd on card 1; a diagnostic"]
fn lone_rows_q4k_products_priced_against_the_tiles_column() {
    const PLANES: usize = 8;
    const PASSES: usize = 16;
    let mut runner = card();
    for (name, rows, columns) in [
        ("query key value", 6_144, 4_096),
        ("output", 4_096, 4_096),
        ("gate up", 22_528, 4_096),
        ("down", 4_096, 11_264),
    ] {
        let bytes =
            super::dense_interleave_device_tests::plane_bytes(Kind::Q4, rows, columns, 0x5a);
        let planes: Vec<_> = (0..PLANES)
            .map(|_| super::dense_interleave_device_tests::upload(&runner, &bytes))
            .collect();
        let activation = runner
            .allocate_device((16 * columns * 2) as u64)
            .expect("a buffer");
        let output = runner
            .allocate_device((16 * rows * 4) as u64)
            .expect("a buffer");
        let plane = super::dense_interleave_device_tests::plane(Kind::Q4, rows, columns, 0);
        let mut figures = Vec::new();
        for (column, own) in [(true, false), (true, true), (false, false), (false, true)] {
            let passes: Vec<Dispatch> = (0..PASSES)
                .map(|pass| {
                    let weights = planes[pass % PLANES].va();
                    if own {
                        lone(
                            rows,
                            columns,
                            0,
                            weights,
                            output.va(),
                            activation.va(),
                            column,
                            false,
                        )
                    } else {
                        super::dense_lone_row_device_tests::single(
                            plane,
                            weights,
                            output.va(),
                            activation.va(),
                            !column,
                        )
                    }
                })
                .collect();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let took = runner.submit(&passes).expect("the passes run");
                best = best.min(took.as_secs_f64() / PASSES as f64);
            }
            figures.push(best * 1e6);
        }
        println!(
            "lone_row_q4k_priced shape=\"{name}\" tile_column_us={:.1} lone_column_us={:.1} tile_flat_us={:.1} \
             lone_flat_us={:.1} weights_gb_s_lone_column={:.0}",
            figures[0],
            figures[1],
            figures[2],
            figures[3],
            bytes.len() as f64 / figures[1] / 1e3
        );
    }
}
