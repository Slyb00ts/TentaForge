// =============================================================================
// File: fp8_quantize_device_tests.rs
// Description: The per-token E4M3 activation quantize-dequantize of the decode-activation FP8 option on the card: every half it writes against a host model of E4M3 rounding under the token's scale, a token's halves the same in the row layout and inside tiles of 2 to 64 tokens, a NaN carried through the whole token, and the normalization's folded form (S2-1) equal to the two programs.
// Example: cargo test --release -p tenta-backend-amd --lib fp8_quantize_device -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What `fp8_activation_rewrite` relies on** (TF-P02-104): `Fp8QuantizeHalf` over `MxQuantizeHalf`'s
//! arguments writes, for each token, `half(e4m3(x · r) · s)` with `s = max(amax, 1e-30) · (1/448)` and
//! `r = rcp(s)` (the card's reciprocal), `e4m3` round to nearest even after a clamp to ±448; and a token's
//! halves depend on that token's row alone. The host model divides exactly, so it may differ from the card
//! only where `x · r` stands within a few units in the last place of an E4M3 midpoint; there the card must
//! answer the other neighbour, and anywhere else it must answer the host's bits.

use super::program::{Dispatch, Program};
use super::qwen::DispatchRunner;
use crate::memory::MemoryBuffer;

/// Widths a decode product reads: the hidden row, the gathered attention row, a card's shard of the
/// recurrent output, a card's and one card's feed-forward row.
const WIDTHS: [usize; 5] = [5_120, 6_144, 3_072, 8_704, 17_408];

fn mix(seed: u64, index: usize) -> u64 {
    let mut value = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(index as u64)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 31;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 29)
}

/// A token's row of halves: ordinary values, signed zeros, tiny values and, in some tokens, one large
/// outlier (the massive activations a residual stream carries); token 3 is all zeros.
fn token_row(token: usize, width: usize) -> Vec<u16> {
    (0..width)
        .map(|column| {
            if token == 3 {
                return 0;
            }
            let draw = mix(token as u64 * 7_919 + width as u64, column);
            let value = match draw % 64 {
                0 => 0.0,
                1 => -0.0,
                2 => ((draw >> 8) % 1_000) as f32 * 1.0e-7,
                _ => (((draw >> 8) % 20_001) as f32 - 10_000.0) / 4_000.0,
            };
            let value = if token % 4 == 1 && column == (draw as usize % width) {
                value + 900.0
            } else {
                value
            };
            super::gemm::half_bits(value)
        })
        .collect()
}

/// Byte offset of column `column` of token `token` in a pass's sixteen-token tile layout of `width`
/// columns (`kernel-forge` `mx_quantize`'s doc; the order inside a lane is the lane's, which a token's
/// quantization does not see).
fn tile_offset(token: usize, column: usize, width: usize) -> usize {
    let steps = width / 256;
    let tile =
        ((token / 16 * steps + column / 256) * 8 + (column % 256) / 32) * 2 + (column % 32) / 16;
    let lane = 16 * ((column % 16) / 8) + token % 16;
    tile * 512 + lane * 16 + (column % 8) * 2
}

/// Every E4M3 magnitude in increasing order, codes `0x00..=0x7e`.
fn e4m3_magnitudes() -> Vec<f64> {
    (0_u8..=0x7e)
        .map(|code| {
            let exponent = i32::from(code >> 3);
            let mantissa = f64::from(code & 7);
            if exponent == 0 {
                mantissa * 2f64.powi(-9)
            } else {
                (8.0 + mantissa) * 2f64.powi(exponent - 10)
            }
        })
        .collect()
}

/// The two E4M3 neighbours of `y` (clamped to ±448) and the round-to-nearest-even choice, as values.
fn e4m3_round(y: f64, magnitudes: &[f64]) -> (f64, f64, f64) {
    let a = y.abs().min(448.0);
    let above = magnitudes
        .partition_point(|m| *m < a)
        .min(magnitudes.len() - 1);
    let below = if magnitudes[above] == a {
        above
    } else {
        above.saturating_sub(1)
    };
    let (low, high) = (magnitudes[below], magnitudes[above]);
    let chosen = if a - low < high - a || (a - low == high - a && below % 2 == 0) {
        low
    } else {
        high
    };
    let sign = if y.is_sign_negative() { -1.0 } else { 1.0 };
    (sign * low, sign * high, sign * chosen)
}

/// The host's halves for one token's row, and for each value the other neighbour's half where `x · r`
/// stands so near a midpoint that the card's reciprocal may round it the other way.
fn host_token(row: &[u16], magnitudes: &[f64]) -> Vec<(u16, Option<u16>)> {
    let values: Vec<f32> = row
        .iter()
        .map(|bits| tenta_quant::fp16_to_f32(*bits))
        .collect();
    let amax = values
        .iter()
        .fold(0.0_f32, |held, value| held.max(value.abs()));
    let scale = amax.max(f32::from_bits(0x0da2_4260)) * f32::from_bits((1.0_f32 / 448.0).to_bits());
    let inverse = 1.0 / f64::from(scale);
    values
        .iter()
        .map(|value| {
            let y = f64::from(*value) * inverse;
            let (low, high, chosen) = e4m3_round(y, magnitudes);
            let half_of = |code_value: f64| super::gemm::half_bits((code_value as f32) * scale);
            let midpoint = (low + high) / 2.0;
            let near =
                low != high && (y.abs().min(448.0) - midpoint.abs()).abs() <= y.abs() * 1.0e-6;
            let other = if chosen == low { high } else { low };
            (half_of(chosen), near.then(|| half_of(other)))
        })
        .collect()
}

fn quantize(
    runner: &mut DispatchRunner,
    buffer: &MemoryBuffer,
    width: usize,
    tokens: usize,
    tile: bool,
) {
    let blocks = tokens * width / 32;
    runner
        .submit(&[Dispatch {
            program: Program::Fp8QuantizeHalf,
            barrier: true,
            workgroups: tokens as u32,
            arguments: vec![
                (0, buffer.va()),
                (8, blocks as u64),
                (12, (width / 32) as u64),
                (16, u64::from(tile)),
                (20, (width / 256) as u64),
            ],
        }])
        .expect("the quantization runs");
}

fn read_halves(buffer: &MemoryBuffer, count: usize) -> Vec<u16> {
    let mut bytes = vec![0_u8; count * 2];
    buffer.read(0, &mut bytes).expect("read");
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect()
}

/// **The per-token E4M3 quantization is the host's rounding, and a token's halves are its own alone and
/// in any tile.** For every decode width: each of 64 tokens quantized alone in the row layout, held to the
/// host model; then the same tokens in tiles of 2, 16, 48 and 64 (a permutation of them, the order of a
/// batch), every token's halves held to its lone row bit for bit.
///
/// **Mutation caught:** a scale over more than the token's row (the workgroup's, a tile's), a maximum that
/// misses a block (a loop bound one short, a thread's last block), the tile address of another token, a
/// clamp or rounding off by one code, the dequantized value narrowed toward zero instead of to nearest.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_fp8_activation_quantization_is_per_token_and_batch_invariant_on_the_card() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let magnitudes = e4m3_magnitudes();
    const TOKENS: usize = 64;
    for width in WIDTHS {
        let rows: Vec<Vec<u16>> = (0..TOKENS).map(|token| token_row(token, width)).collect();
        // alone, the row layout
        let mut alone = Vec::with_capacity(TOKENS);
        let (mut near, mut other_way) = (0_usize, 0_usize);
        for (token, row) in rows.iter().enumerate() {
            let bytes: Vec<u8> = row.iter().flat_map(|bits| bits.to_le_bytes()).collect();
            let mut buffer = runner
                .allocate_device(bytes.len() as u64)
                .expect("a buffer");
            buffer.write(0, &bytes).expect("written");
            quantize(&mut runner, &buffer, width, 1, false);
            let written = read_halves(&buffer, width);
            for (column, (card, (host, neighbour))) in
                written.iter().zip(host_token(row, &magnitudes)).enumerate()
            {
                if neighbour.is_some() {
                    near += 1;
                }
                if *card != host {
                    assert_eq!(
                        Some(*card),
                        neighbour,
                        "width {width} token {token} column {column}: card {card:#06x} host {host:#06x}"
                    );
                    other_way += 1;
                }
            }
            if token == 3 {
                assert!(
                    written.iter().all(|bits| *bits == 0),
                    "a zero row stays zero"
                );
            }
            alone.push(written);
        }
        // in tiles: a permutation of the tokens, the pass of `count` rows holding the first `count`
        for count in [2_usize, 16, 48, 64] {
            let order: Vec<usize> = (0..count)
                .map(|slot| (slot * 37 + count) % TOKENS)
                .collect();
            let mut unique = order.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), count, "a permutation");
            let groups = count.div_ceil(16);
            let mut bytes = vec![0_u8; groups * 16 * width * 2];
            for (slot, token) in order.iter().enumerate() {
                for (column, half) in rows[*token].iter().enumerate() {
                    let at = tile_offset(slot, column, width);
                    bytes[at..at + 2].copy_from_slice(&half.to_le_bytes());
                }
            }
            let mut buffer = runner
                .allocate_device(bytes.len() as u64)
                .expect("a buffer");
            buffer.write(0, &bytes).expect("written");
            quantize(&mut runner, &buffer, width, count, true);
            let written = read_halves(&buffer, groups * 16 * width);
            for (slot, token) in order.iter().enumerate() {
                let differing = (0..width)
                    .filter(|column| {
                        written[tile_offset(slot, *column, width) / 2] != alone[*token][*column]
                    })
                    .count();
                assert_eq!(
                    differing, 0,
                    "width {width}: token {token} at row {slot} of a pass of {count} differs from its lone row"
                );
            }
        }
        eprintln!(
            "fp8-quantize width={width} tokens={TOKENS} host=equal near_midpoint={near} \
             rounded_the_other_way={other_way} tiles=2,16,48,64 batch=equal"
        );
    }
}

/// A half is a NaN.
fn half_is_nan(bits: u16) -> bool {
    bits & 0x7c00 == 0x7c00 && bits & 0x03ff != 0
}

/// **A NaN propagates through the per-token quantization** (owner decision of 2026-11-08: a NaN ends as
/// the no-token pick on every road): a token holding one NaN answers a NaN in every half of its row, in the
/// row layout and in a tile, and the tokens beside it in the tile answer their lone rows' bits.
///
/// **Mutation caught:** a `_num_` maximum or clamp (the NaN dropped, the row quantized as finite), a NaN
/// that reaches one value only (the scale taken without it).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_nan_in_a_token_makes_its_whole_row_nan_on_the_card() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let width = 5_120;
    let mut poisoned = token_row(5, width);
    poisoned[777] = 0x7e00;
    let rows = [token_row(4, width), poisoned.clone(), token_row(6, width)];
    // alone
    let bytes: Vec<u8> = poisoned
        .iter()
        .flat_map(|bits| bits.to_le_bytes())
        .collect();
    let mut alone = runner
        .allocate_device(bytes.len() as u64)
        .expect("a buffer");
    alone.write(0, &bytes).expect("written");
    quantize(&mut runner, &alone, width, 1, false);
    assert!(
        read_halves(&alone, width).into_iter().all(half_is_nan),
        "every half of the poisoned row is NaN"
    );
    // in a tile of three, beside two finite tokens
    let mut tile = vec![0_u8; 16 * width * 2];
    for (slot, row) in rows.iter().enumerate() {
        for (column, half) in row.iter().enumerate() {
            let at = tile_offset(slot, column, width);
            tile[at..at + 2].copy_from_slice(&half.to_le_bytes());
        }
    }
    let mut buffer = runner.allocate_device(tile.len() as u64).expect("a buffer");
    buffer.write(0, &tile).expect("written");
    quantize(&mut runner, &buffer, width, 3, true);
    let written = read_halves(&buffer, 16 * width);
    for (slot, row) in rows.iter().enumerate() {
        let token: Vec<u16> = (0..width)
            .map(|column| written[tile_offset(slot, column, width) / 2])
            .collect();
        if slot == 1 {
            assert!(
                token.into_iter().all(half_is_nan),
                "the poisoned token is NaN in a tile"
            );
        } else {
            let bytes: Vec<u8> = row.iter().flat_map(|bits| bits.to_le_bytes()).collect();
            let mut lone = runner
                .allocate_device(bytes.len() as u64)
                .expect("a buffer");
            lone.write(0, &bytes).expect("written");
            quantize(&mut runner, &lone, width, 1, false);
            assert_eq!(
                token,
                read_halves(&lone, width),
                "token {slot} beside a NaN is its own"
            );
        }
    }
    eprintln!("fp8-quantize nan width={width} alone=all-nan tile=all-nan neighbours=equal");
}

/// **S2-1: the normalization's per-token E4M3 half form is `RmsRow` then `Fp8QuantizeHalf`, bit for bit**
/// (TF-P02-104): over the hidden width and the gathered attention width, one token in the flat row and
/// passes of 2, 16, 48 and 64 tokens in the tile, rows of ordinary values, outliers and a zero row, and a row
/// holding a NaN (every half NaN in both): the folded `RmsRow` (`NORM_MX_ARGUMENT` = `NORM_FP8_MODE`) writes
/// the `f32` row and every half the two programs write in turn.
///
/// **Mutation caught:** the maximum met over less than the row (a wave's, a pass's 1,024 columns), the half
/// form's slot order or tile address, a value read back before the row's stores land, the dequantized value
/// narrowed differently, a NaN dropped by a `_num_` maximum or clamp.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_normalizations_fp8_half_form_is_the_norm_then_the_quantization_on_the_card() {
    use super::qwen::{NORM_FP8_MODE, NORM_MX_ARGUMENT, norm_arguments, norm_tile_arguments};
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let floats =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    for width in [5_120_usize, 6_144] {
        let weight: Vec<f32> = (0..width)
            .map(|column| 0.5 + (mix(91, column) % 1_000) as f32 / 1_000.0)
            .collect();
        let weight = {
            let bytes = floats(&weight);
            let mut buffer = runner
                .allocate_device(bytes.len() as u64)
                .expect("a buffer");
            buffer.write(0, &bytes).expect("written");
            buffer
        };
        for count in [1_usize, 2, 16, 48, 64] {
            let mut input: Vec<f32> = (0..count * width)
                .map(|index| {
                    let token = index / width;
                    let draw = mix(token as u64 * 31 + width as u64, index % width);
                    match token % 5 {
                        3 => 0.0,
                        1 if index % width == draw as usize % width => 3_000.0,
                        _ => ((draw % 20_001) as f32 - 10_000.0) / 2_500.0,
                    }
                })
                .collect();
            if count > 2 {
                input[2 * width + 99] = f32::NAN;
            }
            let tile = count > 1;
            let half_bytes = if tile {
                count.div_ceil(16) * 16 * width * 2
            } else {
                width * 2
            };
            let run = |runner: &mut DispatchRunner, folded: bool| -> (Vec<f32>, Vec<u16>) {
                let source = floats(&input);
                let mut rows = runner
                    .allocate_device(source.len() as u64)
                    .expect("a buffer");
                rows.write(0, &source).expect("written");
                let output = runner
                    .allocate_device(source.len() as u64)
                    .expect("a buffer");
                let mut half = runner.allocate_device(half_bytes as u64).expect("a buffer");
                half.write(0, &vec![0_u8; half_bytes]).expect("cleared");
                let mut arguments = norm_arguments(
                    output.va(),
                    rows.va(),
                    weight.va(),
                    width,
                    1.0e-6,
                    1.0 / width as f32,
                    0,
                    0,
                    0,
                    0,
                    half.va(),
                    0,
                );
                if tile {
                    arguments = norm_tile_arguments(arguments, width, 1);
                }
                let mut plan = Vec::new();
                if folded {
                    arguments.push((NORM_MX_ARGUMENT, NORM_FP8_MODE));
                }
                plan.push(Dispatch {
                    program: Program::RmsRow,
                    barrier: true,
                    workgroups: count as u32,
                    arguments,
                });
                if !folded {
                    plan.push(Dispatch {
                        program: Program::Fp8QuantizeHalf,
                        barrier: true,
                        workgroups: count as u32,
                        arguments: vec![
                            (0, half.va()),
                            (8, (count * width / 32) as u64),
                            (12, (width / 32) as u64),
                            (16, u64::from(tile)),
                            (20, (width / 256) as u64),
                        ],
                    });
                }
                runner.submit(&plan).expect("the pass runs");
                (
                    output.read_f32(0, count * width).expect("read"),
                    read_halves(&half, half_bytes / 2),
                )
            };
            let (rows_two, halves_two) = run(&mut runner, false);
            let (rows_one, halves_one) = run(&mut runner, true);
            let same = |a: u16, b: u16| a == b || (half_is_nan(a) && half_is_nan(b));
            let rows_differing = rows_two
                .iter()
                .zip(&rows_one)
                .filter(|(a, b)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()))
                .count();
            let halves_differing = halves_two
                .iter()
                .zip(&halves_one)
                .filter(|(a, b)| !same(**a, **b))
                .count();
            assert_eq!(
                rows_differing, 0,
                "width {width} count {count}: the f32 rows"
            );
            assert_eq!(
                halves_differing, 0,
                "width {width} count {count}: the halves"
            );
            if count > 2 {
                let token: Vec<u16> = (0..width)
                    .map(|column| halves_one[tile_offset(2, column, width) / 2])
                    .collect();
                assert!(
                    token.into_iter().all(half_is_nan),
                    "the NaN token's halves are NaN"
                );
            }
            eprintln!(
                "fp8-norm width={width} count={count} rows=equal halves=equal{}",
                if count > 2 { " nan_token=all-nan" } else { "" }
            );
        }
    }
}

/// **S2-2: the single token's gated activation with its per-token E4M3 form folded in is `SiluHalfFlat`
/// then `Fp8QuantizeHalf`, bit for bit** (TF-P02-104): over a card's feed-forward width of the pair, one
/// card's and the recurrence shard's, rows of ordinary values and a large outlier, then a row whose gate
/// holds a NaN (every half NaN in both), each folded row run twice in a row (the closing workgroup sets the
/// maximum and the counter back to zero, so the second run answers the first's bits and leaves zeros).
///
/// **Mutation caught:** a workgroup that announces itself before its halves land, a maximum met over one
/// workgroup's part, a closing count off by one (two closers or none), the words left non-zero, a NaN
/// dropped.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_gated_activations_fp8_form_is_the_activation_then_the_quantization_on_the_card() {
    use super::qwen::{SILU_FP8_GROUPS_ARGUMENT, SILU_FP8_TAIL_ARGUMENT, silu_half_arguments};
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let floats =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let upload = |runner: &mut DispatchRunner, bytes: &[u8]| {
        let mut buffer = runner
            .allocate_device(bytes.len() as u64)
            .expect("a buffer");
        buffer.write(0, bytes).expect("written");
        buffer
    };
    let words = upload(&mut runner, &[0_u8; 64]);
    for width in [8_704_usize, 17_408, 3_072] {
        for poisoned in [false, true] {
            let mut gate: Vec<f32> = (0..width)
                .map(|column| {
                    ((mix(7 + width as u64, column) % 20_001) as f32 - 10_000.0) / 1_500.0
                })
                .collect();
            let mut up: Vec<f32> = (0..width)
                .map(|column| {
                    ((mix(9 + width as u64, column) % 20_001) as f32 - 10_000.0) / 3_000.0
                })
                .collect();
            up[width / 3] = 2_000.0;
            if poisoned {
                gate[width - 5] = f32::NAN;
            }
            let gate = upload(&mut runner, &floats(&gate));
            let up = upload(&mut runner, &floats(&up));
            let groups = width.div_ceil(2_048) as u32;
            let activation = |half: &MemoryBuffer| Dispatch {
                program: Program::SiluHalfFlat,
                barrier: true,
                workgroups: groups,
                arguments: silu_half_arguments(half.va(), gate.va(), up.va(), width),
            };
            let two = upload(&mut runner, &vec![0_u8; width * 2]);
            runner
                .submit(&[
                    activation(&two),
                    Dispatch {
                        program: Program::Fp8QuantizeHalf,
                        barrier: true,
                        workgroups: 1,
                        arguments: vec![
                            (0, two.va()),
                            (8, (width / 32) as u64),
                            (12, (width / 32) as u64),
                            (16, 0),
                            (20, (width / 256) as u64),
                        ],
                    },
                ])
                .expect("the two programs run");
            let expected = read_halves(&two, width);
            for run in 0..2 {
                let one = upload(&mut runner, &vec![0_u8; width * 2]);
                let mut folded = activation(&one);
                folded.program = Program::SiluHalfFlatFp8;
                folded.arguments.extend([
                    (SILU_FP8_TAIL_ARGUMENT, words.va()),
                    (SILU_FP8_GROUPS_ARGUMENT, u64::from(groups)),
                ]);
                runner.submit(&[folded]).expect("the folded program runs");
                let written = read_halves(&one, width);
                let differing = expected
                    .iter()
                    .zip(&written)
                    .filter(|(a, b)| a != b && !(half_is_nan(**a) && half_is_nan(**b)))
                    .count();
                assert_eq!(differing, 0, "width {width} poisoned {poisoned} run {run}");
                if poisoned {
                    assert!(
                        written.iter().all(|bits| half_is_nan(*bits)),
                        "a NaN row is NaN"
                    );
                }
                let mut left = [0_u8; 8];
                words.read(0, &mut left).expect("read");
                assert_eq!(left, [0; 8], "the closing workgroup sets both words back");
            }
            eprintln!(
                "fp8-silu width={width} groups={groups} poisoned={poisoned} halves=equal runs=2 words=zero"
            );
        }
    }
}
