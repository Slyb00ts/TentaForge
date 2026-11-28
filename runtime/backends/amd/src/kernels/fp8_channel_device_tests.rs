// =============================================================================
// File: fp8_channel_device_tests.rs
// Description: The FP8 W8A8 programs on the card (TF-P02-139): the per-token activation quantizer held bit for bit to its definition in both layouts, every product shape's codes, scales, values and mirrors in their places on data the matrix unit sums exactly, and a row's bits the same at every width through the quantizer on random data, whatever the unit's own rounding; plus a diagnostic dump of the unit's sums.
// Example: cargo test --release -p tenta-backend-amd --lib fp8_channel_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::fp8_channel::{
    Fp8Plane, activation, product, product_value, quantize_token, record, tile_at,
};
use super::gemm::{HALF_LANE_ORDER, half_bits, reference_half_activation_tile};
use super::program::Dispatch;
use super::qwen::{DispatchRunner, GEMM_MXFP4_MIRROR_BF16};
use crate::memory::MemoryBuffer;

/// A splitmix64 stream: the inputs are a function of their seeds alone.
struct Stir(u64);

impl Stir {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / 16_777_216.0 - 0.5) * 2.0
    }

    /// A finite E4M3 code.
    fn code(&mut self) -> u8 {
        let code = (self.next() >> 56) as u8;
        if code & 0x7f == 0x7f {
            code & 0xf7
        } else {
            code
        }
    }
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("allocated");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn contents(buffer: &MemoryBuffer, bytes: usize) -> Vec<u8> {
    let mut read = vec![0u8; bytes];
    buffer.read(0, &mut read).expect("read back");
    read
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// The E4M3 tile of `tokens` rows of codes (padded to whole sixteen-token tiles with `+0`).
fn tile(codes: &[Vec<u8>], columns: usize) -> Vec<u8> {
    let mut bytes = vec![0_u8; codes.len().next_multiple_of(16) * columns];
    for (token, row) in codes.iter().enumerate() {
        for (column, code) in row.iter().enumerate() {
            bytes[tile_at(token, column, columns)] = *code;
        }
    }
    bytes
}

/// The BF16 exchange's rounding: the BF16 nearest `value`, ties to even, `0x7fc0` for every NaN.
fn bf16_bits(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Whether two answers are the same bits, every NaN one NaN.
fn same(left: f32, right: f32) -> bool {
    left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
}

/// What a product run left: `f32` rows (`tokens.max(16)` of `rows`) and the mirror's bytes.
struct Run {
    output: Vec<f32>,
    mirror: Vec<u8>,
}

/// **One product over a record already on the card**, the activation codes and scales given.
#[allow(clippy::too_many_arguments)]
fn run_product(
    runner: &mut DispatchRunner,
    plane: Fp8Plane,
    codes: &[Vec<u8>],
    scales: &[f32],
    residual: Option<&[f32]>,
    bf16_mirror: bool,
) -> Run {
    let tokens = codes.len();
    let held = tokens.max(16);
    let tile = upload(runner, &tile(codes, plane.columns));
    let mut padded = scales.to_vec();
    padded.resize(held, 1.0);
    let token_scales = upload(
        runner,
        &padded
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let output = upload(
        runner,
        &match residual {
            Some(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            None => vec![0xa5; held * plane.rows * 4],
        },
    );
    let mirror = upload(runner, &vec![0xa5; held * plane.rows * 4]);
    let mirror_rows = tokens as u64
        | if bf16_mirror {
            GEMM_MXFP4_MIRROR_BF16
        } else {
            0
        };
    let dispatch = product(
        plane,
        tile.va(),
        token_scales.va(),
        output.va(),
        plane.rows,
        tokens,
        residual.is_some(),
        mirror.va(),
        mirror_rows,
    )
    .expect("a width the products cover");
    runner.submit(&[dispatch]).expect("submitted");
    Run {
        output: floats(&contents(&output, held * plane.rows * 4)),
        mirror: contents(&mirror, held * plane.rows * 4),
    }
}

/// **An E4M3 code whose products with every other such code sum exactly in any order**: a magnitude
/// of one binade band (`2^-3` to `2^0` times `1 + m/8`) and a sign, so a product's bits span at most
/// eleven binades and sixteen of them and their accumulator stay inside every rounding the matrix unit
/// could make.
fn exact_code(stir: &mut Stir) -> u8 {
    (0x30 + (stir.next() % 24) as u8) | ((stir.next() as u8) & 0x80)
}

/// **Every product shape moves its codes, scales and results where the definition says**, on data
/// whose sums are exact in any order (so the matrix unit's own rounding cannot hide a wrong place):
/// a 256-row by 1,024-column record under row scales of a real plane's size, by 16 tokens (the
/// 32-row shape), 32 (the 64-row one over two tiles), 64 and 128 (the 64-by-64 one) and 256 (the
/// prompt product), each value checked, stored, added to a residual, and mirrored as `f32` rows
/// and as BF16 values. The random-code agreement with the exact-once model is printed beside it:
/// the unit's accumulation of a wide range of products is its own (§3 of the evidence note), which
/// [`every_width_answers_a_row_the_same_bits_through_the_quantizer`] holds to itself instead.
#[test]
#[ignore = "opens /dev/kfd"]
fn every_shape_puts_every_code_scale_and_value_where_the_definition_says() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let (rows, columns) = (256_usize, 1_024_usize);
    let mut stir = Stir(0x00f8_0001);
    let weights: Vec<Vec<u8>> = (0..rows)
        .map(|_| (0..columns).map(|_| exact_code(&mut stir)).collect())
        .collect();
    let row_scales: Vec<f32> = (0..rows)
        .map(|r| (stir.unit() + 1.5) * 2f32.powi(-((r % 7) as i32) - 6))
        .collect();
    let on_card = upload(&runner, &record(&weights, &row_scales));
    let plane = Fp8Plane {
        rows,
        columns,
        weights: on_card.va(),
    };
    let mut failures = 0_usize;
    for tokens in [16_usize, 32, 64, 128, 256] {
        let codes: Vec<Vec<u8>> = (0..tokens)
            .map(|_| (0..columns).map(|_| exact_code(&mut stir)).collect())
            .collect();
        let scales: Vec<f32> = (0..tokens).map(|_| stir.unit() + 2.0).collect();
        let residual: Vec<f32> = (0..tokens * rows).map(|_| stir.unit() * 4.0).collect();
        for (held, bf16_mirror) in [(None, false), (Some(&residual[..]), true)] {
            let run = run_product(&mut runner, plane, &codes, &scales, held, bf16_mirror);
            let mut wrong = 0_usize;
            for (t, token) in codes.iter().enumerate() {
                for r in 0..rows {
                    let value = product_value(&weights[r], token, row_scales[r], scales[t]);
                    let at = t * rows + r;
                    let want = held.map_or(value, |held| value + held[at]);
                    let mirrored = if bf16_mirror {
                        u16::from_le_bytes([run.mirror[2 * at], run.mirror[2 * at + 1]])
                            == bf16_bits(want)
                    } else {
                        same(floats(&run.mirror[4 * at..4 * at + 4])[0], want)
                    };
                    if !same(run.output[at], want) || !mirrored {
                        if wrong < 8 {
                            eprintln!(
                                "fp8-channel shape tokens={tokens} residual={} token {t} row {r}: {:e} against {want:e}, mirror right {mirrored}",
                                held.is_some(),
                                run.output[at]
                            );
                        }
                        wrong += 1;
                    }
                }
            }
            println!(
                "fp8-channel shape tokens={tokens} residual={} wrong={wrong}",
                held.is_some()
            );
            failures += wrong;
        }
    }
    // what the exact-once model reproduces of random codes, for the record
    let random: Vec<Vec<u8>> = (0..16)
        .map(|_| (0..columns).map(|_| stir.code()).collect())
        .collect();
    let random_weights: Vec<Vec<u8>> = (0..rows)
        .map(|_| (0..columns).map(|_| stir.code()).collect())
        .collect();
    let on_card = upload(&runner, &record(&random_weights, &vec![1.0; rows]));
    let random_plane = Fp8Plane {
        weights: on_card.va(),
        ..plane
    };
    let run = run_product(&mut runner, random_plane, &random, &[1.0; 16], None, false);
    let agreeing = (0..16 * rows)
        .filter(|at| {
            same(
                run.output[*at],
                product_value(&random_weights[at % rows], &random[at / rows], 1.0, 1.0),
            )
        })
        .count();
    println!(
        "fp8-channel random codes: the exact-once model reproduces {agreeing} of {} values",
        16 * rows
    );
    assert_eq!(
        failures, 0,
        "every code, scale, value and mirror in its place"
    );
}

/// Token `token`'s row of `width` values, a function of the token alone: ordinary values, signed
/// zeros, tiny values, half-precision extremes, an outlier in some tokens; token 3 all zeros, token 5
/// one NaN, token 6 one infinity.
fn token_row(token: usize, width: usize) -> Vec<f32> {
    let mut stir = Stir(0x00f8_1000 + token as u64 * 7_919 + width as u64);
    let outlier = (stir.next() as usize) % width;
    let mut row: Vec<f32> = (0..width)
        .map(|column| {
            if token == 3 {
                return 0.0;
            }
            let draw = stir.next();
            let value = match draw % 64 {
                0 => 0.0,
                1 => -0.0,
                2 => ((draw >> 8) % 1_000) as f32 * 1.0e-7,
                3 => 6.0e4 * stir.unit(),
                _ => stir.unit() * 2.5,
            };
            if token % 4 == 1 && column == outlier {
                value + 900.0
            } else {
                value
            }
        })
        .collect();
    match token {
        5 => row[width / 3] = f32::NAN,
        6 => row[width / 5] = f32::INFINITY,
        _ => {}
    }
    // the halves the engine holds
    row.iter()
        .map(|value| {
            if value.is_nan() {
                f32::NAN
            } else {
                half_to_f32(half_bits(*value))
            }
        })
        .collect()
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        0x1f if mantissa == 0.0 => f32::INFINITY,
        0x1f => f32::NAN,
        _ => (1024.0 + mantissa) * 2f32.powi(exponent - 25),
    }
}

/// The halves of `rows`: the row layout (a token's values one after another, eight at a time in
/// `HALF_LANE_ORDER`) or the pass's sixteen-token tile.
fn halves(rows: &[Vec<f32>], width: usize, tiled: bool) -> Vec<u8> {
    let half = |value: f32| {
        if value.is_nan() {
            0x7e00
        } else {
            half_bits(value)
        }
    };
    if tiled {
        let mut padded = rows.to_vec();
        padded.resize(rows.len().next_multiple_of(16), vec![0.0; width]);
        let mut bytes = reference_half_activation_tile(&padded, width).expect("whole groups");
        // a NaN the tile's builder does not carry: written at its place
        for (token, values) in rows.iter().enumerate() {
            for (column, value) in values.iter().enumerate() {
                if value.is_nan() {
                    let steps = width / 256;
                    let tile = ((token / 16 * steps + column / 256) * 8 + (column % 256) / 32) * 2
                        + (column % 32) / 16;
                    let lane = 16 * ((column % 16) / 8) + token % 16;
                    let at = tile * 512 + lane * 16 + HALF_LANE_ORDER[column % 8] * 2;
                    bytes[at..at + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
                }
            }
        }
        bytes
    } else {
        let mut bytes = vec![0_u8; rows.len() * width * 2];
        for (token, values) in rows.iter().enumerate() {
            for (column, value) in values.iter().enumerate() {
                let at = token * width * 2 + column / 8 * 16 + HALF_LANE_ORDER[column % 8] * 2;
                bytes[at..at + 2].copy_from_slice(&half(*value).to_le_bytes());
            }
        }
        bytes
    }
}

/// **The activation quantizer answers the definition's scale and codes for every token**, in the
/// row layout (1 to 8 tokens: a single step and a batched step's flat rows) and in tiles of 16 to 256
/// tokens, over the widths the FP8 planes read (the hidden row, the attention and recurrence outputs,
/// the feed-forward row): a zero row takes the floor, a NaN row is NaN alone, an infinite row answers
/// `x / inf`, and a token's codes and scale are the same in every layout and pass.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_activation_quantizer_answers_the_definition_in_every_layout_and_pass() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut failures = 0_usize;
    for width in [5_120, 6_144, 17_408] {
        for (tokens, tiled) in [(1, false), (8, false), (16, true), (64, true), (256, true)] {
            let rows: Vec<Vec<f32>> = (0..tokens).map(|t| token_row(t, width)).collect();
            let input = upload(&runner, &halves(&rows, width, tiled));
            let held = tokens.max(16);
            let codes = upload(&runner, &vec![0xa5; held * width]);
            let scales = upload(&runner, &vec![0xa5; held * 4]);
            runner
                .submit(&[activation(
                    input.va(),
                    tokens,
                    width,
                    tiled,
                    codes.va(),
                    scales.va(),
                )])
                .expect("submitted");
            let read_codes = contents(&codes, held * width);
            let read_scales = floats(&contents(&scales, held * 4));
            let mut wrong = 0_usize;
            for (t, row) in rows.iter().enumerate() {
                let (scale, want) = quantize_token(row);
                if !same(read_scales[t], scale) {
                    eprintln!(
                        "fp8-channel activation width={width} tokens={tokens} token {t}: scale {:e} against {scale:e}",
                        read_scales[t]
                    );
                    wrong += 1;
                }
                for (column, code) in want.iter().enumerate() {
                    let got = read_codes[tile_at(t, column, width)];
                    let nan = |c: u8| c & 0x7f == 0x7f;
                    if got != *code && !(nan(got) && nan(*code)) {
                        if wrong < 8 {
                            eprintln!(
                                "fp8-channel activation width={width} tokens={tokens} token {t} column {column} value {:e}: code {got:#04x} against {code:#04x}",
                                row[column]
                            );
                        }
                        wrong += 1;
                    }
                }
            }
            println!(
                "fp8-channel activation width={width} tokens={tokens} tiled={tiled} wrong={wrong}"
            );
            failures += wrong;
        }
    }
    assert_eq!(failures, 0, "every scale and code");
}

/// **A row's bits are the same at every width, through the quantizer** (the one-path rule on the
/// card, whatever the matrix unit's rounding): a 512-row by 5,120-column record of random codes
/// under scales of a real plane's size, and a 256-row record at the feed-forward down's 17,408
/// columns, by passes of 1 (a single step, its row layout), 16, 32, 64 and 256 tokens (tiles), each
/// token's row a function of the token alone, quantized on the card and multiplied, added to a
/// residual a function of (token, row) alone and mirrored as BF16. Every token's row and mirror are
/// the bits the first pass that held it answered; a single step stores its own token alone; and the
/// values are printed as one digest a pass (the architecture's pin) with the exact-once model's
/// agreement beside them.
/// **The values of every pass of [`every_width_answers_a_row_the_same_bits_through_the_quantizer`] on
/// gfx1201**, as an FNV-1a digest of the output words token by token (rows, columns, tokens,
/// digest): the architecture's golden (bits are equal within an architecture, not across). Frozen
/// from finite rows: the residual is finite and every token but the NaN and infinite ones answers
/// numbers, so a moved product, tile, order or epilogue moves a digest.
const GFX1201_WIDTH_DIGESTS: [(usize, usize, usize, u64); 10] = [
    (512, 5_120, 1, 0xeb52_a127_2cea_86c6),
    (512, 5_120, 16, 0xef1b_5166_828f_03cb),
    (512, 5_120, 32, 0x457d_7954_b4be_9dc6),
    (512, 5_120, 64, 0x1266_856c_c442_8a46),
    (512, 5_120, 256, 0xa414_eb7d_d7a8_3a25),
    (256, 17_408, 1, 0x0ff4_a84c_02c6_b000),
    (256, 17_408, 16, 0xa4b6_0708_73ee_cebf),
    (256, 17_408, 32, 0xa03a_005a_15fe_1924),
    (256, 17_408, 64, 0xe894_5349_096e_cdde),
    (256, 17_408, 256, 0x4520_aa74_9b4c_751e),
];

#[test]
#[ignore = "opens /dev/kfd"]
fn every_width_answers_a_row_the_same_bits_through_the_quantizer() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut failures = 0_usize;
    for (rows, columns) in [(512_usize, 5_120_usize), (256, 17_408)] {
        let mut stir = Stir(0x00f8_2000 + columns as u64);
        let weights: Vec<Vec<u8>> = (0..rows)
            .map(|_| (0..columns).map(|_| stir.code()).collect())
            .collect();
        let row_scales: Vec<f32> = (0..rows)
            .map(|r| (stir.unit() + 1.5) * 2f32.powi(-((r % 7) as i32) - 6))
            .collect();
        let on_card = upload(&runner, &record(&weights, &row_scales));
        let plane = Fp8Plane {
            rows,
            columns,
            weights: on_card.va(),
        };
        // what the card answered each token's row and mirror in the first pass that held it
        let mut first: Vec<(Vec<u32>, Vec<u8>)> = Vec::new();
        for tokens in [1_usize, 16, 32, 64, 256] {
            let values: Vec<Vec<f32>> = (0..tokens).map(|t| token_row(t, columns)).collect();
            let tiled = tokens > 1;
            let held = tokens.max(16);
            let input = upload(&runner, &halves(&values, columns, tiled));
            let codes = upload(&runner, &vec![0; held * columns]);
            let scales = upload(&runner, &vec![0; held * 4]);
            let residual: Vec<f32> = (0..held * rows)
                .map(|at| Stir(0x00f8_5000 + at as u64).unit() * 4.0)
                .collect();
            let output = upload(
                &runner,
                &residual
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            let mirror = upload(&runner, &vec![0xa5; held * rows * 2]);
            let quantize = activation(input.va(), tokens, columns, tiled, codes.va(), scales.va());
            let multiply: Dispatch = product(
                plane,
                codes.va(),
                scales.va(),
                output.va(),
                rows,
                tokens,
                true,
                mirror.va(),
                tokens as u64 | GEMM_MXFP4_MIRROR_BF16,
            )
            .expect("a width the products cover");
            runner.submit(&[quantize, multiply]).expect("submitted");
            let got = floats(&contents(&output, held * rows * 4));
            let mirrored = contents(&mirror, held * rows * 2);
            let mut moved = 0_usize;
            let mut agreeing = 0_usize;
            let mut digest = 0xcbf2_9ce4_8422_2325_u64;
            for (t, row) in values.iter().enumerate() {
                let card: Vec<u32> = (0..rows).map(|r| got[t * rows + r].to_bits()).collect();
                let card_mirror = mirrored[2 * t * rows..2 * (t + 1) * rows].to_vec();
                for word in &card {
                    digest = (digest ^ u64::from(*word)).wrapping_mul(0x0100_0000_01b3);
                }
                for (r, bits) in card.iter().enumerate() {
                    if bf16_bits(f32::from_bits(*bits))
                        != u16::from_le_bytes([card_mirror[2 * r], card_mirror[2 * r + 1]])
                    {
                        moved += 1;
                    }
                }
                let (scale, token_codes) = quantize_token(row);
                agreeing += (0..rows)
                    .filter(|r| {
                        let value =
                            product_value(&weights[*r], &token_codes, row_scales[*r], scale);
                        same(f32::from_bits(card[*r]), value + residual[t * rows + r])
                    })
                    .count();
                if t < first.len() {
                    if first[t] != (card.clone(), card_mirror.clone()) {
                        moved += 1;
                        if moved < 4 {
                            eprintln!(
                                "fp8-channel width {rows}x{columns} tokens={tokens}: token {t}'s row is not the first pass's"
                            );
                        }
                    }
                } else {
                    first.push((card, card_mirror));
                }
            }
            // a single step stores its own token alone
            if tokens == 1 {
                for at in rows..16 * rows {
                    if got[at].to_bits() != residual[at].to_bits() {
                        eprintln!("fp8-channel width single step wrote past its token at {at}");
                        moved += 1;
                        break;
                    }
                }
            }
            println!(
                "fp8-channel width {rows}x{columns} tokens={tokens} moved={moved} digest={digest:016x} exact-once-agreeing={agreeing}/{}",
                tokens * rows
            );
            failures += moved;
            // **gfx1201's pin** (window a49-fp8k 3, 2026-11-13): the card's values of this pass, frozen
            let pinned = GFX1201_WIDTH_DIGESTS
                .iter()
                .find(|(r, c, t, _)| (*r, *c, *t) == (rows, columns, tokens))
                .map(|(_, _, _, digest)| *digest);
            if pinned != Some(digest) {
                eprintln!(
                    "fp8-channel width {rows}x{columns} tokens={tokens}: digest {digest:016x} against the pin {pinned:x?}"
                );
                failures += 1;
            }
        }
    }
    assert_eq!(
        failures, 0,
        "every token's row and mirror the same bits at every width"
    );
}

/// **The matrix unit's sums, dumped for analysis** (diagnostic, TF-P02-139): the narrow product over
/// a 128-row by 512-column record (row and token scales 1.0) by 16 tokens, in runs whose rows and
/// tokens are nonzero in one sixteen-value group (one instruction from `+0`), in two (one into its
/// accumulator), in one group of small integers and two large products (rounding cases), and in all
/// 32 (random codes). Every run writes its codes and the card's values to
/// `fp8-channel-dump/<run>.bin` under the working directory (row codes, token codes, then the `f32`
/// values token-major) for an offline fit of the unit's order and rounding; nothing is asserted.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_matrix_units_sums_are_dumped_for_analysis() {
    let directory = std::path::PathBuf::from("fp8-channel-dump");
    std::fs::create_dir_all(&directory).expect("the dump directory");
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let (rows, columns, tokens) = (128_usize, 512_usize, 16_usize);
    let mut stir = Stir(0x00f8_4000);
    let runs: [(&str, u8); 5] = [
        ("one-group", 0),
        ("two-groups", 1),
        ("small-integers", 2),
        ("all-groups", 3),
        ("one-group-wide", 4),
    ];
    for (name, kind) in runs {
        let code = |position: usize, stir: &mut Stir| -> u8 {
            let group = position / 16;
            match kind {
                0 | 4 if group != 0 => 0,
                1 if group > 1 => 0,
                2 if group != 0 => 0,
                // small integers 1..=8 with a sign, exact in every order, beside
                // two products of 448 at a random position
                2 => {
                    let small = [0x38_u8, 0x40, 0x44, 0x48, 0x4a, 0x4c, 0x4e, 0x50]
                        [(stir.next() % 8) as usize];
                    let signed = if stir.next() & 1 == 0 {
                        small
                    } else {
                        small | 0x80
                    };
                    if position % 16 < 2 {
                        0x7e | (signed & 0x80)
                    } else {
                        signed
                    }
                }
                // codes of one binade band, so the products are of one magnitude
                4 => exact_code(stir),
                _ => stir.code(),
            }
        };
        let weights: Vec<Vec<u8>> = (0..rows)
            .map(|_| (0..columns).map(|c| code(c, &mut stir)).collect())
            .collect();
        let activations: Vec<Vec<u8>> = (0..tokens)
            .map(|_| (0..columns).map(|c| code(c, &mut stir)).collect())
            .collect();
        let on_card = upload(&runner, &record(&weights, &vec![1.0; rows]));
        let plane = Fp8Plane {
            rows,
            columns,
            weights: on_card.va(),
        };
        let run = run_product(
            &mut runner,
            plane,
            &activations,
            &vec![1.0; tokens],
            None,
            false,
        );
        let mut bytes = Vec::new();
        for row in &weights {
            bytes.extend_from_slice(row);
        }
        for token in &activations {
            bytes.extend_from_slice(token);
        }
        for value in &run.output[..tokens * rows] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(directory.join(format!("{name}.bin")), bytes).expect("dumped");
        let same_as_definition = (0..tokens * rows)
            .filter(|at| {
                same(
                    run.output[*at],
                    product_value(&weights[at % rows], &activations[at / rows], 1.0, 1.0),
                )
            })
            .count();
        println!(
            "fp8-channel dump {name}: {same_as_definition} of {} values the definition's",
            tokens * rows
        );
    }
}

/// **A pair's halves of a row quantize as one card's whole row, on the card** (TF-P02-139, owner
/// decision of 2026-11-13): each half's maxima by `Fp8ChannelMaximum` into a buffer of two ranks,
/// then each half quantized under the gathered maxima — every token's scale and every code the
/// whole row's, at the feed-forward down's 17,408 columns (8,704 a card) and the mixer output's
/// 6,144 (3,072 a card), in the row layout and in tiles.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_pairs_halves_quantize_as_one_cards_whole_row() {
    use super::fp8_channel::{activation_gathered, maximum};
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut failures = 0_usize;
    for width in [17_408_usize, 6_144] {
        let half = width / 2;
        for (tokens, tiled) in [(1_usize, false), (16, true), (64, true), (256, true)] {
            let rows: Vec<Vec<f32>> = (0..tokens).map(|t| token_row(t, width)).collect();
            let held = tokens.max(16);
            let maxima = upload(&runner, &vec![0xa5; 2 * 1024 * 4]);
            let stride = 1024 * 4;
            let parts: Vec<Vec<Vec<f32>>> = (0..2)
                .map(|rank| {
                    rows.iter()
                        .map(|row| row[rank * half..(rank + 1) * half].to_vec())
                        .collect()
                })
                .collect();
            let inputs: Vec<MemoryBuffer> = parts
                .iter()
                .map(|part| upload(&runner, &halves(part, half, tiled)))
                .collect();
            let plan: Vec<Dispatch> = (0..2)
                .map(|rank| {
                    maximum(
                        inputs[rank].va(),
                        tokens,
                        half,
                        tiled,
                        maxima.va() + (rank * stride) as u64,
                        0,
                    )
                })
                .collect();
            runner.submit(&plan).expect("submitted");
            for (rank, input) in inputs.iter().enumerate() {
                let codes = upload(&runner, &vec![0xa5; held * half]);
                let scales = upload(&runner, &vec![0xa5; held * 4]);
                runner
                    .submit(&[activation_gathered(
                        input.va(),
                        tokens,
                        half,
                        tiled,
                        (codes.va(), scales.va()),
                        (maxima.va(), 2, stride as u32),
                    )])
                    .expect("submitted");
                let read_codes = contents(&codes, held * half);
                let read_scales = floats(&contents(&scales, held * 4));
                for (t, row) in rows.iter().enumerate() {
                    let (scale, want) = quantize_token(row);
                    if !same(read_scales[t], scale) {
                        failures += 1;
                    }
                    for column in 0..half {
                        let got = read_codes[tile_at(t, column, half)];
                        let code = want[rank * half + column];
                        let nan = |c: u8| c & 0x7f == 0x7f;
                        if got != code && !(nan(got) && nan(code)) {
                            failures += 1;
                        }
                    }
                }
            }
            println!("fp8-channel pair halves width={width} tokens={tokens} failures={failures}");
        }
    }
    assert_eq!(failures, 0, "every scale and code the whole row's");
}

/// **Designed sums for the matrix unit's rounding, dumped** (diagnostic, TF-P02-139): a 128-row
/// record whose group 0 of row `r` is sixteen chosen E4M3 values and whose tokens are `1.0` at every
/// one of the sixteen positions times `2^e` (token `t`'s `e` from a table), so each value is the
/// unit's sum of the row's sixteen codes scaled: a large value and a small one at chosen positions
/// and gaps, three values, and runs of one value. Group 1 holds the same row again for the
/// accumulator's chain (run `chained`). Written to `fp8-channel-dump/designed-<run>.bin` as the
/// other dump; nothing is asserted.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_matrix_units_designed_sums_are_dumped() {
    let directory = std::path::PathBuf::from("fp8-channel-dump");
    std::fs::create_dir_all(&directory).expect("the dump directory");
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let (rows, columns, tokens) = (128_usize, 512_usize, 16_usize);
    let mut stir = Stir(0x00f8_6000);
    for run in 0..5_u8 {
        let weights: Vec<Vec<u8>> = (0..rows)
            .map(|r| {
                let mut row = vec![0_u8; columns];
                let group: Vec<u8> = match (run, r % 4) {
                    // a large value at position r % 16 and a small one at (r / 16) % 16 of a gap of
                    // r / 4 binades (codes of exponent fields 15 and lower)
                    (0, _) => {
                        let mut g = [0_u8; 16];
                        let big = r % 16;
                        let small = (big + 1 + (r / 16) % 15) % 16;
                        g[big] = 0x70 | (r as u8 & 7);
                        g[small] = (((15 - (r / 8) % 15) as u8) << 3 | (stir.next() as u8 & 7))
                            | if r % 3 == 0 { 0x80 } else { 0 };
                        g.to_vec()
                    }
                    // three values: large, its negative minus a little, a small remainder
                    (1, _) => {
                        let mut g = [0_u8; 16];
                        g[r % 16] = 0x76;
                        g[(r + 5) % 16] = 0xf5;
                        g[(r + 9) % 16] = (stir.next() as u8) & 0x3f;
                        g.to_vec()
                    }
                    // 448 at position 0 and one or two small values elsewhere (run 4)
                    (4, _) => {
                        let mut g = [0_u8; 16];
                        g[0] = 0x7e;
                        let j = 1 + r % 15;
                        g[j] = (stir.code() & 0x7f) | if r % 2 == 0 { 0x80 } else { 0 };
                        if r % 5 == 0 {
                            g[1 + (j + 6) % 15] = stir.code();
                        }
                        g.to_vec()
                    }
                    // random codes, chained over two groups in run 3
                    _ => (0..16).map(|_| stir.code()).collect(),
                };
                row[..16].copy_from_slice(&group);
                if run == 3 {
                    let again: Vec<u8> = (0..16).map(|_| stir.code()).collect();
                    row[16..32].copy_from_slice(&again);
                }
                row
            })
            .collect();
        // token t: 1.0 times 2^(t - 8) at every position of both groups (codes 0x00 + exponent); in
        // run 4, 448 at position 0 and at every other position one binade of a sweep from 2^-9 (a
        // span of up to 35 binades against the large value)
        let activations: Vec<Vec<u8>> = (0..tokens)
            .map(|t| {
                let mut row = vec![0_u8; columns];
                if run == 4 {
                    row[0] = 0x7e;
                    for (k, code) in row[1..16].iter_mut().enumerate() {
                        *code = if t == 0 {
                            0x01
                        } else {
                            ((((t + k) % 15) as u8) << 3) | (t as u8 & 7)
                        };
                    }
                } else {
                    let code = ((t as u8 % 15) + 1) << 3;
                    row[..32].fill(code);
                }
                row
            })
            .collect();
        let on_card = upload(&runner, &record(&weights, &vec![1.0; rows]));
        let plane = Fp8Plane {
            rows,
            columns,
            weights: on_card.va(),
        };
        let out = run_product(
            &mut runner,
            plane,
            &activations,
            &vec![1.0; tokens],
            None,
            false,
        );
        let mut bytes = Vec::new();
        for row in &weights {
            bytes.extend_from_slice(row);
        }
        for token in &activations {
            bytes.extend_from_slice(token);
        }
        for value in &out.output[..tokens * rows] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(directory.join(format!("designed-{run}.bin")), bytes).expect("dumped");
        println!("fp8-channel designed dump {run} written");
    }
}
