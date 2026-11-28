// =============================================================================
// File: tests.rs
// Description: The FP8 channel programs run on the wave interpreter and held bit for bit to the module's definition: the activation quantizer over both layouts and adversarial rows, the prompt product and every narrow shape over a code-199 record, the residual, the stored tokens and the mirror.
// Example: cargo test -p tenta-kernel-forge --release fp8_channel
// =============================================================================

use super::super::wave::{Grid, f32_to_e4m3, fp8_wmma_element, propagating_extreme};
use super::{FLOOR, NarrowShape, R32_T16, R64_T16, R64_T64};

/// A deterministic stream of 64-bit draws.
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

/// **The token's scale and codes by the module's definition**: `a = max |x|` (a NaN propagates),
/// `s = max(a / 448, FLOOR)`, `q = e4m3(min(max(x / s, -448), 448))`, every division the IEEE one.
pub(super) fn quantize_token(row: &[f32]) -> (f32, Vec<u8>) {
    let maximum = row.iter().fold(0_u32, |held, value| {
        propagating_extreme(value.to_bits() & 0x7fff_ffff, held, true)
    });
    let scale = f32::from_bits(propagating_extreme(
        (f32::from_bits(maximum) / 448.0).to_bits(),
        FLOOR.to_bits(),
        true,
    ));
    let codes = row
        .iter()
        .map(|value| {
            let quotient = (value / scale).to_bits();
            let low = propagating_extreme(quotient, (-448.0f32).to_bits(), true);
            f32_to_e4m3(propagating_extreme(low, 448.0f32.to_bits(), false))
        })
        .collect();
    (scale, codes)
}

/// **One output of the product by the module's definition**: one accumulator from `+0` over the
/// sixteen-value groups in ascending order, then `(acc · row scale) · token scale`.
pub(super) fn product_value(weights: &[u8], activations: &[u8], row: f32, token: f32) -> f32 {
    let mut acc = 0_u32;
    for (left, right) in weights
        .as_chunks::<16>()
        .0
        .iter()
        .zip(activations.as_chunks::<16>().0)
    {
        acc = fp8_wmma_element(left, right, acc);
    }
    (f32::from_bits(acc) * row) * token
}

/// The half-precision bits of `value`, nearest even.
fn half(value: f32) -> u16 {
    super::super::lane::f64_to_f16(f64::from(value))
}

/// The value of half-precision bits.
fn widen(bits: u16) -> f32 {
    super::super::lane::f16_to_f32(bits)
}

/// **The code-199 record of a plane** (rows a multiple of 128): rows in groups of 32, step-major,
/// 256 codes a row and step, then one `f32` scale a stored row.
fn record(codes: &[Vec<u8>], scales: &[f32]) -> Vec<u8> {
    let (rows, columns) = (codes.len(), codes[0].len());
    let steps = columns / 256;
    let mut bytes = vec![0_u8; rows * columns + 4 * rows];
    for (r, row) in codes.iter().enumerate() {
        for (c, code) in row.iter().enumerate() {
            bytes[(r / 32) * steps * 8192 + (c / 256) * 8192 + (r % 32) * 256 + c % 256] = *code;
        }
    }
    for (r, scale) in scales.iter().enumerate() {
        let at = rows * columns + 4 * r;
        bytes[at..at + 4].copy_from_slice(&scale.to_le_bytes());
    }
    bytes
}

/// **The E4M3 tile the products read** of `tokens` rows of codes: 256 bytes a sixteen-token by
/// sixteen-value tile, lane `l` byte `b` the code of token `l % 16` at value `8 (l / 16) + b`.
fn tile(codes: &[Vec<u8>]) -> Vec<u8> {
    let (tokens, columns) = (codes.len(), codes[0].len());
    let groups = columns / 16;
    let mut bytes = vec![0_u8; tokens.next_multiple_of(16) * columns];
    for (t, row) in codes.iter().enumerate() {
        for (k, code) in row.iter().enumerate() {
            let at =
                ((t / 16) * groups + k / 16) * 256 + ((t % 16) + 16 * ((k % 16) / 8)) * 8 + k % 8;
            bytes[at] = *code;
        }
    }
    bytes
}

/// The BF16 bits of `value`, nearest even, every NaN `0x7fc0` (the exchange's rounding).
fn bf16(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn put(memory: &mut [u8], at: usize, word: u64) {
    memory[at..at + 8].copy_from_slice(&word.to_le_bytes());
}

fn word(memory: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(memory[at..at + 4].try_into().unwrap())
}

/// Rows of activations meant to reach every rule: ordinary values, values past E4M3's range
/// under the scale (none: the maximum maps to 448), tiny ones, ties, a zero row, a NaN row and an
/// infinite one.
fn activation_rows(tokens: usize, columns: usize, draw: &mut Draw) -> Vec<Vec<f32>> {
    (0..tokens)
        .map(|t| {
            let mut row: Vec<f32> = (0..columns)
                .map(|c| {
                    let unit = draw.unit();
                    let value = match (c * 7 + t) % 23 {
                        0 => 0.0,
                        1 => unit * 6.0e4,
                        2 => unit * 6.0e-8,
                        3 => -0.0,
                        _ => unit * (1u32 << ((c + t) % 9)) as f32,
                    };
                    widen(half(value))
                })
                .collect();
            match t % 8 {
                3 => row.iter_mut().for_each(|value| *value = 0.0),
                5 => row[(t * 31) % columns] = f32::NAN,
                6 => row[(t * 17) % columns] = f32::INFINITY,
                _ => {}
            }
            row
        })
        .collect()
}

/// The half-precision activation in the row layout (a token's values one after another).
/// Within every eight values the halves stand in `HALF_LANE_ORDER` (0 2 1 3 4 6 5 7), as in the tile.
fn row_layout(rows: &[Vec<f32>]) -> Vec<u8> {
    const ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
    rows.iter()
        .flat_map(|row| {
            (0..row.len()).flat_map(move |position| {
                half(row[8 * (position / 8) + ORDER[position % 8]]).to_le_bytes()
            })
        })
        .collect()
}

/// The half-precision activation in the tile layout (`gemm::reference_half_activation_tile`).
fn tile_layout(rows: &[Vec<f32>]) -> Vec<u8> {
    const ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
    let columns = rows[0].len();
    let superblocks = columns / 256;
    let mut bytes = vec![0_u8; rows.len().next_multiple_of(16) * columns * 2];
    for (token, values) in rows.iter().enumerate() {
        let (group, within) = (token / 16, token % 16);
        for superblock in 0..superblocks {
            for sub in 0..8 {
                for step in 0..2 {
                    let tile = ((group * superblocks + superblock) * 8 + sub) * 2 + step;
                    for slot in 0..16 {
                        let lane = slot / 8 * 16 + within;
                        let column = superblock * 256 + sub * 32 + step * 16 + slot;
                        let offset = tile * 512 + lane * 16 + ORDER[slot % 8] * 2;
                        bytes[offset..offset + 2]
                            .copy_from_slice(&half(values[column]).to_le_bytes());
                    }
                }
            }
        }
    }
    bytes
}

/// **The activation quantizer answers the definition's scale and codes for every token, in both
/// layouts**: ordinary rows, a zero row (the floor), a row with a NaN (its scale and every code NaN,
/// no other token moved), a row with an infinity, signed zeros and half-precision subnormals.
#[test]
fn the_activation_quantizer_answers_the_definition_in_both_layouts() {
    const COLUMNS: usize = 768;
    const TOKENS: usize = 32;
    let mut draw = Draw(0x9e37_79b9_7f4a_7c15);
    let rows = activation_rows(TOKENS, COLUMNS, &mut draw);
    let expected: Vec<(f32, Vec<u8>)> = rows.iter().map(|row| quantize_token(row)).collect();
    assert!(expected[3].0 == FLOOR && expected[3].1.iter().all(|code| *code & 0x7f == 0));
    assert!(expected[5].0.is_nan() && expected[5].1.iter().all(|code| *code & 0x7f == 0x7f));
    let codes: Vec<Vec<u8>> = expected.iter().map(|(_, codes)| codes.clone()).collect();
    let want_tile = tile(&codes);
    for layout in [0_u64, 1] {
        let source = if layout == 0 {
            row_layout(&rows)
        } else {
            tile_layout(&rows)
        };
        let (input, out, scales) = (4096, 4096 + source.len(), 4096 + 2 * source.len());
        let mut memory = vec![0_u8; scales + 4 * TOKENS + 64];
        memory[input..input + source.len()].copy_from_slice(&source);
        put(&mut memory, 0x00, input as u64);
        put(
            &mut memory,
            0x08,
            (TOKENS * COLUMNS / 32) as u64 | ((COLUMNS as u64 / 32) << 32),
        );
        put(&mut memory, 0x10, layout | ((COLUMNS as u64 / 256) << 32));
        put(&mut memory, 0x18, out as u64);
        put(&mut memory, 0x20, scales as u64);
        let mut grid = Grid::new(memory);
        grid.stale = 0x7fc0_0000;
        grid.dispatch(&super::write_activation(), 256, TOKENS as u32, 0);
        for (t, (scale, _)) in expected.iter().enumerate() {
            assert_eq!(
                word(&grid.memory, scales + 4 * t),
                scale.to_bits(),
                "layout {layout} token {t}'s scale"
            );
        }
        assert_eq!(
            &grid.memory[out..out + want_tile.len()],
            &want_tile[..],
            "layout {layout}: the codes"
        );
    }
}

/// A plane of `rows` rows by `columns` columns of codes (never NaN, as the converter guarantees)
/// and its finite scales.
fn plane(rows: usize, columns: usize, draw: &mut Draw) -> (Vec<Vec<u8>>, Vec<f32>) {
    let codes = (0..rows)
        .map(|r| {
            (0..columns)
                .map(|c| {
                    let code = (draw.next() >> 56) as u8;
                    match (r + 3 * c) % 41 {
                        0 => 0x7e,
                        1 => 0xfe,
                        _ if code & 0x7f == 0x7f => code & 0xf7,
                        _ => code,
                    }
                })
                .collect()
        })
        .collect();
    let scales = (0..rows)
        .map(|r| (draw.unit() + 0.75) * 2f32.powi((r % 13) as i32 - 9))
        .collect();
    (codes, scales)
}

/// Token codes and scales of the definition, from adversarial activation rows.
fn tokens(count: usize, columns: usize, draw: &mut Draw) -> (Vec<Vec<u8>>, Vec<f32>) {
    let rows = activation_rows(count, columns, draw);
    let quantized: Vec<(f32, Vec<u8>)> = rows.iter().map(|row| quantize_token(row)).collect();
    (
        quantized.iter().map(|(_, codes)| codes.clone()).collect(),
        quantized.iter().map(|(scale, _)| *scale).collect(),
    )
}

/// One run of a product program over a plane and tokens, with the residual and the mirror; the
/// output and mirror as `f32` words (the mirror as BF16 halves under `bf16`).
#[allow(clippy::too_many_arguments)]
fn run_product(
    source: &str,
    threads: usize,
    rows_a_group: usize,
    tokens_a_group: usize,
    plane: &(Vec<Vec<u8>>, Vec<f32>),
    activations: &(Vec<Vec<u8>>, Vec<f32>),
    residual: &[f32],
    stored: usize,
    bf16_mirror: bool,
) -> (Vec<u32>, Vec<u8>) {
    let (rows, columns) = (plane.0.len(), plane.0[0].len());
    let count = activations.0.len();
    let weights = record(&plane.0, &plane.1);
    let act = tile(&activations.0);
    let stride = rows;
    let (w, a, ts, o, m) = (
        4096,
        4096 + weights.len(),
        4096 + weights.len() + act.len(),
        4096 + weights.len() + act.len() + 4 * count,
        4096 + weights.len() + act.len() + 4 * count + 4 * count * stride,
    );
    let mut memory = vec![0_u8; m + 4 * count * stride + 64];
    memory[w..w + weights.len()].copy_from_slice(&weights);
    memory[a..a + act.len()].copy_from_slice(&act);
    for (t, scale) in activations.1.iter().enumerate() {
        memory[ts + 4 * t..ts + 4 * t + 4].copy_from_slice(&scale.to_le_bytes());
    }
    for (at, value) in residual.iter().enumerate() {
        memory[o + 4 * at..o + 4 * at + 4].copy_from_slice(&value.to_le_bytes());
    }
    let tiles = count / tokens_a_group;
    put(&mut memory, 0x00, o as u64);
    put(&mut memory, 0x08, w as u64);
    put(&mut memory, 0x10, a as u64);
    put(
        &mut memory,
        0x18,
        (columns as u64 / 256) | ((stride as u64) << 32),
    );
    put(
        &mut memory,
        0x20,
        u64::from(tiles.trailing_zeros()) | (((tiles - 1) as u64) << 32),
    );
    put(&mut memory, super::TOKEN_SCALES_ARGUMENT, ts as u64);
    put(
        &mut memory,
        super::ROW_SCALES_ARGUMENT,
        (w + rows * columns) as u64,
    );
    put(
        &mut memory,
        super::ACCUMULATE_ARGUMENT,
        u64::from(!residual.is_empty()),
    );
    let mirror_rows = count as u64
        | if bf16_mirror {
            u64::from(super::super::gemm_mxfp4::MIRROR_BF16)
        } else {
            0
        };
    put(
        &mut memory,
        super::MIRROR_ROWS_ARGUMENT - 4,
        mirror_rows << 32,
    );
    put(&mut memory, super::MIRROR_ARGUMENT, m as u64);
    put(&mut memory, super::GROUP_SHIFT_ARGUMENT, 5);
    put(&mut memory, super::STORED_TOKENS_ARGUMENT, stored as u64);
    let mut grid = Grid::new(memory);
    grid.stale = 0x7fc0_0000;
    let workgroups = (rows / rows_a_group * tiles) as u32;
    grid.dispatch(source, threads, workgroups, 0);
    let output = (0..count * stride)
        .map(|at| word(&grid.memory, o + 4 * at))
        .collect();
    (output, grid.memory[m..m + 4 * count * stride].to_vec())
}

/// The definition's output of every (token, row), the residual added where there is one.
fn expected_output(
    plane: &(Vec<Vec<u8>>, Vec<f32>),
    activations: &(Vec<Vec<u8>>, Vec<f32>),
    residual: &[f32],
) -> Vec<u32> {
    let rows = plane.0.len();
    let mut output = Vec::new();
    for (t, codes) in activations.0.iter().enumerate() {
        for r in 0..rows {
            let value = product_value(&plane.0[r], codes, plane.1[r], activations.1[t]);
            output.push(if residual.is_empty() {
                value.to_bits()
            } else {
                (value + residual[t * rows + r]).to_bits()
            });
        }
    }
    output
}

/// Whether two output words are the same bits, every NaN one NaN (a NaN's payload is not a rule).
fn same(left: u32, right: u32) -> bool {
    left == right || (f32::from_bits(left).is_nan() && f32::from_bits(right).is_nan())
}

/// **The prompt product answers the definition's bits for every row and token**: a 128-row by
/// 512-column record by 256 tokens (a zero, a NaN and an infinite token among them), stored, then
/// added to a residual, and mirrored as `f32` rows and as BF16 values.
#[test]
fn the_prompt_product_answers_the_definition() {
    let mut draw = Draw(0x2545_f491_4f6c_dd1d);
    let plane = plane(128, 512, &mut draw);
    let activations = tokens(256, 512, &mut draw);
    let residual: Vec<f32> = (0..256 * 128).map(|_| draw.unit() * 8.0).collect();
    for (held, bf16_mirror) in [(Vec::new(), false), (residual, true)] {
        let want = expected_output(&plane, &activations, &held);
        let (output, mirror) = run_product(
            &super::write(),
            256,
            super::GROUP_ROWS,
            super::GROUP_TOKENS,
            &plane,
            &activations,
            &held,
            0,
            bf16_mirror,
        );
        for (at, (got, want)) in output.iter().zip(&want).enumerate() {
            assert!(
                same(*got, *want),
                "value {at}: {got:#010x} against {want:#010x}"
            );
        }
        for (at, want) in want.iter().enumerate() {
            if bf16_mirror {
                let got = u16::from_le_bytes([mirror[2 * at], mirror[2 * at + 1]]);
                assert_eq!(got, bf16(f32::from_bits(*want)), "mirror value {at}");
            } else {
                assert!(same(word(&mirror, 4 * at), *want), "mirror value {at}");
            }
        }
    }
}

/// **Every narrow shape answers the definition's bits** (so the prompt product's too): a single
/// step's token (stored tokens 1), a sixteen-token step, and a 64-token verify pass over two
/// workgroups of token tiles, over a 128-row by 512-column record, with and without the residual
/// and the mirror.
#[test]
fn every_narrow_shape_answers_the_definition() {
    let mut draw = Draw(0x6a09_e667_f3bc_c908);
    let plane = plane(128, 512, &mut draw);
    let shapes: [(NarrowShape, usize, usize); 4] = [
        (R32_T16, 16, 1),
        (R32_T16, 16, 0),
        (R64_T16, 32, 0),
        (R64_T64, 128, 0),
    ];
    for (shape, count, stored) in shapes {
        let activations = tokens(count, 512, &mut draw);
        let residual: Vec<f32> = (0..count * 128).map(|_| draw.unit()).collect();
        for (held, bf16_mirror) in [(Vec::new(), false), (residual.clone(), true)] {
            let want = expected_output(&plane, &activations, &held);
            let (output, mirror) = run_product(
                &super::write_narrow(shape),
                shape.threads(),
                shape.rows(),
                shape.tokens(),
                &plane,
                &activations,
                &held,
                stored,
                bf16_mirror,
            );
            let held_tokens = if stored == 0 { count } else { stored };
            for (at, (got, want)) in output.iter().zip(&want).enumerate() {
                if at / 128 < held_tokens {
                    assert!(
                        same(*got, *want),
                        "{shape:?} value {at}: {got:#010x} against {want:#010x}"
                    );
                } else {
                    let untouched = if held.is_empty() {
                        0
                    } else {
                        held[at].to_bits()
                    };
                    assert_eq!(
                        *got, untouched,
                        "{shape:?} value {at} past the stored tokens"
                    );
                }
            }
            for (at, want) in want.iter().enumerate().take(held_tokens * 128) {
                if bf16_mirror {
                    let got = u16::from_le_bytes([mirror[2 * at], mirror[2 * at + 1]]);
                    assert_eq!(got, bf16(f32::from_bits(*want)), "{shape:?} mirror {at}");
                } else {
                    assert!(same(word(&mirror, 4 * at), *want), "{shape:?} mirror {at}");
                }
            }
        }
    }
}

/// **The matrix unit's definition is the exact sum rounded once**: products that cancel to a
/// remainder far below the largest, a sum that lands on a tie of `f32`, and a NaN code.
#[test]
fn the_matrix_element_is_the_exact_sum_rounded_once() {
    let mut left = [0_u8; 16];
    let mut right = [0_u8; 16];
    // 448 * 448 - 448 * 448 + 2^-9 * 2^-9: the exact sum is 2^-18
    left[0] = 0x7e;
    right[0] = 0x7e;
    left[1] = 0xfe;
    right[1] = 0x7e;
    left[2] = 0x01;
    right[2] = 0x01;
    assert_eq!(fp8_wmma_element(&left, &right, 0), 2f32.powi(-18).to_bits());
    // C = 2^24 plus 1 + 2^-18: rounds up past the tie at 2^24 + 1
    let c = 2f32.powi(24).to_bits();
    left[0] = 0x38;
    right[0] = 0x38;
    left[1] = 0;
    assert_eq!(
        fp8_wmma_element(&left, &right, c),
        (2f32.powi(24) + 2.0).to_bits()
    );
    left[3] = 0x7f;
    assert!(f32::from_bits(fp8_wmma_element(&left, &right, 0)).is_nan());
}

/// **A tensor group's two halves of a row quantize as one card's whole row**: each half's maximum by
/// `write_maximum` into a buffer of two ranks (the peer's half written beside this card's), then each
/// half quantized under the gathered maxima, answers the whole row's scale and, column for column,
/// the whole row's codes — a NaN in one half included, which makes the other half's codes NaN too.
#[test]
fn a_groups_halves_quantize_as_one_cards_whole_row() {
    const COLUMNS: usize = 1_024;
    const HALF: usize = COLUMNS / 2;
    const TOKENS: usize = 16;
    let mut draw = Draw(0x0bad_cafe_f00d_0001);
    let rows = activation_rows(TOKENS, COLUMNS, &mut draw);
    let whole: Vec<(f32, Vec<u8>)> = rows.iter().map(|row| quantize_token(row)).collect();
    let halves: [Vec<Vec<f32>>; 2] = [
        rows.iter().map(|row| row[..HALF].to_vec()).collect(),
        rows.iter().map(|row| row[HALF..].to_vec()).collect(),
    ];
    let maxima = 1 << 20;
    let mut memory = vec![0_u8; 1 << 22];
    // each half's maxima, rank r's at maxima + 64 r
    for (rank, half) in halves.iter().enumerate() {
        let source = tile_layout(half);
        memory[4096..4096 + source.len()].copy_from_slice(&source);
        put(&mut memory, 0x00, 4096);
        put(
            &mut memory,
            0x08,
            (TOKENS * HALF / 32) as u64 | ((HALF as u64 / 32) << 32),
        );
        put(&mut memory, 0x10, 1 | ((HALF as u64 / 256) << 32));
        put(&mut memory, 0x18, (maxima + 64 * rank) as u64);
        put(&mut memory, 0x20, 0);
        let mut grid = Grid::new(std::mem::take(&mut memory));
        grid.stale = 0x7fc0_0000;
        grid.dispatch(&super::write_maximum(), 256, TOKENS as u32, 0);
        memory = grid.memory;
    }
    for (rank, half) in halves.iter().enumerate() {
        let source = tile_layout(half);
        let (codes, scales) = (1 << 21, 3 << 20);
        memory[4096..4096 + source.len()].copy_from_slice(&source);
        put(&mut memory, 0x00, 4096);
        put(
            &mut memory,
            0x08,
            (TOKENS * HALF / 32) as u64 | ((HALF as u64 / 32) << 32),
        );
        put(&mut memory, 0x10, 1 | ((HALF as u64 / 256) << 32));
        put(&mut memory, 0x18, codes);
        put(&mut memory, 0x20, scales);
        put(
            &mut memory,
            super::ACTIVATION_MAXIMA_ARGUMENT,
            maxima as u64,
        );
        put(
            &mut memory,
            super::ACTIVATION_MAXIMA_ARGUMENT + 8,
            2 | (64 << 32),
        );
        let mut grid = Grid::new(memory);
        grid.stale = 0x7fc0_0000;
        grid.dispatch(&super::write_activation(), 256, TOKENS as u32, 0);
        for (t, (scale, codes_whole)) in whole.iter().enumerate() {
            let got = f32::from_bits(word(&grid.memory, scales as usize + 4 * t));
            assert!(
                got.to_bits() == scale.to_bits() || (got.is_nan() && scale.is_nan()),
                "rank {rank} token {t}: scale {got} against the whole row's {scale}"
            );
            for column in 0..HALF {
                let want = codes_whole[rank * HALF + column];
                let at = codes as usize
                    + ((t / 16) * (HALF / 16) + column / 16) * 256
                    + ((t % 16) + 16 * ((column % 16) / 8)) * 8
                    + column % 8;
                let got = grid.memory[at];
                assert!(
                    got == want || (got & 0x7f == 0x7f && want & 0x7f == 0x7f),
                    "rank {rank} token {t} column {column}: {got:#04x} against {want:#04x}"
                );
            }
        }
        memory = grid.memory;
    }
}
