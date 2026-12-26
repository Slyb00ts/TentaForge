// =============================================================================
// File: w4a8_decode_device_tests.rs
// Description: The decode-activation FP8 option's real W4A8 road on the card (TF-P02-104 S2-2b, S2-4): the codes form of the per-token E4M3 quantization against its halves form, and the narrow W4A8 products the option's rewrite plans in place of a step's or verify pass's half-precision MXFP4 products — a row's bits the same alone and at every width, the BF16 mirror, the accumulation, one token held alone, and a NaN token's row NaN without touching its neighbours.
// Example: cargo test --release -p tenta-backend-amd --lib w4a8_decode_device -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What the narrow rewrite relies on.** `Fp8QuantizeHalf` with its E4M3 tile named writes, for each
//! token, the codes of `e4m3(x · r)` (clamped to ±448) and the scale `s` that its halves form multiplies
//! them back by, so `half(value(code) · s)` is, value for value, the half the halves form writes; and a
//! token's codes and scale are the same whether its row came in the single step's row or in a tile of
//! any pass. The narrow products then answer a row from its own token's codes alone, so a token's row
//! is the same bits at one row (token zero of a tile, the only one stored) and in passes of 16 to 128.

use super::gemm::{HALF_LANE_ORDER, half_bits, reference_half_activation_tile};
use super::product::{Product, matrix_product, matrix_product_mirrored};
use super::program::{Dispatch, Program};
use super::qwen::{
    DispatchRunner, GEMM_MXFP4_MIRROR_ARGUMENT, GEMM_MXFP4_MIRROR_BF16, GEMM_MXFP4_SPLIT_ARGUMENT,
    MX_QUANTIZE_THREADS,
};
use super::resident::{Kind, Plane, kernel_block_bytes};
use super::schedule::{NarrowW4a8Target, fp8_activation_rewrite};
use crate::memory::MemoryBuffer;
use tenta_core_types::encoding_code::{MXFP4_RESIDENT, MXFP4_SOURCE};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{ResidentMetadataSource, write_resident_tensor};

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
}

/// Token `token`'s row of `width` values, the same whichever pass holds it: ordinary values, signed
/// zeros, tiny values, and in some tokens one large outlier; token 3 is all zeros.
fn token_row(token: usize, width: usize) -> Vec<f32> {
    let mut stir = Stir(0x00e4_0000 + token as u64 * 7_919 + width as u64);
    let outlier = (stir.next() as usize) % width;
    (0..width)
        .map(|column| {
            if token == 3 {
                return 0.0;
            }
            let draw = stir.next();
            let value = match draw % 64 {
                0 => 0.0,
                1 => -0.0,
                2 => ((draw >> 8) % 1_000) as f32 * 1.0e-7,
                _ => stir.unit() * 2.5,
            };
            if token % 4 == 1 && column == outlier {
                value + 900.0
            } else {
                value
            }
        })
        .collect()
}

/// The half of `value`, a NaN the quiet half NaN (`half_bits` answers an infinity for one).
fn half_of(value: f32) -> u16 {
    if value.is_nan() {
        0x7e00
    } else {
        half_bits(value)
    }
}

/// The halves of `rows` in the single step's row (one token) or the pass's sixteen-token tile.
fn halves(rows: &[Vec<f32>], width: usize) -> Vec<u8> {
    let row = rows.len() == 1;
    let mut bytes = if row {
        vec![0u8; width * 2]
    } else {
        let mut padded = rows.to_vec();
        padded.resize(rows.len().next_multiple_of(16), vec![0.0; width]);
        reference_half_activation_tile(&padded, width).expect("a tile of whole groups")
    };
    for (token, values) in rows.iter().enumerate() {
        for (column, value) in values.iter().enumerate() {
            if row || value.is_nan() {
                let at = half_at(token, column, width, row);
                bytes[at..at + 2].copy_from_slice(&half_of(*value).to_le_bytes());
            }
        }
    }
    bytes
}

/// Byte offset of column `column` of token `token` in the halves: the row for `row`, else the tile.
fn half_at(token: usize, column: usize, width: usize, row: bool) -> usize {
    if row {
        return column / 8 * 16 + HALF_LANE_ORDER[column % 8] * 2;
    }
    let (tile, lane) = tile_lane(token, column, width);
    tile * 512 + lane * 16 + HALF_LANE_ORDER[column % 8] * 2
}

/// The E4M3 code of column `column` of token `token`: a lane's eight codes in contraction order.
fn code_at(token: usize, column: usize, width: usize) -> usize {
    let (tile, lane) = tile_lane(token, column, width);
    tile * 256 + lane * 8 + column % 8
}

fn tile_lane(token: usize, column: usize, width: usize) -> (usize, usize) {
    let steps = width / 256;
    let tile =
        ((token / 16 * steps + column / 256) * 8 + (column % 256) / 32) * 2 + (column % 32) / 16;
    (tile, 16 * ((column % 16) / 8) + token % 16)
}

/// The value of an E4M3 code; `NaN` for its NaN codes.
fn e4m3(code: u8) -> f32 {
    if code & 0x7f == 0x7f {
        return f32::NAN;
    }
    let exponent = i32::from((code >> 3) & 0xf);
    let mantissa = f32::from(code & 7);
    let magnitude = if exponent == 0 {
        mantissa * 2f32.powi(-9)
    } else {
        (8.0 + mantissa) * 2f32.powi(exponent - 10)
    };
    if code & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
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

/// `MxQuantizeHalf` of `tokens` rows of `width` halves at `half`, as the plan builders write it.
fn quantization(half: u64, width: usize, tokens: usize) -> Dispatch {
    let blocks = tokens * width / 32;
    Dispatch {
        program: Program::MxQuantizeHalf,
        barrier: true,
        workgroups: blocks.div_ceil(MX_QUANTIZE_THREADS) as u32,
        arguments: vec![
            (0, half),
            (8, blocks as u64),
            (12, (width / 32) as u64),
            (16, u64::from(tokens > 1)),
            (20, (width / 256) as u64),
        ],
    }
}

/// **The codes form writes the codes and the scale its halves form multiplies back**, value for
/// value, over the widths a decode product reads (the hidden row, a card's recurrent output and
/// gathered attention, a pair's feed-forward row), one token in the single step's row and 16 or 64 in
/// tiles: `half(e4m3(code) · s)` is the halves form's half; a token's codes and scale are the same in
/// the row and in every tile; the halves the codes form read are left as they were. A token holding
/// one NaN element has a NaN scale and every code NaN, and its neighbours' codes and scales are the
/// ones they have without it.
///
/// **Mutation caught:** the codes written in the halves' lane order (every tile's codes fail against
/// the row's), the row's codes at a token's row offset instead of tile zero, a `_num_` clamp (the NaN
/// token's codes are numbers), or the scale written by every thread of another token.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_codes_form_writes_the_codes_and_scale_its_halves_form_multiplies_back() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut failures = 0usize;
    for width in [5_120, 3_072, 6_144, 8_704] {
        let mut row_codes: Vec<(Vec<u8>, u32)> = Vec::new();
        for (tokens, nan) in [
            (1, None),
            (16, None),
            (64, None),
            (16, Some(5)),
            (1, Some(0)),
        ] {
            let mut rows: Vec<Vec<f32>> = (0..tokens).map(|t| token_row(t, width)).collect();
            if let Some(token) = nan {
                rows[token][width / 3] = f32::NAN;
            }
            let row = tokens == 1;
            let input = halves(&rows, width);
            let original = upload(&runner, &input);
            let emulated = upload(&runner, &input);
            let codes = upload(&runner, &vec![0xa5; tokens.max(16) * width]);
            let scales = upload(&runner, &vec![0xa5; 64 * 4]);
            let mut form = quantization(original.va(), width, tokens);
            form.program = Program::Fp8QuantizeHalf;
            form.workgroups = tokens as u32;
            form.arguments.extend([
                (super::qwen::FP8_CODES_ARGUMENT, codes.va()),
                (super::qwen::FP8_SCALES_ARGUMENT, scales.va()),
            ]);
            let mut halves_form = form.clone();
            halves_form.arguments.truncate(5);
            for (at, value) in &mut halves_form.arguments {
                if *at == 0 {
                    *value = emulated.va();
                }
            }
            runner.submit(&[form, halves_form]).expect("submitted");
            let read_codes = contents(&codes, tokens.max(16) * width);
            let read_scales = floats(&contents(&scales, 64 * 4));
            let read_halves = contents(&emulated, input.len());
            let name = format!("width={width} tokens={tokens} nan={nan:?}");
            if contents(&original, input.len()) != input {
                eprintln!("w4a8-decode codes {name}: the codes form wrote the halves");
                failures += 1;
            }
            for (token, row_values) in rows.iter().enumerate() {
                let scale = read_scales[token];
                let token_codes: Vec<u8> = (0..width)
                    .map(|column| read_codes[code_at(token, column, width)])
                    .collect();
                if nan == Some(token) {
                    let numbers = token_codes.iter().filter(|c| **c & 0x7f != 0x7f).count();
                    if !scale.is_nan() || numbers > 0 {
                        eprintln!(
                            "w4a8-decode codes {name}: token {token} holds a NaN, scale {scale}, {numbers} codes are numbers"
                        );
                        failures += 1;
                    }
                    continue;
                }
                let mut wrong = 0;
                for (column, code) in token_codes.iter().enumerate() {
                    let at = half_at(token, column, width, row);
                    let want = u16::from_le_bytes([read_halves[at], read_halves[at + 1]]);
                    if half_bits(e4m3(*code) * scale) != want {
                        if wrong == 0 {
                            eprintln!(
                                "w4a8-decode codes {name}: token {token} column {column} value {} code {code:#04x} scale {scale:e}: half {:#06x} against the halves form's {want:#06x}",
                                row_values[column],
                                half_bits(e4m3(*code) * scale)
                            );
                        }
                        wrong += 1;
                    }
                }
                failures += wrong;
                // token zero of every run is the same row: its codes and scale are the row's
                if token == 0 && nan.is_none() {
                    match row_codes.first() {
                        None => row_codes.push((token_codes, scale.to_bits())),
                        Some((first, bits)) => {
                            if *first != token_codes || *bits != scale.to_bits() {
                                eprintln!(
                                    "w4a8-decode codes {name}: token zero's codes or scale differ from the row's"
                                );
                                failures += 1;
                            }
                        }
                    }
                }
            }
            println!("w4a8-decode codes {name} checked");
        }
    }
    assert_eq!(failures, 0, "every code, scale and half");
}

fn hash(value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::of_source("tentaforge-model-source").expect("schema"),
        [value; 32],
    )
}

/// **A plane of `rows` by `columns` random MXFP4 codes** under scales the transcoder admits, laid out
/// as a load lays a converted file's plane out, on the card.
fn synthetic_plane(
    runner: &DispatchRunner,
    stir: &mut Stir,
    rows: usize,
    columns: usize,
) -> (Plane, MemoryBuffer) {
    let row_bytes = columns / 32 * 17;
    let mut source = vec![0u8; rows * row_bytes];
    for block in source.chunks_mut(17) {
        block[0] = 117 + (stir.next() % 12) as u8;
        for byte in &mut block[1..] {
            *byte = stir.next() as u8;
        }
    }
    let stored = rows.next_multiple_of(128);
    let block = kernel_block_bytes(Kind::Mxfp4);
    let record = ResidentMetadataSource {
        name: "w4a8.weight".to_owned(),
        source_artifact_hash: hash(1),
        source_byte_offset: 0,
        source_byte_length: (rows * row_bytes) as u64,
        source_dimensions: vec![columns as u64, rows as u64],
        source_encoding: MXFP4_SOURCE,
        source_content_hash: hash(2),
        destination_span: 0,
        destination_offset: 0,
        destination_length: (stored * columns / 256 * block) as u64,
        destination_rows: stored as u32,
        destination_columns: columns as u32,
        destination_groups: rows.div_ceil(32) as u32,
        destination_encoding: MXFP4_RESIDENT,
        destination_group_shift: 5,
        destination_row_padding: (stored - rows) as u32,
        destination_block_bytes: block as u32,
        destination_alignment: 256,
    };
    let mut resident = vec![0u8; record.destination_length as usize];
    write_resident_tensor(&record, &source, &mut resident).expect("the plane is transcoded");
    let plane = Plane {
        offset: 0,
        scales: 0,
        rows: stored,
        groups: rows.div_ceil(32),
        columns,
        kind: Kind::Mxfp4,
        bytes: resident.len(),
        block_bytes: block,
        group_shift: 5,
        tensor_scale: 1.0,
    };
    (plane, upload(runner, &resident))
}

/// The BF16 exchange's rounding: the BF16 nearest `value`, ties to even, `0x7fc0` for every NaN.
fn bf16_bits(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// The decoder programs' `f32` addition: subnormal operands and a subnormal result flushed.
fn add(a: f32, b: f32) -> f32 {
    let flush = |value: f32| {
        if value.is_subnormal() {
            0.0_f32.copysign(value)
        } else {
            value
        }
    };
    flush(flush(a) + flush(b))
}

/// What one run of the narrow road left: the own rows (16 a tile at least), the mirror's bytes.
struct Run {
    rows: Vec<f32>,
    mirror: Vec<u8>,
}

/// **One step's or verify pass's product of `tokens` tokens through the option's rewrite**: the
/// halves of the tokens' rows, quantized as a plan quantizes them, the half-precision product a plan
/// builder plans (mirrored to a BF16 mirror of `real` tokens where `mirror`, accumulating into
/// `residual` where given), rewritten by `fp8_activation_rewrite` with the activation as a narrow
/// target — or, `narrow` false, by the emulated option.
#[allow(clippy::too_many_arguments)]
fn run(
    runner: &mut DispatchRunner,
    plane: &Plane,
    weights: &MemoryBuffer,
    rows: &[Vec<f32>],
    narrow: bool,
    mirror: Option<usize>,
    residual: Option<&[f32]>,
    references: &MemoryBuffer,
) -> Run {
    const SENTINEL: u8 = 0xa5;
    let tokens = rows.len();
    let width = plane.columns;
    let held = tokens.max(16);
    let input = upload(runner, &halves(rows, width));
    let codes = upload(runner, &vec![0xff; held * width]);
    let scales = upload(runner, &vec![0xff; 256 * 4]);
    let own = upload(
        runner,
        &match residual {
            Some(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            None => vec![SENTINEL; held * plane.rows * 4],
        },
    );
    let peer = upload(runner, &vec![SENTINEL; held * plane.rows * 2]);
    let made = Product {
        plane: *plane,
        weights: weights.va(),
        scales: 0,
        output: own.va(),
        activation: input.va(),
        tokens,
        residual: 0,
        accumulate: residual.is_some(),
        narrow_long: false,
    };
    let mut product = if mirror.is_some() {
        matrix_product_mirrored(made)
    } else {
        matrix_product(made).expect("whole tiles")
    };
    if let Some(real) = mirror {
        product.arguments.push((
            GEMM_MXFP4_SPLIT_ARGUMENT,
            (real as u64 | GEMM_MXFP4_MIRROR_BF16) << 32,
        ));
        product
            .arguments
            .push((GEMM_MXFP4_MIRROR_ARGUMENT, peer.va()));
    }
    let mut plan = vec![quantization(input.va(), width, tokens), product];
    let targets = if narrow {
        vec![NarrowW4a8Target::for_a_test(
            input.va(),
            codes.va(),
            scales.va(),
            references.va(),
            references.size() as u64,
        )]
    } else {
        Vec::new()
    };
    fp8_activation_rewrite(&mut plan, 0, &targets);
    let narrowed = plan.iter().any(|dispatch| {
        matches!(
            dispatch.program,
            Program::Mxfp4W4a8R32T16 | Program::Mxfp4W4a8R64T16 | Program::Mxfp4W4a8R64T64
        )
    });
    assert_eq!(
        narrowed, narrow,
        "{tokens} tokens: the narrow product is planned"
    );
    runner.submit(&plan).expect("submitted");
    Run {
        rows: floats(&contents(&own, held * plane.rows * 4)),
        mirror: contents(&peer, held * plane.rows * 2),
    }
}

/// **A token's row through the narrow W4A8 products is the same bits alone and at every width**
/// (TF-P02-104 S2-4): one row (token zero of a 32x16 product's tile, the only row stored; the rows
/// after it keep the sentinel), 16 (32x16), 32 (64x16 over two tiles), 64 (64x64) and 128 (64x64 over
/// two tiles), each token's row equal to the single step's of the same row; within a few E4M3 steps of
/// the emulated option's (the same codes, multiplied in half precision); its BF16 mirror the BF16
/// values of its own `f32` rows for the real tokens and nothing past them; an accumulating product the
/// residual plus the plain one; and a token holding a NaN answers a row of nothing but NaN (mirrored
/// as `0x7fc0`) while every other token answers the bits it answers without it.
///
/// **Mutation caught:** a store bound ignored at one row (rows 1..15 written), the mirror at the
/// `f32` offset or unrounded, the accumulation flag left at `0x30`, codes read in another order (the
/// emulated comparison fails), or a NaN clamped to a number.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_rows_narrow_w4a8_bits_are_the_same_alone_and_at_every_width() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut stir = Stir(0x0048_0004);
    let (rows_count, columns) = (2_048, 2_048);
    let (plane, weights) = synthetic_plane(&runner, &mut stir, rows_count, columns);
    let references = upload(&runner, &vec![0u8; 4_096]);
    let rows_of =
        |run: &Run, token: usize| run.rows[token * plane.rows..(token + 1) * plane.rows].to_vec();
    let mut failures = 0usize;
    let mut alone: Vec<Vec<f32>> = Vec::new();
    for tokens in [1usize, 16, 32, 64, 128] {
        let token_rows: Vec<Vec<f32>> = (0..tokens).map(|t| token_row(t, columns)).collect();
        let real = if tokens == 1 { 1 } else { tokens - 3 };
        let mirror = (tokens <= 64).then_some(real);
        let narrow = run(
            &mut runner,
            &plane,
            &weights,
            &token_rows,
            true,
            mirror,
            None,
            &references,
        );
        let emulated = run(
            &mut runner,
            &plane,
            &weights,
            &token_rows,
            false,
            None,
            None,
            &references,
        );
        let name = format!("tokens={tokens}");
        for token in 0..tokens {
            let row = rows_of(&narrow, token);
            if alone.len() <= token {
                alone.push(row.clone());
            } else if alone[token]
                .iter()
                .map(|v| v.to_bits())
                .ne(row.iter().map(|v| v.to_bits()))
            {
                eprintln!(
                    "w4a8-decode narrow {name}: token {token}'s row differs from the narrowest pass's"
                );
                failures += 1;
            }
            let reference = rows_of(&emulated, token);
            let scale =
                reference.iter().map(|v| v * v).sum::<f32>().sqrt() / (plane.rows as f32).sqrt();
            let far = row
                .iter()
                .zip(&reference)
                .filter(|(a, b)| {
                    (**a - **b)
                        .abs()
                        .partial_cmp(&(0.02 * b.abs() + 0.02 * scale))
                        != Some(std::cmp::Ordering::Less)
                        && **a != **b
                })
                .count();
            if far > 0 {
                eprintln!(
                    "w4a8-decode narrow {name}: token {token}: {far} rows far from the emulated option's"
                );
                failures += 1;
            }
        }
        if tokens == 1 {
            let written = narrow.rows[plane.rows..]
                .iter()
                .filter(|value| value.to_bits() != 0xa5a5_a5a5)
                .count();
            if written > 0 {
                eprintln!("w4a8-decode narrow {name}: {written} values written past token zero");
                failures += 1;
            }
        }
        if let Some(real) = mirror {
            let mut want: Vec<u8> = narrow.rows[..real * plane.rows]
                .iter()
                .flat_map(|value| bf16_bits(*value).to_le_bytes())
                .collect();
            want.resize(narrow.mirror.len(), 0xa5);
            let wrong = want
                .iter()
                .zip(&narrow.mirror)
                .filter(|(a, b)| a != b)
                .count();
            if wrong > 0 {
                eprintln!(
                    "w4a8-decode narrow {name}: {wrong} mirror bytes differ from the BF16 rows"
                );
                failures += 1;
            }
        }
        // the accumulation: the residual plus the plain product, one addition
        let residual: Vec<f32> = (0..tokens.max(16) * plane.rows)
            .map(|_| stir.unit() * 3.0)
            .collect();
        let summed = run(
            &mut runner,
            &plane,
            &weights,
            &token_rows,
            true,
            None,
            Some(&residual),
            &references,
        );
        let wrong = (0..tokens * plane.rows)
            .filter(|at| {
                add(residual[*at], narrow.rows[*at]).to_bits() != summed.rows[*at].to_bits()
            })
            .count();
        if wrong > 0 {
            eprintln!("w4a8-decode narrow {name}: {wrong} accumulated values differ");
            failures += 1;
        }
        // a NaN in one token: its row NaN, every other token's the bits it has without it
        let poisoned = if tokens == 1 { 0 } else { 2 };
        let mut nan_rows = token_rows.clone();
        nan_rows[poisoned][columns / 5] = f32::NAN;
        let nan = run(
            &mut runner,
            &plane,
            &weights,
            &nan_rows,
            true,
            mirror,
            None,
            &references,
        );
        for token in 0..tokens {
            let row = rows_of(&nan, token);
            if token == poisoned {
                let numbers = row.iter().filter(|v| !v.is_nan()).count();
                if numbers > 0 {
                    eprintln!(
                        "w4a8-decode narrow {name}: the NaN token's row holds {numbers} numbers"
                    );
                    failures += 1;
                }
            } else if row
                .iter()
                .map(|v| v.to_bits())
                .ne(rows_of(&narrow, token).iter().map(|v| v.to_bits()))
            {
                eprintln!("w4a8-decode narrow {name}: token {token} moved beside a NaN token");
                failures += 1;
            }
        }
        if mirror.is_some() {
            let at = poisoned * plane.rows * 2;
            let nan_mirror = &nan.mirror[at..at + plane.rows * 2];
            if nan_mirror
                .chunks(2)
                .any(|pair| u16::from_le_bytes([pair[0], pair[1]]) != 0x7fc0)
            {
                eprintln!("w4a8-decode narrow {name}: the NaN token's mirror is not the quiet NaN");
                failures += 1;
            }
        }
        println!("w4a8-decode narrow {name} checked");
    }
    assert_eq!(failures, 0, "every row, mirror and accumulation");
}

/// **The folded codes forms write what the two programs write** (TF-P02-104 S2-2b): a normalization of
/// one whole token's row a workgroup (the hidden width and the gathered attention width; one token in
/// the row, 16 and 64 in the tile, a NaN token among them) followed by the codes form of
/// `Fp8QuantizeHalf`, and the single token's gated activation (a pair's and one card's feed-forward
/// width, the recurrence shard's; a NaN gate) followed by it, against what `fp8_activation_rewrite`
/// folds them into: the same codes and scales byte for byte, the same `f32` rows, and the plain halves
/// the first program wrote (the planes kept on the checkpoint's quantization read them); the gated
/// activation's two words back to zero after each of two runs.
///
/// **Mutation caught:** the codes form's token place off by a row (the tile's tokens fail), the codes
/// in the halves' slot order, the plain halves not written by the normalization's codes form, the
/// closing workgroup's scale written by another, a NaN clamped to a number.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_folded_codes_forms_write_what_the_two_programs_write() {
    use super::qwen::{norm_arguments, norm_tile_arguments, silu_half_arguments};
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let bytes_of =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mut failures = 0usize;
    let codes_form = |half: u64, width: usize, tokens: usize, codes: u64, scales: u64| Dispatch {
        program: Program::Fp8QuantizeHalf,
        barrier: true,
        workgroups: tokens as u32,
        arguments: vec![
            (0, half),
            (8, (tokens * width / 32) as u64),
            (12, (width / 32) as u64),
            (16, u64::from(tokens > 1)),
            (20, (width / 256) as u64),
            (super::qwen::FP8_CODES_ARGUMENT, codes),
            (super::qwen::FP8_SCALES_ARGUMENT, scales),
        ],
    };
    for width in [5_120_usize, 6_144] {
        let weight = upload(
            &runner,
            &bytes_of(
                &(0..width)
                    .map(|c| 0.5 + (c % 997) as f32 / 997.0)
                    .collect::<Vec<_>>(),
            ),
        );
        for (tokens, kept) in [
            (1_usize, false),
            (16, false),
            (64, false),
            (1, true),
            (16, true),
        ] {
            let mut input: Vec<f32> = (0..tokens).flat_map(|t| token_row(t, width)).collect();
            if tokens > 1 {
                input[2 * width + 77] = f32::NAN;
            }
            let source = upload(&runner, &bytes_of(&input));
            let half_bytes = tokens.max(16) * width * 2;
            let mut outputs = Vec::new();
            for folded in [false, true] {
                let output = upload(&runner, &vec![0u8; tokens * width * 4]);
                let half = upload(&runner, &vec![0u8; half_bytes]);
                let codes = upload(&runner, &vec![0xa5; tokens.max(16) * width]);
                let scales = upload(&runner, &vec![0xa5; 256]);
                let mut arguments = norm_arguments(
                    output.va(),
                    source.va(),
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
                if tokens > 1 {
                    arguments = norm_tile_arguments(arguments, width, 1);
                }
                let mut plan = vec![
                    Dispatch {
                        program: Program::RmsRow,
                        barrier: true,
                        workgroups: tokens as u32,
                        arguments,
                    },
                    codes_form(half.va(), width, tokens, codes.va(), scales.va()),
                ];
                if kept {
                    // the kept planes' MXFP4 quantization of the same halves, after the codes form
                    let mut mx = quantization(half.va(), width, tokens);
                    mx.arguments.push((super::schedule::KEPT_MXFP4_ARGUMENT, 1));
                    plan.push(mx);
                }
                if folded {
                    fp8_activation_rewrite(&mut plan, 0, &[]);
                    assert_eq!(
                        plan.len(),
                        1,
                        "width {width} tokens {tokens} kept {kept}: the norm folds"
                    );
                }
                runner.submit(&plan).expect("the pass runs");
                outputs.push((
                    contents(&output, tokens * width * 4),
                    contents(&half, half_bytes),
                    contents(&codes, tokens.max(16) * width),
                    contents(&scales, tokens * 4),
                ));
            }
            for (part, (a, b)) in ["rows", "halves", "codes", "scales"].iter().zip([
                (&outputs[0].0, &outputs[1].0),
                (&outputs[0].1, &outputs[1].1),
                (&outputs[0].2, &outputs[1].2),
                (&outputs[0].3, &outputs[1].3),
            ]) {
                let wrong = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
                if wrong > 0 {
                    eprintln!(
                        "w4a8-decode fold norm width={width} tokens={tokens} kept={kept}: {wrong} bytes of the {part} differ"
                    );
                    failures += 1;
                }
            }
            println!("w4a8-decode fold norm width={width} tokens={tokens} kept={kept} checked");
        }
    }
    let words = upload(&runner, &[0u8; 64]);
    for width in [8_704_usize, 17_408, 3_072] {
        for poisoned in [false, true] {
            let mut stir = Stir(0x5170 + width as u64);
            let mut gate: Vec<f32> = (0..width).map(|_| stir.unit() * 6.0).collect();
            let mut up: Vec<f32> = (0..width).map(|_| stir.unit() * 3.0).collect();
            up[width / 3] = 2_000.0;
            if poisoned {
                gate[width - 5] = f32::NAN;
            }
            let gate = upload(&runner, &bytes_of(&gate));
            let up = upload(&runner, &bytes_of(&up));
            let groups = width.div_ceil(2_048) as u32;
            let mut outputs = Vec::new();
            for run in 0..3 {
                let half = upload(&runner, &vec![0u8; width * 2]);
                let codes = upload(&runner, &vec![0xa5; 16 * width]);
                let scales = upload(&runner, &vec![0xa5; 256]);
                let mut plan = vec![
                    Dispatch {
                        program: Program::SiluHalfFlat,
                        barrier: true,
                        workgroups: groups,
                        arguments: silu_half_arguments(half.va(), gate.va(), up.va(), width),
                    },
                    codes_form(half.va(), width, 1, codes.va(), scales.va()),
                ];
                if run > 0 {
                    fp8_activation_rewrite(&mut plan, words.va(), &[]);
                    assert_eq!(
                        plan[0].program,
                        Program::SiluHalfFlatFp8,
                        "width {width}: the activation folds"
                    );
                }
                runner.submit(&plan).expect("the pass runs");
                outputs.push((
                    contents(&half, width * 2),
                    contents(&codes, 16 * width),
                    contents(&scales, 4),
                ));
                let left = contents(&words, 8);
                if left != [0u8; 8] {
                    eprintln!(
                        "w4a8-decode fold silu width={width} run={run}: the words were left at {left:?}"
                    );
                    failures += 1;
                }
            }
            for run in 1..3 {
                // token zero's lanes alone hold this row's codes
                let codes_of = |all: &[u8]| -> Vec<u8> {
                    (0..width).map(|c| all[code_at(0, c, width)]).collect()
                };
                let same = outputs[0].0 == outputs[run].0
                    && codes_of(&outputs[0].1) == codes_of(&outputs[run].1)
                    && outputs[0].2 == outputs[run].2;
                if !same {
                    eprintln!(
                        "w4a8-decode fold silu width={width} poisoned={poisoned} run={run}: the folded program differs"
                    );
                    failures += 1;
                }
            }
            if poisoned
                && !f32::from_le_bytes(outputs[1].2[..4].try_into().expect("a word")).is_nan()
            {
                eprintln!("w4a8-decode fold silu width={width}: a NaN row's scale is a number");
                failures += 1;
            }
            println!("w4a8-decode fold silu width={width} poisoned={poisoned} checked");
        }
    }
    assert_eq!(failures, 0, "every folded byte");
}
