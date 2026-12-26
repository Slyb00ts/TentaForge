// =============================================================================
// File: fp_weight_tests.rs
// Description: The resident BF16, MXFP4 and NVFP4 matrix products (destination codes 71, 95 and 5)
//              on the M4, held to an independent decode of the ggml source bytes the producer's
//              transcode re-lays.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu fp_weight -- --include-ignored
// =============================================================================

//! **What is compared.** Random source bytes in each format's published (ggml) layout go through
//! `tenta_execution_artifact::write_resident_tensor`, the producer's own transcode, and the
//! kernels read the result. The expected weights are decoded here straight from the source bytes
//! by the published rules — never from the resident layout — so the transcode's lane order and the
//! kernels' reading of it are both held to the file's meaning. A gather returns the weights exactly
//! (every one is a short float); a product agrees with an `f64` sum to the rounding of `f32`.

use super::*;
use crate::kernels::NormChain;
use crate::test_support::run_product;
use tenta_core_types::encoding_code::{BF16_RESIDENT, MXFP4_RESIDENT, MXFP4_SOURCE};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{ResidentMetadataSource, write_resident_tensor};

const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn e2m1(code: u8) -> f64 {
    let magnitude = E2M1[usize::from(code & 7)];
    if code & 8 == 0 { magnitude } else { -magnitude }
}

/// An unsigned E4M3 scale byte (bias 7, three mantissa bits), written out from the format's
/// definition.
fn ue4m3(byte: u8) -> f64 {
    let (exponent, mantissa) = (i32::from(byte >> 3 & 15), f64::from(byte & 7));
    if exponent == 0 {
        mantissa / 8.0 * 2f64.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 7)
    }
}

#[derive(Clone, Copy, Debug)]
enum Fp {
    Bf16,
    Mxfp4,
    Nvfp4,
}

impl Fp {
    fn format(self) -> BlockFormat {
        match self {
            Self::Bf16 => BlockFormat::Bf16,
            Self::Mxfp4 => BlockFormat::Mxfp4,
            Self::Nvfp4 => BlockFormat::Nvfp4,
        }
    }

    /// (source encoding, destination encoding, source bytes a step, destination bytes a step).
    fn codes(self) -> (u32, u32, usize, usize) {
        match self {
            Self::Bf16 => (1, BF16_RESIDENT, 512, 512),
            Self::Mxfp4 => (MXFP4_SOURCE, MXFP4_RESIDENT, 136, 136),
            Self::Nvfp4 => (5, 5, 144, 144),
        }
    }

    /// One step of source bytes the format allows (the transcode refuses the rest).
    fn source_step(self, numbers: &mut Numbers) -> Vec<u8> {
        let mut step = vec![0_u8; self.codes().2];
        numbers.bytes(&mut step);
        match self {
            Self::Bf16 => {
                // Finite bf16 values of moderate size: exponent field 118..=131.
                for value in step.as_chunks_mut::<2>().0 {
                    let exponent = 118 + u16::from(value[1] >> 1) % 14;
                    let bits = u16::from_le_bytes([value[0], value[1]]);
                    let bits = (bits & 0x807f) | (exponent << 7);
                    value.copy_from_slice(&bits.to_le_bytes());
                }
            }
            Self::Mxfp4 => {
                for block in step.as_chunks_mut::<17>().0 {
                    block[0] = 112 + block[0] % 14;
                }
            }
            Self::Nvfp4 => {
                for block in step.as_chunks_mut::<36>().0 {
                    for scale in &mut block[..4] {
                        // top bit clear, not 0x7f, and not so large the products overflow nothing
                        *scale = 0x10 + *scale % 0x40;
                    }
                }
            }
        }
        step
    }

    /// The 256 weights of one source step, decoded from the published layout.
    fn decode(self, step: &[u8]) -> Vec<f64> {
        (0..256)
            .map(|element| match self {
                Self::Bf16 => {
                    let bits = u32::from(u16::from_le_bytes([
                        step[2 * element],
                        step[2 * element + 1],
                    ]));
                    f64::from(f32::from_bits(bits << 16))
                }
                Self::Mxfp4 => {
                    let (block, j) = (element / 32, element % 32);
                    let block = &step[17 * block..17 * block + 17];
                    let byte = block[1 + j % 16];
                    let code = if j < 16 { byte & 15 } else { byte >> 4 };
                    e2m1(code) * 2f64.powi(i32::from(block[0]) - 127)
                }
                Self::Nvfp4 => {
                    let (block, j) = (element / 64, element % 64);
                    let (sub, k) = (j / 16, j % 16);
                    let block = &step[36 * block..36 * block + 36];
                    let byte = block[4 + 8 * sub + k % 8];
                    let code = if k < 8 { byte & 15 } else { byte >> 4 };
                    e2m1(code) * ue4m3(block[sub])
                }
            })
            .collect()
    }
}

fn hash(value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::of_source("tentaforge-model-source").expect("schema"),
        [value; 32],
    )
}

fn record(fp: Fp, rows: u32, columns: u32) -> ResidentMetadataSource {
    let steps = u64::from(columns) / 256;
    let (source, destination, source_block, block) = fp.codes();
    ResidentMetadataSource {
        name: "test.weight".to_owned(),
        source_artifact_hash: hash(1),
        source_byte_offset: 0,
        source_byte_length: u64::from(rows) * steps * source_block as u64,
        source_dimensions: vec![u64::from(columns), u64::from(rows)],
        source_encoding: source,
        source_content_hash: hash(2),
        destination_span: 0,
        destination_offset: 0,
        destination_length: u64::from(rows) * steps * block as u64,
        destination_rows: rows,
        destination_columns: columns,
        destination_groups: rows / 32,
        destination_encoding: destination,
        destination_group_shift: 5,
        destination_row_padding: 0,
        destination_block_bytes: block as u32,
        destination_alignment: 256,
    }
}

/// A matrix: its resident bytes and its weights decoded from the source, row after row.
fn matrix(fp: Fp, numbers: &mut Numbers, rows: u32, columns: u32) -> (Vec<u8>, Vec<Vec<f64>>) {
    let steps = columns as usize / 256;
    let mut source = Vec::new();
    let mut weights = Vec::new();
    for _ in 0..rows {
        let mut row = Vec::new();
        for _ in 0..steps {
            let step = fp.source_step(numbers);
            row.extend(fp.decode(&step));
            source.extend(step);
        }
        weights.push(row);
    }
    let record = record(fp, rows, columns);
    let mut resident = vec![0_u8; record.destination_length as usize];
    write_resident_tensor(&record, &source, &mut resident).expect("the producer's transcode");
    (resident, weights)
}

fn read(buffer: &MetalBuffer) -> Vec<f32> {
    buffer
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn close(label: &str, got: f32, want: f64, scale: f64) {
    let error = (f64::from(got) - want).abs();
    assert!(
        error <= 1e-5 * scale.max(1.0),
        "{label}: got {got}, want {want} (error {error}, scale {scale})"
    );
}

/// **Gather, vector product and matrix product against the source's meaning.**
///
/// **Mutation.** Swap the nibble of an MXFP4 code in `fp_step_weight` (`r < 4` to `r >= 4`), drop
/// the lane order of BF16 (`position` to `index`), read the NVFP4 scale at `e / 32`, or take the
/// MXFP4 scale from byte `e / 16`: the gather differs from the decoded source and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_fp_residents_are_read_as_the_files_they_come_from_mean() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_f9f4);
    let (rows, columns, tokens) = (64_u32, 512_u32, 37_u32);
    let input: Vec<f32> = crate::test_support::round_half(
        &(0..tokens * columns)
            .map(|_| numbers.signed_unit())
            .collect::<Vec<f32>>(),
    );
    let input_bytes: Vec<u8> = input.iter().flat_map(|value| value.to_le_bytes()).collect();
    let ids: Vec<u32> = vec![0, 63, 31, 32, 5, 5];
    let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    for fp in [Fp::Bf16, Fp::Mxfp4, Fp::Nvfp4] {
        let (resident, weights) = matrix(fp, &mut numbers, rows, columns);
        let packed = filled(device, &resident);
        let vector = filled(device, &input_bytes[..columns as usize * 4]);
        let batch = filled(device, &input_bytes);
        let tokens_buffer = filled(device, &id_bytes);
        let vector_shape = GemmShape::new(fp.format(), 1, rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape");
        let matrix_shape = GemmShape::new(fp.format(), tokens, rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape");
        let gather_shape = GatherShape::new(fp.format(), rows, columns, ids.len() as u32)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape");
        let mut outputs = [
            filled(device, &vec![0; rows as usize * 4]),
            filled(device, &vec![0; (tokens * rows) as usize * 4]),
            filled(device, &vec![0; ids.len() * columns as usize * 4]),
        ];
        let [vector_out, matrix_out, gather_out] = &mut outputs;
        run_product(device, kernels, vector_shape, &packed, &vector, vector_out).expect("ran");
        run_product(device, kernels, matrix_shape, &packed, &batch, matrix_out).expect("ran");
        device
            .run(&[kernels
                .gather_rows_f32(gather_shape, &packed, &tokens_buffer, gather_out)
                .expect("dispatch")])
            .expect("ran");

        let gathered = read(&outputs[2]);
        for (slot, id) in ids.iter().enumerate() {
            for column in 0..columns as usize {
                assert_eq!(
                    f64::from(gathered[slot * columns as usize + column]),
                    weights[*id as usize][column],
                    "{fp:?} gather of row {id} column {column}"
                );
            }
        }
        let expected = |token: usize, row: usize| -> (f64, f64) {
            let mut sum = 0.0_f64;
            let mut magnitude = 0.0_f64;
            for column in 0..columns as usize {
                let term =
                    weights[row][column] * f64::from(input[token * columns as usize + column]);
                sum += term;
                magnitude += term.abs();
            }
            (sum, magnitude)
        };
        let vector_result = read(&outputs[0]);
        let matrix_result = read(&outputs[1]);
        for (row, got) in vector_result.iter().enumerate().take(rows as usize) {
            let (sum, magnitude) = expected(0, row);
            close(&format!("{fp:?} vector row {row}"), *got, sum, magnitude);
        }
        for token in 0..tokens as usize {
            for row in 0..rows as usize {
                let (sum, magnitude) = expected(token, row);
                close(
                    &format!("{fp:?} matrix token {token} row {row}"),
                    matrix_result[token * rows as usize + row],
                    sum,
                    magnitude,
                );
            }
        }
        assert!(
            vector_result.iter().any(|value| *value != 0.0),
            "{fp:?} computed"
        );
    }
}

/// **The multi-row vector product (a verify pass) answers each row as the single-row product
/// does, bit for bit, and a tensor scale multiplies a finished product exactly.**
///
/// **Mutation.** Sum the multi-row kernel's lanes in another order, or leave `scale_in_place` out
/// of `encode_product`'s NVFP4 path: this test (rows) or the plan test of the hybrid engine fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_multi_row_product_equals_the_single_row_one_and_a_scale_is_exact() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_f9f5);
    let (rows, columns, tokens) = (64_u32, 768_u32, 8_u32);
    let input_bytes: Vec<u8> = (0..tokens * columns)
        .flat_map(|_| numbers.signed_unit().to_le_bytes())
        .collect();
    for fp in [Fp::Bf16, Fp::Mxfp4, Fp::Nvfp4] {
        let (resident, _) = matrix(fp, &mut numbers, rows, columns);
        let packed = filled(device, &resident);
        let batch = filled(device, &input_bytes);
        let single_shape = GemmShape::new(fp.format(), 1, rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape");
        for taken in [2_u32, 4, 5, 8] {
            let mut multi = filled(device, &vec![0; (tokens * rows) as usize * 4]);
            let mut singles: Vec<MetalBuffer> = (0..taken)
                .map(|_| filled(device, &vec![0; rows as usize * 4]))
                .collect();
            let vectors: Vec<MetalBuffer> = (0..taken)
                .map(|t| {
                    let at = t as usize * columns as usize * 4;
                    filled(device, &input_bytes[at..at + columns as usize * 4])
                })
                .collect();
            let shape = GemmShape::new(fp.format(), taken, rows, columns)
                .and_then(|shape| shape.with_group_shift(5))
                .expect("a shape");
            run_product(device, kernels, shape, &packed, &batch, &mut multi).expect("ran");
            for (vector, single) in vectors.iter().zip(singles.iter_mut()) {
                run_product(device, kernels, single_shape, &packed, vector, single).expect("ran");
            }
            let multi = read(&multi);
            for (t, single) in singles.iter().enumerate() {
                let single = read(single);
                for row in 0..rows as usize {
                    assert_eq!(
                        multi[t * rows as usize + row].to_bits(),
                        single[row].to_bits(),
                        "{fp:?} with {taken} rows: token {t} row {row}"
                    );
                }
            }
        }
    }
    let values: Vec<f32> = (0..1000).map(|_| numbers.signed_unit()).collect();
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let mut scaled = filled(device, &bytes);
    device
        .run(&[kernels
            .scale_in_place(1000, 0.1875, &mut scaled)
            .expect("dispatch")])
        .expect("ran");
    for (got, value) in read(&scaled).iter().zip(&values) {
        assert_eq!(got.to_bits(), (value * 0.1875).to_bits());
    }
}

fn half_to_f32(bits: u16) -> f32 {
    let (sign, exponent, mantissa) = (
        bits >> 15,
        i32::from(bits >> 10 & 31),
        f32::from(bits & 1023),
    );
    let magnitude = match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    };
    if sign == 0 { magnitude } else { -magnitude }
}

/// **The prefill product on the matrix units** (`nax_{bf16,mxfp4,nvfp4}_gemm_h`) equals the exact
/// sum over the half-rounded input the device's own conversion made: every weight is exact in half,
/// the products are exact in float, so only the float summation order separates the two. Ragged
/// token tiles (33, 130) are covered, and nothing is written past the last token's row.
///
/// **Mutation.** Stage a weight from the wrong step offset (`offset + c` to `c`) or the wrong
/// format index: the sums differ.
#[test]
#[ignore = "opens the Metal device"]
fn the_matrix_unit_product_over_the_fp_residents_is_exact_over_half_inputs() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.mpp_gemm_serves(BlockFormat::Mxfp4, 64, 256) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_f9f6);
    let (rows, columns) = (96_u32, 768_u32);
    for fp in [Fp::Bf16, Fp::Mxfp4, Fp::Nvfp4] {
        let (resident, weights) = matrix(fp, &mut numbers, rows, columns);
        let packed = filled(device, &resident);
        for tokens in [33_u32, 130] {
            let input: Vec<f32> = (0..tokens * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let input_bytes: Vec<u8> = input.iter().flat_map(|value| value.to_le_bytes()).collect();
            let source = filled(device, &input_bytes);
            let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            let sentinel = f32::from_bits(0x7fc0_dead);
            let elements = (tokens * rows) as usize;
            let mut output = filled(
                device,
                &vec![sentinel; elements + 1024]
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let shape = GemmShape::new(fp.format(), tokens, rows, columns)
                .and_then(|shape| shape.with_group_shift(5))
                .expect("a shape");
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half)
                    .expect("a conversion")])
                .expect("converted");
            device
                .run(&[kernels
                    .gemm_mpp_f16(shape, &packed, &half, &mut output)
                    .expect("a dispatch")])
                .expect("ran");
            let rounded: Vec<f32> = half
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| half_to_f32(u16::from_le_bytes(*pair)))
                .collect();
            let gpu = read(&output);
            for tail in &gpu[elements..] {
                assert_eq!(
                    tail.to_bits(),
                    sentinel.to_bits(),
                    "{fp:?}: nothing past the end"
                );
            }
            for token in 0..tokens as usize {
                for row in 0..rows as usize {
                    let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
                    for column in 0..columns as usize {
                        let term = weights[row][column]
                            * f64::from(rounded[token * columns as usize + column]);
                        sum += term;
                        magnitude += term.abs();
                    }
                    close(
                        &format!("{fp:?} {tokens} tokens: token {token} row {row}"),
                        gpu[token * rows as usize + row],
                        sum,
                        magnitude,
                    );
                }
            }
        }
    }
}

/// **The decode product on the matrix units** (`nax_decode_{bf16,mxfp4,nvfp4}`) equals the exact sum
/// over the half-rounded input, for one token, a verify pass and a ragged batch, and **a token's row
/// is bit for bit the row it gets alone** whatever the other rows are.
///
/// **Mutation.** Take a lane's values from `s * 32 + fn` instead of `s * 32 + 2 * fn`, or let the
/// split's partial sums meet in another order: the sums differ or the rows depend on the batch.
#[test]
#[ignore = "opens the Metal device"]
fn the_matrix_unit_decode_over_the_fp_residents_is_exact_and_independent_of_the_batch() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Mxfp4, 768) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_f9f8);
    let (rows, columns) = (96_u32, 768_u32);
    for fp in [Fp::Bf16, Fp::Mxfp4, Fp::Nvfp4] {
        let (resident, weights) = matrix(fp, &mut numbers, rows, columns);
        let packed = filled(device, &resident);
        let shape = GemvShape::new(fp.format(), rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape");
        let tokens_all = 20_u32;
        let input: Vec<f32> = (0..tokens_all * columns)
            .map(|_| numbers.signed_unit())
            .collect();
        let input_bytes: Vec<u8> = input.iter().flat_map(|value| value.to_le_bytes()).collect();
        let source = filled(device, &input_bytes);
        let mut half = filled(device, &vec![0_u8; (tokens_all * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(tokens_all * columns, &source, &mut half)
                .expect("a conversion")])
            .expect("converted");
        let rounded: Vec<f32> = half
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| half_to_f32(u16::from_le_bytes(*pair)))
            .collect();
        let run = |tokens: u32| -> Vec<f32> {
            let mut output = filled(device, &vec![0_u8; (tokens * rows) as usize * 4]);
            device
                .run(&[kernels
                    .gemv_nax_decode(shape, tokens, &packed, &half, &mut output)
                    .expect("a dispatch")])
                .expect("ran");
            read(&output)
        };
        let alone = run(1);
        for tokens in [1_u32, 5, 16, 20] {
            let got = run(tokens);
            for token in 0..tokens as usize {
                for row in 0..rows as usize {
                    let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
                    for column in 0..columns as usize {
                        let term = weights[row][column]
                            * f64::from(rounded[token * columns as usize + column]);
                        sum += term;
                        magnitude += term.abs();
                    }
                    close(
                        &format!("{fp:?} {tokens} tokens: token {token} row {row}"),
                        got[token * rows as usize + row],
                        sum,
                        magnitude,
                    );
                }
            }
            for row in 0..rows as usize {
                assert_eq!(
                    got[row].to_bits(),
                    alone[row].to_bits(),
                    "{fp:?}: token 0 of {tokens} equals token 0 alone"
                );
            }
        }
    }
}

/// **One order for the resident formats too** (`assert_one_order`): BF16, MXFP4, NVFP4, the
/// resident Q8 step and Gemma 4's file planes (Q4_0, F16), small matrices and (Q8, Q4_0, F16) one past
/// `NAXD_SMALL_BYTES`, which takes the split-4 decode tile.
#[test]
#[ignore = "opens the Metal device"]
fn the_prompt_product_and_the_decode_tile_sum_in_one_order_for_the_resident_formats() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Mxfp4, 768) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_f9fa);
    for fp in [Fp::Bf16, Fp::Mxfp4, Fp::Nvfp4] {
        let (rows, columns) = (96_u32, 1_024_u32);
        let (resident, _) = matrix(fp, &mut numbers, rows, columns);
        super::assert_one_order(
            device,
            kernels,
            &mut numbers,
            fp.format(),
            rows,
            columns,
            5,
            &resident,
        );
    }
    // The resident Q8 step: eight half scales (valid, small) and 256 values stored XOR 0x80.
    for (rows, columns) in [(70_u32, 1_024_u32), (9_000, 4_096), (40, 256)] {
        let steps = columns as usize / 256;
        let mut bytes = Vec::new();
        for _ in 0..rows as usize * steps {
            for _ in 0..8 {
                let scale = 0x2400_u16 + ((numbers.next() as u32) % 0x300) as u16;
                bytes.extend(scale.to_le_bytes());
            }
            for _ in 0..256 {
                bytes.push(((numbers.next() as u32) & 0xff) as u8);
            }
        }
        super::assert_one_order(
            device,
            kernels,
            &mut numbers,
            BlockFormat::Q8Step,
            rows,
            columns,
            0,
            &bytes,
        );
    }
    for (format, rows, columns) in [
        (BlockFormat::Q40, 70_u32, 1_536_u32),
        (BlockFormat::Q40, 12_288, 1_536),
        // past `NAXD_SMALL_BYTES`: the split-4 decode tiles
        (BlockFormat::Q40, 24_576, 4_096),
        (BlockFormat::F16, 12_288, 2_048),
        (BlockFormat::Q40, 40, 256),
        (BlockFormat::F16, 70, 1_536),
        (BlockFormat::F16, 8_960, 1_536),
    ] {
        let (bytes, _) = super::gemma4_product::plane(&mut numbers, format, rows, columns);
        super::assert_one_order(
            device,
            kernels,
            &mut numbers,
            format,
            rows,
            columns,
            0,
            &bytes,
        );
    }
}

/// **The W4A4 activation quantize-dequantize equals Quark's, bit for bit** (ADR-0016 amendment of
/// 2026-10-16): `mxfp4_qdq` over random rows, the rounding ties of E2M1, a block whose maximum
/// rounds up to the next power of two, zero blocks, tiny and huge magnitudes, an infinity and a
/// NaN, each held to `tenta_reference::mxfp4::quark_mxfp4_qdq`.
///
/// **Mutation.** Round ties away instead of to even, take the scale from the maximum without the
/// half-step rounding, or keep the sign of an element that rounds to zero: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_activation_quantizer_is_quarks_bit_for_bit() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_f9f7);
    let mut values: Vec<f32> = Vec::new();
    for block in 0..2000 {
        let magnitude = 2f32.powi((block % 40) - 20);
        for _ in 0..32 {
            values.push(numbers.signed_unit() * magnitude);
        }
    }
    // E2M1 ties and the neighbours of every grid point, under a block maximum of 6 and of 7
    let grid = [
        0.0_f32, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0,
    ];
    for maximum in [6.0_f32, 7.0, 12.0, 0.375] {
        for chunk in grid.chunks(8) {
            let mut block = vec![maximum];
            for value in chunk {
                block.push(*value * maximum / 6.0);
                block.push(-*value * maximum / 6.0);
                block.push(f32::from_bits((*value * maximum / 6.0).to_bits() + 1));
                block.push(f32::from_bits(
                    (*value * maximum / 6.0).to_bits().wrapping_sub(1),
                ));
            }
            block.resize(32, 0.0);
            values.extend(block);
        }
    }
    values.extend([0.0_f32; 32]);
    values.extend([1.0e-30_f32; 32]);
    values.extend([3.0e38_f32; 32]);
    let mut special = [0.5_f32; 32];
    special[3] = f32::INFINITY;
    special[9] = f32::NAN;
    values.extend(special);
    let blocks = values.len() / 32;
    let expected: Vec<f32> = values
        .chunks(32)
        .flat_map(|block| {
            let mut copy = block.to_vec();
            tenta_reference::mxfp4::quark_mxfp4_qdq(&mut copy);
            copy
        })
        .collect();
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let mut buffer = filled(device, &bytes);
    device
        .run(&[kernels
            .mxfp4_qdq(values.len() as u32, &mut buffer)
            .expect("dispatch")])
        .expect("ran");
    let got = read(&buffer);
    for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
        // the device flushes a result below the smallest normal float, which Quark's keeps
        let flushed = expected.is_finite() && expected.abs() < f32::MIN_POSITIVE && *got == 0.0;
        let same =
            got.to_bits() == expected.to_bits() || (got.is_nan() && expected.is_nan()) || flushed;
        assert!(
            same,
            "block {} element {}: input {:e} gave {got:e}, Quark's is {expected:e}",
            index / 32,
            index % 32,
            values[index]
        );
    }
    assert!(blocks > 2000);
    // The fused pass (quantize in place and make the half copy) gives both results the two passes
    // give in turn, bit for bit.
    let mut fused_values = filled(device, &bytes);
    let mut fused_half = filled(device, &vec![0_u8; values.len() * 2]);
    device
        .run(&[kernels
            .mxfp4_qdq_convert_f16(values.len() as u32, &mut fused_values, &mut fused_half)
            .expect("dispatch")])
        .expect("ran");
    let mut separate_half = filled(device, &vec![0_u8; values.len() * 2]);
    device
        .run(&[kernels
            .convert_f16(values.len() as u32, &buffer, &mut separate_half)
            .expect("a conversion")])
        .expect("converted");
    assert_eq!(fused_values.as_bytes(), buffer.as_bytes(), "the f32 row");
    assert_eq!(
        fused_half.as_bytes(),
        separate_half.as_bytes(),
        "the half copy"
    );
}

/// **A token's row of the matrix-unit prefill product does not depend on how many tokens share the
/// pass** (ADR-0058 section 7 step 2): the first 32 tokens' rows of a pass of 32, 33, 64, 130, 256
/// and 512 tokens are the same bits, for each resident format, at two reduction widths.
/// This is what packing several chunks into one pass rests on for the products.
///
/// **Mutation.** Choose the product's tile by the pass width in a way that changes the summation
/// order of a row (a different contraction split for a wide pass): this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_token_row_of_the_matrix_unit_product_does_not_depend_on_the_pass_width() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.mpp_gemm_serves(BlockFormat::Mxfp4, 64, 256) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_f9f8);
    let rows = 160_u32;
    for columns in [768_u32, 4096] {
        for fp in [Fp::Bf16, Fp::Mxfp4, Fp::Nvfp4] {
            let (resident, _) = matrix(fp, &mut numbers, rows, columns);
            let packed = filled(device, &resident);
            let widest = 512_u32;
            let input: Vec<f32> = (0..widest * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let mut answers: Vec<(u32, Vec<f32>)> = Vec::new();
            for tokens in [512_u32, 256, 130, 64, 33, 32] {
                let bytes: Vec<u8> = input[..(tokens * columns) as usize]
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                let source = filled(device, &bytes);
                let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
                let mut output = filled(device, &vec![0_u8; (tokens * rows) as usize * 4]);
                let shape = GemmShape::new(fp.format(), tokens, rows, columns)
                    .and_then(|shape| shape.with_group_shift(5))
                    .expect("a shape");
                device
                    .run(&[kernels
                        .convert_f16(tokens * columns, &source, &mut half)
                        .expect("a conversion")])
                    .expect("converted");
                device
                    .run(&[kernels
                        .gemm_mpp_f16(shape, &packed, &half, &mut output)
                        .expect("a dispatch")])
                    .expect("ran");
                answers.push((tokens, read(&output)));
            }
            let (_, reference) = &answers[0];
            for (tokens, answer) in &answers[1..] {
                let shared = 32 * rows as usize;
                for index in 0..shared {
                    assert_eq!(
                        answer[index].to_bits(),
                        reference[index].to_bits(),
                        "{fp:?} {columns} columns: a pass of {tokens} tokens differs from one of 512 at element {index}"
                    );
                }
            }
        }
    }
}

/// **Decode-product bandwidth** (diagnostic, run by hand): one token against a 17,408 x 5,120
/// matrix, sixteen different matrices a command buffer so no cache holds them, per format and per
/// kernel (the SIMD vector product and the matrix-unit decode product): the device's own seconds
/// and the weight bytes per second. `cargo test --release --features apple-gpu decode_bandwidth -- --ignored --nocapture`.
/// **The fused residual add and RMS norm gives the two kernels' values bit for bit**, the sum and
/// the norm of it, for rows of the widths the models use.
#[test]
#[ignore = "opens the Metal device"]
fn the_fused_residual_norm_is_the_two_kernels_in_turn() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x7e51_d0a1);
    for (rows, columns) in [(1_u32, 5_120_u32), (5, 5_120), (3, 4_096), (2, 768)] {
        let count = (rows * columns) as usize;
        let bytes = |numbers: &mut Numbers, scale: f32| -> Vec<u8> {
            (0..count)
                .flat_map(|_| (numbers.signed_unit() * scale).to_le_bytes())
                .collect()
        };
        let left = filled(device, &bytes(&mut numbers, 3.0));
        let right = filled(device, &bytes(&mut numbers, 0.2));
        let weight_bytes: Vec<u8> = (0..columns)
            .flat_map(|_| (0.5 + numbers.signed_unit().abs()).to_le_bytes())
            .collect();
        let weight = filled(device, &weight_bytes);
        let shape = RmsNormShape::new(rows, columns, 1e-6).expect("a shape");
        let mut sum = filled(device, &vec![0_u8; count * 4]);
        let mut normed = filled(device, &vec![0_u8; count * 4]);
        device
            .run(&[kernels
                .residual_rms_norm_f32(shape, &left, &right, &mut sum, &weight, &mut normed)
                .expect("a dispatch")])
            .expect("ran");
        let mut sum_two = filled(device, &vec![0_u8; count * 4]);
        let mut normed_two = filled(device, &vec![0_u8; count * 4]);
        let elementwise = ElementwiseShape::new(count as u32).expect("a shape");
        device
            .run(&[kernels
                .residual_add_f32(elementwise, &left, &right, &mut sum_two)
                .expect("a sum")])
            .expect("ran");
        device
            .run(&[kernels
                .rms_norm_f32(shape, &sum_two, &weight, &mut normed_two)
                .expect("a norm")])
            .expect("ran");
        assert_eq!(
            sum.as_bytes(),
            sum_two.as_bytes(),
            "{rows}x{columns}: the sum"
        );
        assert_eq!(
            normed.as_bytes(),
            normed_two.as_bytes(),
            "{rows}x{columns}: the norm"
        );
    }
}

/// **The residual norm with its half copy is the residual norm and `f32_to_f16`** (the decode engines' fusion): the
/// sum and the norm are `residual_rms_norm_f32`'s bits and the copy is `convert_f16` of that norm, for row counts of a
/// decode step, a verify pass and a prompt chunk and the hidden widths of the dense and hybrid models.
#[test]
#[ignore = "opens the Metal device"]
fn the_residual_norm_with_its_half_copy_is_the_norm_and_the_conversion() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x7e51_d0a2);
    for (rows, columns) in [
        (1_u32, 2_560_u32),
        (1, 4_096),
        (5, 2_560),
        (17, 4_096),
        (64, 1_024),
        (3, 5_120),
    ] {
        let count = (rows * columns) as usize;
        let bytes = |numbers: &mut Numbers, scale: f32| -> Vec<u8> {
            (0..count)
                .flat_map(|_| (numbers.signed_unit() * scale).to_le_bytes())
                .collect()
        };
        let left = filled(device, &bytes(&mut numbers, 3.0));
        let right = filled(device, &bytes(&mut numbers, 0.2));
        let weight_bytes: Vec<u8> = (0..columns)
            .flat_map(|_| (0.5 + numbers.signed_unit().abs()).to_le_bytes())
            .collect();
        let weight = filled(device, &weight_bytes);
        let shape = RmsNormShape::new(rows, columns, 1e-6).expect("a shape");
        let mut sum = filled(device, &vec![0_u8; count * 4]);
        let mut normed = filled(device, &vec![0_u8; count * 4]);
        let mut converted = filled(device, &vec![0_u8; count * 2]);
        device
            .run(&[kernels
                .residual_rms_norm_f32(shape, &left, &right, &mut sum, &weight, &mut normed)
                .expect("a dispatch")])
            .expect("ran");
        device
            .run(&[kernels
                .convert_f16(count as u32, &normed, &mut converted)
                .expect("a copy")])
            .expect("ran");
        let mut sum_fused = filled(device, &vec![0_u8; count * 4]);
        let mut normed_fused = filled(device, &vec![0_u8; count * 4]);
        let mut copy_fused = filled(device, &vec![0_u8; count * 2]);
        device
            .run(&[kernels
                .residual_rms_norm_f16_f32(
                    shape,
                    &left,
                    &right,
                    &mut sum_fused,
                    &weight,
                    &mut normed_fused,
                    &mut copy_fused,
                )
                .expect("a dispatch")])
            .expect("ran");
        assert_eq!(
            sum.as_bytes(),
            sum_fused.as_bytes(),
            "{rows}x{columns}: the sum"
        );
        assert_eq!(
            normed.as_bytes(),
            normed_fused.as_bytes(),
            "{rows}x{columns}: the norm"
        );
        assert_eq!(
            converted.as_bytes(),
            copy_fused.as_bytes(),
            "{rows}x{columns}: the half copy"
        );
    }
}

/// **The encoder's fused row passes give the separate kernels' bits**: the norm with its half copy;
/// a sub-layer's norm, the residual add and the next norm with its half copy (and without the next
/// norm); the gated GELU with its half copy. Row counts that end a threadgroup wave and ones that
/// do not, the widths the encoders use.
#[test]
#[ignore = "opens the Metal device"]
fn the_fused_encoder_passes_are_the_separate_kernels_in_turn() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5ca1_ab1e);
    let floats = |numbers: &mut Numbers, count: usize, scale: f32, shift: f32| -> Vec<u8> {
        (0..count)
            .flat_map(|_| (numbers.signed_unit() * scale + shift).to_le_bytes())
            .collect()
    };
    for (rows, columns) in [
        (1_u32, 768_u32),
        (37, 768),
        (340, 768),
        (2_715, 768),
        (97, 512),
        (64, 1_152),
        (33, 2_048),
    ] {
        let count = (rows * columns) as usize;
        let input = filled(device, &floats(&mut numbers, count, 4.0, 0.0));
        let left = filled(device, &floats(&mut numbers, count, 6.0, 0.5));
        let weight = filled(device, &floats(&mut numbers, columns as usize, 0.7, 1.0));
        let next = filled(device, &floats(&mut numbers, columns as usize, 0.9, 1.1));
        let shape = RmsNormShape::new(rows, columns, 1e-6).expect("a shape");
        let elementwise = ElementwiseShape::new(count as u32).expect("a shape");
        let zeros = |bytes: usize| filled(device, &vec![0_u8; bytes]);
        // The separate kernels: norm, add, norm, convert.
        let mut normed_a = zeros(count * 4);
        let mut sum_a = zeros(count * 4);
        let mut normed_b = zeros(count * 4);
        let mut half_b = zeros(count * 2);
        device
            .run(&[kernels
                .rms_norm_f32(shape, &input, &weight, &mut normed_a)
                .expect("a norm")])
            .expect("ran");
        device
            .run(&[kernels
                .residual_add_f32(elementwise, &left, &normed_a, &mut sum_a)
                .expect("a sum")])
            .expect("ran");
        device
            .run(&[kernels
                .rms_norm_f32(shape, &sum_a, &next, &mut normed_b)
                .expect("a norm")])
            .expect("ran");
        device
            .run(&[kernels
                .convert_f16(count as u32, &normed_b, &mut half_b)
                .expect("a copy")])
            .expect("ran");
        // Chained.
        let mut sum_c = zeros(count * 4);
        let mut normed_c = zeros(count * 4);
        let mut half_c = zeros(count * 2);
        device
            .run(&[kernels
                .norm_add_norm_f32(
                    shape,
                    &input,
                    &weight,
                    &left,
                    &mut sum_c,
                    &next,
                    (NormChain::Next, 1.0),
                    &mut normed_c,
                    &mut half_c,
                )
                .expect("a dispatch")])
            .expect("ran");
        assert_eq!(
            sum_a.as_bytes(),
            sum_c.as_bytes(),
            "{rows}x{columns}: the sum"
        );
        assert_eq!(
            normed_b.as_bytes(),
            normed_c.as_bytes(),
            "{rows}x{columns}: the next norm"
        );
        assert_eq!(
            half_b.as_bytes(),
            half_c.as_bytes(),
            "{rows}x{columns}: its half copy"
        );
        // Not chained: only the sum.
        let mut sum_d = zeros(count * 4);
        let mut untouched = zeros(count * 4);
        let mut untouched_half = zeros(count * 2);
        device
            .run(&[kernels
                .norm_add_norm_f32(
                    shape,
                    &input,
                    &weight,
                    &left,
                    &mut sum_d,
                    &weight,
                    (NormChain::Sum, 1.0),
                    &mut untouched,
                    &mut untouched_half,
                )
                .expect("a dispatch")])
            .expect("ran");
        assert_eq!(
            sum_a.as_bytes(),
            sum_d.as_bytes(),
            "{rows}x{columns}: the sum without the chain"
        );
        assert!(
            untouched.as_bytes().iter().all(|b| *b == 0),
            "nothing else written"
        );
        // Scaled sum: the norm, the add, then the elementwise scale.
        let mut scaled_a = zeros(count * 4);
        let mut scaled_b = zeros(count * 4);
        device
            .run(&[kernels
                .encoder_elementwise_f32(elementwise, 0, 0.3707, &sum_a, &sum_a, &mut scaled_a)
                .expect("a dispatch")])
            .expect("ran");
        device
            .run(&[kernels
                .norm_add_norm_f32(
                    shape,
                    &input,
                    &weight,
                    &left,
                    &mut scaled_b,
                    &weight,
                    (NormChain::Sum, 0.3707),
                    &mut untouched,
                    &mut untouched_half,
                )
                .expect("a dispatch")])
            .expect("ran");
        assert_eq!(
            scaled_a.as_bytes(),
            scaled_b.as_bytes(),
            "{rows}x{columns}: the scaled sum"
        );
        // The sum's own half copy.
        let mut sum_e = zeros(count * 4);
        let mut sum_half = zeros(count * 2);
        let mut sum_half_a = zeros(count * 2);
        device
            .run(&[kernels
                .norm_add_norm_f32(
                    shape,
                    &input,
                    &weight,
                    &left,
                    &mut sum_e,
                    &weight,
                    (NormChain::SumHalf, 1.0),
                    &mut untouched,
                    &mut sum_half,
                )
                .expect("a dispatch")])
            .expect("ran");
        device
            .run(&[kernels
                .convert_f16(count as u32, &sum_a, &mut sum_half_a)
                .expect("a copy")])
            .expect("ran");
        assert_eq!(
            sum_a.as_bytes(),
            sum_e.as_bytes(),
            "{rows}x{columns}: the sum with its half copy"
        );
        assert_eq!(
            sum_half_a.as_bytes(),
            sum_half.as_bytes(),
            "{rows}x{columns}: the sum's half copy"
        );
        // The norm with its half copy.
        let mut normed_e = zeros(count * 4);
        let mut half_e = zeros(count * 2);
        let mut half_a = zeros(count * 2);
        device
            .run(&[kernels
                .rms_norm_f16_f32(shape, &input, &weight, &mut normed_e, &mut half_e)
                .expect("a dispatch")])
            .expect("ran");
        device
            .run(&[kernels
                .convert_f16(count as u32, &normed_a, &mut half_a)
                .expect("a copy")])
            .expect("ran");
        assert_eq!(
            normed_a.as_bytes(),
            normed_e.as_bytes(),
            "{rows}x{columns}: the norm"
        );
        assert_eq!(
            half_a.as_bytes(),
            half_e.as_bytes(),
            "{rows}x{columns}: the norm's half copy"
        );
        // The gated GELU with its half copy.
        let mut geglu = zeros(count * 4);
        let mut geglu_half = zeros(count * 2);
        let mut geglu_half_two = zeros(count * 2);
        device
            .run(&[kernels
                .encoder_elementwise_f32(elementwise, 2, 1.0, &input, &left, &mut geglu)
                .expect("a dispatch")])
            .expect("ran");
        device
            .run(&[kernels
                .convert_f16(count as u32, &geglu, &mut geglu_half)
                .expect("a copy")])
            .expect("ran");
        device
            .run(&[kernels
                .encoder_geglu_f16(elementwise, &input, &left, &mut geglu_half_two)
                .expect("a dispatch")])
            .expect("ran");
        assert_eq!(
            geglu_half.as_bytes(),
            geglu_half_two.as_bytes(),
            "{rows}x{columns}: the gated GELU's half copy"
        );
    }
}

/// The prefill product's throughput per format (diagnostic, prints `PREFILLGEMM`).
#[test]
#[ignore = "a timing diagnostic"]
fn prefill_product_throughput_by_format() {
    let Opened {
        device, kernels, ..
    } = &open!();
    // probe libraries timed on the same bytes as the served one: MXFP4's scalar stage, and both formats with the
    // stage cut out (the product and the activation rows alone)
    let variants: Vec<(&str, crate::kernels::KernelSet)> = [
        ("scalar stage", "#define MXFP4_STAGE_SCALAR 1\n"),
        ("no stage", "#define NAX_PROBE_NO_STAGE 1\n"),
    ]
    .into_iter()
    .map(|(label, text)| {
        (
            label,
            crate::kernels::KernelSet::compile_probing(device, Some(text))
                .expect("a probe library"),
        )
    })
    .collect();
    // the 27B's gate and up at 256 and 512 tokens, and Jina v5 small's seven products (q, k and v, o, gate and up,
    // down) at a 1,876-token input
    for (rows, columns, tokens) in [
        (17_408_u32, 5_120_u32, 256_u32),
        (17_408, 5_120, 512),
        (2_048, 1_024, 1_876),
        (1_024, 1_024, 1_876),
        (1_024, 2_048, 1_876),
        (3_072, 1_024, 1_876),
        (1_024, 3_072, 1_876),
    ] {
        let input: Vec<u8> = (0..tokens * columns)
            .flat_map(|index| ((index % 7) as f32 * 0.125 - 0.4).to_le_bytes())
            .collect();
        let source = filled(device, &input);
        let mut half_input = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(tokens * columns, &source, &mut half_input)
                .expect("a conversion")])
            .expect("converted");
        for format in [
            BlockFormat::Q4K,
            BlockFormat::Q6K,
            BlockFormat::Q8Step,
            BlockFormat::Mxfp4,
            BlockFormat::Nvfp4,
            BlockFormat::Bf16,
        ] {
            if !kernels.mpp_gemm_serves(format, tokens, columns) {
                continue;
            }
            let shape = GemmShape::new(format, tokens, rows, columns)
                .and_then(|shape| shape.with_group_shift(0))
                .expect("a shape");
            let bytes = GemvShape::new(format, rows, columns)
                .expect("a shape")
                .weight_bytes();
            let mut state = 0x9e37_79b9_u32;
            let mut content: Vec<u8> = (0..bytes)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                })
                .collect();
            if format == BlockFormat::Mxfp4 {
                // the scales a resident holds: the transcoder admits E8M0 104..=128 only (row-major, 8 a step)
                for (index, step) in content.as_chunks_mut::<136>().0.iter_mut().enumerate() {
                    for (at, scale) in step[..8].iter_mut().enumerate() {
                        *scale = 104 + ((index * 8 + at) % 25) as u8;
                    }
                }
            }
            let weights = filled(device, &content);
            let mut outputs: Vec<MetalBuffer> = (0..4)
                .map(|_| filled(device, &vec![0_u8; (tokens * rows) as usize * 4]))
                .collect();
            let mut best = f64::MAX;
            for _ in 0..4 {
                let dispatches: Vec<_> = outputs
                    .iter_mut()
                    .map(|output| {
                        kernels
                            .gemm_mpp_f16(shape, &weights, &half_input, output)
                            .expect("a dispatch")
                    })
                    .collect();
                best = best.min(device.run(&dispatches).expect("ran").gpu_seconds / 4.0);
            }
            eprintln!(
                "PREFILLGEMM {format:?} {tokens}x{rows}x{columns}: {:.3} ms, {:.1} TFLOPS",
                best * 1e3,
                2.0 * f64::from(tokens) * f64::from(rows) * f64::from(columns) / best / 1e12
            );
            if matches!(format, BlockFormat::Mxfp4 | BlockFormat::Q4K) {
                // the stage's variants beside it, on the same bytes
                for (label, library) in &variants {
                    let mut best = f64::MAX;
                    for _ in 0..4 {
                        let dispatches: Vec<_> = outputs
                            .iter_mut()
                            .map(|output| {
                                library
                                    .gemm_mpp_f16(shape, &weights, &half_input, output)
                                    .expect("a dispatch")
                            })
                            .collect();
                        best = best.min(device.run(&dispatches).expect("ran").gpu_seconds / 4.0);
                    }
                    eprintln!(
                        "PREFILLGEMM {format:?} ({label}) {tokens}x{rows}x{columns}: {:.3} ms, {:.1} TFLOPS",
                        best * 1e3,
                        2.0 * f64::from(tokens) * f64::from(rows) * f64::from(columns)
                            / best
                            / 1e12
                    );
                }
            }
        }
    }
}

/// **The Qwen3-Reranker 4B's seven products at one 8,192-row pass** (diagnostic, prints `PASSGEMM`): q, k, v, o, gate,
/// up and down, each in its own run of four dispatches (best of four runs), then the seven in one command buffer as a
/// layer issues them; the layer's time times 36 is what a pass's products cost on a calm device, beside what a served
/// pass takes.
#[test]
#[ignore = "a timing diagnostic"]
fn encoder_pass_products_at_8192_rows() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let tokens = 8_192_u32;
    // probe libraries on the same bytes: the product with no weight stage, with no activation read, and reading the
    // activation laid out as [k / 128][token][128]
    let probes: Vec<(&str, crate::kernels::KernelSet)> = [
        ("no stage", "#define NAX_PROBE_NO_STAGE 1\n"),
        ("no activation", "#define NAX_PROBE_NO_A 1\n"),
        ("blocked activation", "#define NAX_PROBE_BLOCKED_A 1\n"),
    ]
    .into_iter()
    .map(|(label, text)| {
        (
            label,
            crate::kernels::KernelSet::compile_probing(device, Some(text))
                .expect("a probe library"),
        )
    })
    .collect();
    // (outputs, inputs): q, k, v, o, gate, up, down
    let shapes = [
        (4_096_u32, 2_560_u32),
        (1_024, 2_560),
        (1_024, 2_560),
        (2_560, 4_096),
        (9_728, 2_560),
        (9_728, 2_560),
        (2_560, 9_728),
    ];
    for format in [BlockFormat::Q8Step, BlockFormat::Bf16] {
        let mut layer = Vec::new();
        let mut flops_layer = 0.0;
        for (rows, columns) in shapes {
            let input: Vec<u8> = (0..tokens * columns)
                .flat_map(|index| ((index % 7) as f32 * 0.125 - 0.4).to_le_bytes())
                .collect();
            let source = filled(device, &input);
            let mut half_input = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half_input)
                    .expect("a conversion")])
                .expect("converted");
            let shape = GemmShape::new(format, tokens, rows, columns)
                .and_then(|shape| shape.with_group_shift(0))
                .expect("a shape");
            let bytes = GemvShape::new(format, rows, columns)
                .expect("a shape")
                .weight_bytes();
            let mut state = 0x9e37_79b9_u32;
            let content: Vec<u8> = (0..bytes)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    // a BF16 weight of a moderate exponent (every other byte the high one)
                    (state >> 24) as u8
                        & if format == BlockFormat::Bf16 {
                            0xBF
                        } else {
                            0xFF
                        }
                })
                .collect();
            let weights = filled(device, &content);
            let output = filled(device, &vec![0_u8; (tokens * rows) as usize * 4]);
            let mut outputs: Vec<MetalBuffer> = (0..4)
                .map(|_| filled(device, &vec![0_u8; (tokens * rows) as usize * 4]))
                .collect();
            let mut best = f64::MAX;
            for _ in 0..4 {
                let dispatches: Vec<_> = outputs
                    .iter_mut()
                    .map(|output| {
                        kernels
                            .gemm_mpp_f16(shape, &weights, &half_input, output)
                            .expect("a dispatch")
                    })
                    .collect();
                best = best.min(device.run(&dispatches).expect("ran").gpu_seconds / 4.0);
            }
            let flops = 2.0 * f64::from(tokens) * f64::from(rows) * f64::from(columns);
            flops_layer += flops;
            // cold weights: four copies, one a dispatch, so no dispatch finds its weights in a cache the one before
            // filled (a served pass reads each matrix once)
            let copies: Vec<MetalBuffer> = (0..4_u8)
                .map(|copy| {
                    filled(
                        device,
                        &content
                            .iter()
                            .map(|byte| byte ^ (copy & 0x0F))
                            .collect::<Vec<u8>>(),
                    )
                })
                .collect();
            for tile in [128_usize, 64] {
                let mut cold = f64::MAX;
                for _ in 0..4 {
                    let dispatches: Vec<_> = outputs
                        .iter_mut()
                        .zip(&copies)
                        .map(|(output, weights)| {
                            kernels
                                .gemm_mpp_f16_tiled(shape, tile, weights, &half_input, output)
                                .expect("a dispatch")
                        })
                        .collect();
                    cold = cold.min(device.run(&dispatches).expect("ran").gpu_seconds / 4.0);
                }
                eprintln!(
                    "PASSGEMM {format:?} (cold weights, tile {tile}) {tokens}x{rows}x{columns}: {:.3} ms, {:.1} TFLOPS",
                    cold * 1e3,
                    flops / cold / 1e12
                );
            }
            let mut narrow = f64::MAX;
            for _ in 0..4 {
                let dispatches: Vec<_> = outputs
                    .iter_mut()
                    .map(|output| {
                        kernels
                            .gemm_mpp_f16_tiled(shape, 64, &weights, &half_input, output)
                            .expect("a dispatch")
                    })
                    .collect();
                narrow = narrow.min(device.run(&dispatches).expect("ran").gpu_seconds / 4.0);
            }
            eprintln!(
                "PASSGEMM {format:?} (tile {} served, 64 here) {tokens}x{rows}x{columns}: {:.3} ms, {:.1} TFLOPS",
                kernels.token_tile_of(shape),
                narrow * 1e3,
                flops / narrow / 1e12
            );
            for (label, library) in &probes {
                let mut probe = f64::MAX;
                for _ in 0..4 {
                    let dispatches: Vec<_> = outputs
                        .iter_mut()
                        .map(|output| {
                            library
                                .gemm_mpp_f16(shape, &weights, &half_input, output)
                                .expect("a dispatch")
                        })
                        .collect();
                    probe = probe.min(device.run(&dispatches).expect("ran").gpu_seconds / 4.0);
                }
                eprintln!(
                    "PASSGEMM {format:?} ({label}) {tokens}x{rows}x{columns}: {:.3} ms, {:.1} TFLOPS",
                    probe * 1e3,
                    flops / probe / 1e12
                );
            }
            eprintln!(
                "PASSGEMM {format:?} {tokens}x{rows}x{columns}: {:.3} ms, {:.1} TFLOPS",
                best * 1e3,
                flops / best / 1e12
            );
            layer.push((shape, weights, half_input, output));
        }
        let mut best = f64::MAX;
        for _ in 0..4 {
            let dispatches: Vec<_> = layer
                .iter_mut()
                .map(|(shape, weights, input, output)| {
                    kernels
                        .gemm_mpp_f16(*shape, &*weights, &*input, output)
                        .expect("a dispatch")
                })
                .collect();
            best = best.min(device.run(&dispatches).expect("ran").gpu_seconds);
        }
        eprintln!(
            "PASSGEMM {format:?} layer: {:.3} ms, {:.1} TFLOPS; 36 layers {:.3} s",
            best * 1e3,
            flops_layer / best / 1e12,
            best * 36.0
        );
    }
}

/// **The band order writes the grid order's bits** (`NAX_TILE_BAND`): from `NAX_TILE_BAND_TOKENS` rows the prompt product
/// takes its threadgroups a band of token tiles at a time. A pass of 4,296 token rows (a token-tile count no multiple of
/// the band at either token tile, so a short last band) over three row tiles of 192 weight rows writes its first 4,095
/// rows the bits of a 4,095-row pass, which keeps the grid's order, and every row a finite one, in the Q8 step, BF16,
/// Q4_K and Q6_K.
///
/// **Mutation.** Drop the band's row offset (`within % height`), or take every band whole (`height = tall`): tiles are
/// never computed, their rows stay the NaN the output was filled with, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_tile_band_writes_the_grid_orders_bits() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x7117_4296);
    let (rows, columns, below, banded) = (192_u32, 6_144_u32, 4_095_u32, 4_296_u32);
    for format in [
        BlockFormat::Q8Step,
        BlockFormat::Bf16,
        BlockFormat::Q4K,
        BlockFormat::Q6K,
    ] {
        if !kernels.mpp_gemm_serves(format, rows, columns) {
            eprintln!("{format:?}: the matrix-unit kernels do not serve it here: skipped");
            continue;
        }
        let matrix = match format {
            BlockFormat::Q8Step | BlockFormat::Bf16 => {
                tile_residents(&mut numbers, rows, columns)
                    .into_iter()
                    .find(|(_, at, _)| *at == format)
                    .expect("a resident")
                    .2
            }
            _ => block_matrix(&mut numbers, format, rows, columns),
        };
        let weights = filled(device, &matrix);
        let input: Vec<f32> = crate::test_support::round_half(
            &(0..banded * columns)
                .map(|_| numbers.signed_unit())
                .collect::<Vec<f32>>(),
        );
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (banded * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(banded * columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it converts");
        let mut answers = Vec::new();
        for tokens in [below, banded] {
            let shape = GemmShape::new(format, tokens, rows, columns)
                .and_then(|shape| shape.with_group_shift(0))
                .expect("a shape");
            let mut output = filled(device, &vec![0xff_u8; (tokens * rows) as usize * 4]);
            device
                .run(&[kernels
                    .gemm_mpp_f16(shape, &weights, &half, &mut output)
                    .expect("a dispatch")])
                .expect("it runs");
            answers.push(read(&output));
        }
        assert!(
            answers
                .iter()
                .all(|answer| answer.iter().all(|value| value.is_finite())),
            "{format:?}: every row written"
        );
        for (index, (grid, band)) in answers[0].iter().zip(&answers[1]).enumerate() {
            assert_eq!(
                grid.to_bits(),
                band.to_bits(),
                "{format:?}: element {index} differs between {below} and {banded} rows"
            );
        }
    }
}

/// **A row's bits at the long pass's edge** (`kernels::MPP_LONG_PASS_COLUMNS`): the served product (`gemm_mpp_f16`,
/// whose token tile follows the pass's rows) of 6,144 columns over 4,095 and 4,096 token rows in the Q8 step, BF16,
/// Q4_K and Q6_K, writes every shared row the same bits, and the same bits as those rows' first 64 alone. Where the rule
/// reaches (Q4_K, on more than 16 cores) the two passes are asserted to run in different tiles, so the edge itself is
/// held; the other formats keep the wave model's tile on both sides, and their bits are still compared.
#[test]
#[ignore = "opens the Metal device"]
fn a_rows_bits_hold_across_the_long_pass_edge() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x7117_4096);
    let (rows, columns) = (64_u32, 6_144_u32);
    for (format, edge) in [
        (BlockFormat::Q8Step, 4_096_u32),
        (BlockFormat::Bf16, 4_096),
        (BlockFormat::Q4K, 4_096),
        (BlockFormat::Q6K, 4_096),
    ] {
        if !kernels.mpp_gemm_serves(format, 64, columns) {
            eprintln!("{format:?}: the matrix-unit kernels do not serve it here: skipped");
            continue;
        }
        let matrix = match format {
            BlockFormat::Q8Step | BlockFormat::Bf16 => {
                tile_residents(&mut numbers, rows, columns)
                    .into_iter()
                    .find(|(_, at, _)| *at == format)
                    .expect("a resident")
                    .2
            }
            _ => block_matrix(&mut numbers, format, rows, columns),
        };
        let weights = filled(device, &matrix);
        let input: Vec<f32> = crate::test_support::round_half(
            &(0..edge * columns)
                .map(|_| numbers.signed_unit())
                .collect::<Vec<f32>>(),
        );
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (edge * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(edge * columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it converts");
        let mut tiles = Vec::new();
        let mut answers = Vec::new();
        for tokens in [64, edge - 1, edge] {
            let shape = GemmShape::new(format, tokens, rows, columns)
                .and_then(|shape| shape.with_group_shift(0))
                .expect("a shape");
            tiles.push(kernels.token_tile_of(shape));
            let mut output = filled(device, &vec![0xff_u8; (tokens * rows) as usize * 4]);
            device
                .run(&[kernels
                    .gemm_mpp_f16(shape, &weights, &half, &mut output)
                    .expect("a dispatch")])
                .expect("it runs");
            answers.push(read(&output));
        }
        if format == BlockFormat::Q4K && kernels.gpu_cores().is_some_and(|cores| cores > 16) {
            assert_ne!(
                tiles[1], tiles[2],
                "{format:?}: the edge runs in one tile ({tiles:?})"
            );
        }
        let shared = ((edge - 1) * rows) as usize;
        for (index, (below, at)) in answers[1].iter().zip(&answers[2][..shared]).enumerate() {
            assert_eq!(
                below.to_bits(),
                at.to_bits(),
                "{format:?}: element {index} differs between {} and {edge} rows",
                edge - 1
            );
        }
        for (index, alone) in answers[0].iter().enumerate() {
            assert_eq!(
                alone.to_bits(),
                answers[2][index].to_bits(),
                "{format:?}: element {index} differs between 64 rows alone and {edge}"
            );
        }
        assert!(
            answers[2].iter().all(|value| value.is_finite()),
            "{format:?}: finite rows"
        );
        eprintln!("{format:?}: the long pass's edge holds the bits (tiles {tiles:?})");
    }
}

/// **The two token tiles at long passes** (diagnostic, prints `TILESCAN`): each product forced to the wide and the
/// narrow tile (the same bits, `the_two_token_tiles_write_the_same_bits_in_every_format`) at 512 to 8,192 rows, best of
/// four runs of four dispatches, beside the tile `token_tile_of` serves.
#[test]
#[ignore = "a timing diagnostic"]
fn token_tiles_at_long_passes() {
    let Opened {
        device, kernels, ..
    } = &open!();
    scan_token_tiles(
        device,
        kernels,
        &[
            (4_096_u32, 2_560_u32),
            (1_024, 2_560),
            (2_560, 4_096),
            (9_728, 2_560),
            (2_560, 9_728),
            (3_072, 1_024),
            (1_024, 3_072),
            (5_120, 17_408),
        ],
        &[
            BlockFormat::Q8Step,
            BlockFormat::Bf16,
            BlockFormat::Q4K,
            BlockFormat::Q6K,
        ],
        &[512, 1_024, 2_048, 4_096, 8_192],
    );
}

/// **The two token tiles at Gemma 4 E2B's `Q4_0` products** (diagnostic, prints `TILESCAN`): its query, key and value,
/// output, gate and up, down and per-layer products at the passes it serves (256 and 512 rows), as
/// [`token_tiles_at_long_passes`] measures them.
#[test]
#[ignore = "a timing diagnostic"]
fn token_tiles_at_gemma4_products() {
    let Opened {
        device, kernels, ..
    } = &open!();
    scan_token_tiles(
        device,
        kernels,
        &[
            (2_048_u32, 1_536_u32),
            (4_096, 1_536),
            (256, 1_536),
            (512, 1_536),
            (1_536, 2_048),
            (1_536, 4_096),
            (6_144, 1_536),
            (12_288, 1_536),
            (1_536, 6_144),
            (1_536, 12_288),
            (1_536, 256),
        ],
        &[BlockFormat::Q40],
        &[256, 512, 1_024],
    );
}

/// Each `(rows, columns)` product of each format forced to the wide and the narrow tile at each token count, best of
/// four runs of four dispatches, beside the tile `token_tile_of` serves.
fn scan_token_tiles(
    device: &MetalDevice,
    kernels: &KernelSet,
    shapes: &[(u32, u32)],
    formats: &[BlockFormat],
    token_counts: &[u32],
) {
    for &(rows, columns) in shapes {
        for &format in formats {
            let bytes = GemvShape::new(format, rows, columns)
                .expect("a shape")
                .weight_bytes();
            let mut state = 0x9e37_79b9_u32;
            let content: Vec<u8> = (0..bytes)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                        & if format == BlockFormat::Bf16 {
                            0xBF
                        } else {
                            0xFF
                        }
                })
                .collect();
            let weights = filled(device, &content);
            for &tokens in token_counts {
                if !kernels.mpp_gemm_serves(format, tokens, columns) {
                    continue;
                }
                let half_input = filled(device, &vec![0x3c_u8; (tokens * columns) as usize * 2]);
                let shape = GemmShape::new(format, tokens, rows, columns)
                    .and_then(|shape| shape.with_group_shift(0))
                    .expect("a shape");
                let mut outputs: Vec<MetalBuffer> = (0..4)
                    .map(|_| filled(device, &vec![0_u8; (tokens * rows) as usize * 4]))
                    .collect();
                let mut times = [f64::MAX; 2];
                // alternate the tiles so neither always runs on a warmer device
                for _ in 0..4 {
                    for (at, tile) in [128_usize, 64].into_iter().enumerate() {
                        let dispatches: Vec<_> = outputs
                            .iter_mut()
                            .map(|output| {
                                kernels
                                    .gemm_mpp_f16_tiled(shape, tile, &weights, &half_input, output)
                                    .expect("a dispatch")
                            })
                            .collect();
                        times[at] =
                            times[at].min(device.run(&dispatches).expect("ran").gpu_seconds / 4.0);
                    }
                }
                eprintln!(
                    "TILESCAN {format:?} {tokens}x{rows}x{columns} served={} wide={:.1}us narrow={:.1}us narrow/wide={:.3}",
                    kernels.token_tile_of(shape),
                    times[0] * 1e6,
                    times[1] * 1e6,
                    times[1] / times[0]
                );
            }
        }
    }
}

/// The single-token decode product's weight bandwidth per shape (diagnostic, prints `DECODEGEMV`):
/// distinct weight copies totalling over 1.5 GB in one command buffer, so no cache holds them.
#[test]
#[ignore = "a timing diagnostic"]
fn decode_product_bandwidth_by_shape() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let large = [
        (14_336_u32, 4_096_u32),
        (4_096, 14_336),
        (4_096, 4_096),
        (1_024, 4_096),
        (32_000, 4_096),
    ];
    // Gemma 4 E2B's Q4_0 products: q, o, gate and up, down, k and v, the per-layer gate and projection
    let gemma4 = [
        (2_048_u32, 1_536_u32),
        (4_096, 1_536),
        (1_536, 2_048),
        (1_536, 4_096),
        (6_144, 1_536),
        (12_288, 1_536),
        (1_536, 6_144),
        (1_536, 12_288),
        (256, 1_536),
        (1_536, 256),
    ];
    for (format, shapes) in [
        (BlockFormat::Q4K, &large[..]),
        (BlockFormat::Q6K, &large[..]),
        (BlockFormat::Q40, &gemma4[..]),
    ] {
        for &(rows, columns) in shapes {
            let shape = GemvShape::new(format, rows, columns).expect("a shape");
            let bytes = shape.weight_bytes();
            let copies = (1_500_000_000 / bytes).clamp(2, 64);
            let mut state = 0x9e37_79b9_u32;
            let content: Vec<u8> = (0..bytes)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                })
                .collect();
            let weights: Vec<MetalBuffer> = (0..copies).map(|_| filled(device, &content)).collect();
            // the served tile: a format whose tile reads the float activations reads a float row
            let floats = kernels.nax_decode_reads_f32(format);
            let input = if floats {
                filled(device, &f32_bytes(&vec![1.0_f32; columns as usize]))
            } else {
                filled(device, &vec![0x3c_u8; columns as usize * 2])
            };
            let mut outputs: Vec<MetalBuffer> = (0..copies)
                .map(|_| filled(device, &vec![0_u8; rows as usize * 4]))
                .collect();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let dispatches: Vec<_> = weights
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(w, o)| {
                        if floats {
                            kernels.gemv_nax_decode_f32(shape, 1, w, &input, o)
                        } else {
                            kernels.gemv_nax_decode(shape, 1, w, &input, o)
                        }
                        .expect("a dispatch")
                    })
                    .collect();
                best = best.min(device.run(&dispatches).expect("ran").gpu_seconds / copies as f64);
            }
            eprintln!(
                "DECODEGEMV {format:?} {rows}x{columns}: {:.1} us, {:.0} GB/s",
                best * 1e6,
                bytes as f64 / best / 1e9
            );
        }
    }
}

/// The verify product's time against the row count (diagnostic, prints `VERIFYROWS`): the decode
/// product at 1..32 rows over cold weight copies, so a step in time at some width shows.
#[test]
#[ignore = "a timing diagnostic"]
fn verify_product_time_by_rows() {
    let Opened {
        device, kernels, ..
    } = &open!();
    for (rows, columns) in [
        (14_336_u32, 4_096_u32),
        (4_096, 14_336),
        (4_096, 4_096),
        (1_024, 4_096),
    ] {
        let shape = GemvShape::new(BlockFormat::Q4K, rows, columns).expect("a shape");
        let bytes = shape.weight_bytes();
        let copies = (1_500_000_000 / bytes).clamp(2, 64);
        let mut state = 0x9e37_79b9_u32;
        let content: Vec<u8> = (0..bytes)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect();
        let weights: Vec<MetalBuffer> = (0..copies).map(|_| filled(device, &content)).collect();
        let input = filled(device, &vec![0x3c_u8; 256 * columns as usize * 2]);
        let mut outputs: Vec<MetalBuffer> = (0..copies)
            .map(|_| filled(device, &vec![0_u8; 256 * rows as usize * 4]))
            .collect();
        for tokens in [1_u32, 8, 16, 17, 32, 33, 64, 128, 256] {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let dispatches: Vec<_> = weights
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(w, o)| {
                        kernels
                            .gemv_nax_decode(shape, tokens, w, &input, o)
                            .expect("a dispatch")
                    })
                    .collect();
                best = best.min(device.run(&dispatches).expect("ran").gpu_seconds / copies as f64);
            }
            eprintln!(
                "VERIFYROWS {rows}x{columns} rows {tokens}: {:.1} us",
                best * 1e6
            );
        }
    }
}

/// The split decode attention's time by context length (diagnostic, prints `DECODEATTN`): one row
/// over `history` positions of an f16 cache, several distinct layers' caches so no cache holds them.
#[test]
#[ignore = "a timing diagnostic"]
fn decode_attention_time_by_context() {
    let Opened {
        device, kernels, ..
    } = &open!();
    for (name, query_heads, kv_heads, width) in
        [("27B", 24_u32, 4_u32, 256_u32), ("Bielik", 32, 8, 128)]
    {
        for history in [2_047_u32, 8_191, 32_767, 131_071] {
            let block_positions = crate::placement::METAL_BLOCK_POSITIONS as u32;
            let positions = history + 1;
            let row_elements = kv_heads * width;
            let blocks = positions.div_ceil(block_positions);
            let paging = crate::shape::KvPaging::new(row_elements, block_positions, blocks)
                .expect("a paging");
            let cache_bytes = paging.key_cache_bytes();
            let layers = (3_000_000_000 / (2 * cache_bytes)).clamp(1, 12);
            let shape = AttentionShape::new(
                query_heads,
                kv_heads,
                width,
                1,
                history,
                (width as f32).sqrt().recip(),
            )
            .expect("a shape");
            let table: Vec<u32> = (0..paging.table_entries(positions)).collect();
            let table_buffer = filled(
                device,
                &table
                    .iter()
                    .flat_map(|entry| entry.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let query = filled(device, &vec![0x3e_u8; (query_heads * width) as usize * 4]);
            let mut state = 0x9e37_79b9_u32;
            let mut halves = |bytes: usize| -> Vec<u8> {
                (0..bytes / 2)
                    .flat_map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        // A finite half of magnitude 0.5-1 with either sign.
                        let bits = ((state >> 16) as u16 & 0x83ff) | 0x3800;
                        bits.to_le_bytes()
                    })
                    .collect()
            };
            let keys: Vec<MetalBuffer> = (0..layers)
                .map(|_| filled(device, &halves(cache_bytes)))
                .collect();
            let values: Vec<MetalBuffer> = (0..layers)
                .map(|_| filled(device, &halves(cache_bytes)))
                .collect();
            let mut partials = device
                .allocate(KernelSet::attention_chunk_bytes(shape).max(4))
                .expect("partials");
            let mut output = filled(device, &vec![0_u8; (query_heads * width) as usize * 4]);
            let mut best = f64::MAX;
            let mut combine_best = f64::MAX;
            for _ in 0..4 {
                let mut total = 0.0;
                let mut combine = 0.0;
                for layer in 0..layers {
                    total += device
                        .run(&[kernels
                            .attention_chunk_partials(
                                shape,
                                paging,
                                &query,
                                &table_buffer,
                                (&keys[layer], &values[layer]),
                                &mut partials,
                            )
                            .expect("a dispatch")])
                        .expect("ran")
                        .gpu_seconds;
                    let joined = device
                        .run(&[kernels
                            .attention_chunk_combine(shape, paging, &partials, &mut output)
                            .expect("a dispatch")])
                        .expect("ran")
                        .gpu_seconds;
                    total += joined;
                    combine += joined;
                }
                best = best.min(total / layers as f64);
                combine_best = combine_best.min(combine / layers as f64);
            }
            let bytes = 2.0 * f64::from(positions) * f64::from(row_elements) * 2.0;
            // The last layer's output, so a kernel change can be checked bit for bit.
            let checksum = read_f32s(&output)
                .iter()
                .fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
                    (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3)
                });
            eprintln!("DECODEATTNSUM {name} history {history}: {checksum:016x}");
            eprintln!(
                "DECODEATTN {name} history {history}: {:.3} ms a layer (combine {:.3}), {:.0} GB/s of K+V",
                best * 1e3,
                combine_best * 1e3,
                bytes / best / 1e9
            );
        }
    }
}

/// Prompt attention of one 256-row chunk over a long cache (diagnostic, prints `PREFILLATTN`): the
/// matrix-unit paged kernel a prefill chunk runs, the caches of several layers so none stays cached.
#[test]
#[ignore = "a timing diagnostic"]
fn prefill_attention_time_by_context() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let tokens = 256_u32;
    for (name, query_heads, kv_heads, width) in
        [("27B", 24_u32, 4_u32, 256_u32), ("Bielik", 32, 8, 128)]
    {
        for history in [2_048_u32, 8_192, 32_768, 122_880] {
            let block_positions = crate::placement::METAL_BLOCK_POSITIONS as u32;
            let positions = history + tokens;
            let row_elements = kv_heads * width;
            let blocks = positions.div_ceil(block_positions);
            let paging = crate::shape::KvPaging::new(row_elements, block_positions, blocks)
                .expect("a paging");
            let cache_bytes = paging.key_cache_bytes();
            let layers = (3_000_000_000 / (2 * cache_bytes)).clamp(1, 12);
            let shape = AttentionShape::new(
                query_heads,
                kv_heads,
                width,
                tokens,
                history,
                (width as f32).sqrt().recip(),
            )
            .expect("a shape");
            let table: Vec<u32> = (0..paging.table_entries(positions)).collect();
            let table_buffer = filled(
                device,
                &table
                    .iter()
                    .flat_map(|entry| entry.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let query = filled(
                device,
                &vec![0x3e_u8; (tokens * query_heads * width) as usize * 4],
            );
            let mut state = 0x9e37_79b9_u32;
            let mut halves = |bytes: usize| -> Vec<u8> {
                (0..bytes / 2)
                    .flat_map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let bits = ((state >> 16) as u16 & 0x83ff) | 0x3800;
                        bits.to_le_bytes()
                    })
                    .collect()
            };
            let keys: Vec<MetalBuffer> = (0..layers)
                .map(|_| filled(device, &halves(cache_bytes)))
                .collect();
            let values: Vec<MetalBuffer> = (0..layers)
                .map(|_| filled(device, &halves(cache_bytes)))
                .collect();
            let mut output = filled(
                device,
                &vec![0_u8; (tokens * query_heads * width) as usize * 4],
            );
            let mut best = f64::MAX;
            for _ in 0..3 {
                let mut total = 0.0;
                for layer in 0..layers {
                    total += device
                        .run(&[kernels
                            .attention_paged(
                                shape,
                                paging,
                                &query,
                                &table_buffer,
                                (&keys[layer], &values[layer]),
                                &mut output,
                            )
                            .expect("a dispatch")])
                        .expect("ran")
                        .gpu_seconds;
                }
                best = best.min(total / layers as f64);
            }
            let pairs: f64 = (0..tokens).map(|row| f64::from(history + row + 1)).sum();
            let flops = 4.0 * f64::from(query_heads) * f64::from(width) * pairs;
            eprintln!(
                "PREFILLATTN {name} chunk {tokens} after {history}: {:.3} ms a layer, {:.1} TFLOPS, {:.0} rows/s a layer",
                best * 1e3,
                flops / best / 1e12,
                f64::from(tokens) / best
            );
        }
    }
}

/// What one tiny dispatch costs in a serial command buffer (diagnostic, prints `DISPATCHCOST`).
#[test]
#[ignore = "a timing diagnostic"]
fn dispatch_cost_of_a_tiny_kernel() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let source = filled(device, &vec![0_u8; 5120 * 4]);
    for count in [100_usize, 1200] {
        let mut outputs: Vec<MetalBuffer> = (0..count)
            .map(|_| filled(device, &vec![0_u8; 5120 * 2]))
            .collect();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let dispatches: Vec<_> = outputs
                .iter_mut()
                .map(|output| {
                    kernels
                        .convert_f16(5120, &source, output)
                        .expect("dispatch")
                })
                .collect();
            best = best.min(device.run(&dispatches).expect("ran").gpu_seconds);
        }
        eprintln!(
            "DISPATCHCOST {count} dispatches: {:.3} ms, {:.2} us each",
            best * 1e3,
            best / count as f64 * 1e6
        );
    }
}

#[test]
#[ignore = "a timing, not a check"]
fn decode_bandwidth_of_the_vector_products() {
    let Opened {
        device, kernels, ..
    } = &open!();
    for (rows, columns) in [
        (17_408_u32, 5_120_u32),
        (5_120, 17_408),
        (8_192, 5_120),
        (5_120, 6_144),
        // Bielik 7B: the query/output, key/value, gate/up, down and vocabulary products.
        (4_096, 4_096),
        (1_024, 4_096),
        (14_336, 4_096),
        (4_096, 14_336),
        (32_128, 4_096),
        // The same bytes as one dispatch: query+key+value, and gate+up.
        (6_144, 4_096),
        (28_672, 4_096),
    ] {
        let input: Vec<u8> = (0..columns)
            .flat_map(|index| ((index % 7) as f32 * 0.125 - 0.4).to_le_bytes())
            .collect();
        let source = filled(device, &input);
        let mut half = filled(device, &vec![0_u8; columns as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(columns, &source, &mut half)
                .expect("a conversion")])
            .expect("converted");
        for format in [
            BlockFormat::Q4K,
            BlockFormat::Q6K,
            BlockFormat::Q8Step,
            BlockFormat::Mxfp4,
            BlockFormat::Nvfp4,
            BlockFormat::Bf16,
        ] {
            let shape = GemvShape::new(format, rows, columns)
                .and_then(|shape| shape.with_group_shift(0))
                .expect("a shape");
            let bytes = shape.weight_bytes();
            let matrices: Vec<MetalBuffer> = (0..16)
                .map(|index| {
                    let mut state = 0x9e37_79b9_u32.wrapping_mul(index + 1);
                    let content: Vec<u8> = (0..bytes)
                        .map(|_| {
                            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            (state >> 24) as u8
                        })
                        .collect();
                    filled(device, &content)
                })
                .collect();
            let mut outputs: Vec<MetalBuffer> = (0..16)
                .map(|_| filled(device, &vec![0_u8; rows as usize * 4]))
                .collect();
            {
                if !kernels.nax_decode_serves(format, columns) {
                    continue;
                }
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let dispatches: Vec<_> = matrices
                        .iter()
                        .zip(outputs.iter_mut())
                        .map(|(matrix, output)| {
                            kernels
                                .gemv_nax_decode(shape, 1, matrix, &half, output)
                                .expect("a dispatch")
                        })
                        .collect();
                    let seconds = device.run(&dispatches).expect("ran").gpu_seconds;
                    best = best.min(seconds);
                }
                eprintln!(
                    "DECODEBW {rows}x{columns} {format:?} matrix-unit decode: {:.2} GB/s ({:.3} ms a {:.1} MB matrix)",
                    16.0 * bytes as f64 / best / 1e9,
                    best / 16.0 * 1e3,
                    bytes as f64 / 1e6,
                );
            }
        }
    }
}

/// **The matrix-unit decode product of the FP4 residents gives the bits it gave before its weights
/// were formed by vector loads**: an FNV-1a hash of every output of fixed random matrices (two
/// reduction widths, three batch sizes, both group shifts the engines use) is pinned, so the
/// kernel's arithmetic (half weights, the unit's float sums, their order) cannot drift while its
/// loads are reshaped.
///
/// **Mutation.** Form a weight from the wrong nibble or scale, or change the order two split
/// groups' partial sums meet in: the hash moves.
#[test]
#[ignore = "opens the Metal device"]
fn the_matrix_unit_decode_of_the_fp4_residents_gives_the_pinned_bits() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Mxfp4, 768) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_f9fa);
    let mut mismatches = Vec::new();
    // The unit's accumulation differs by hardware (`matrix-accumulation-probe`): one pin per answer.
    let ordered = crate::test_support::accumulation_is_ordered(device, kernels).expect("a probe");
    eprintln!("accumulation ordered in float: {ordered}");
    let (mxfp4_pin, nvfp4_pin) = if ordered {
        (MXFP4_DECODE_BITS_ORDERED, NVFP4_DECODE_BITS_ORDERED)
    } else {
        (MXFP4_DECODE_BITS, NVFP4_DECODE_BITS)
    };
    for (fp, pinned) in [(Fp::Mxfp4, mxfp4_pin), (Fp::Nvfp4, nvfp4_pin)] {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for (rows, columns, shift) in [(96_u32, 768_u32, 5_u32), (160, 4096, 0)] {
            let (resident, _) = matrix(fp, &mut numbers, rows, columns);
            let packed = filled(device, &resident);
            let shape = GemvShape::new(fp.format(), rows, columns)
                .and_then(|shape| shape.with_group_shift(shift))
                .expect("a shape");
            let tokens_all = 20_u32;
            let input_bytes: Vec<u8> = (0..tokens_all * columns)
                .flat_map(|_| numbers.signed_unit().to_le_bytes())
                .collect();
            let source = filled(device, &input_bytes);
            let mut half = filled(device, &vec![0_u8; (tokens_all * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens_all * columns, &source, &mut half)
                    .expect("a conversion")])
                .expect("converted");
            for tokens in [1_u32, 5, 20] {
                let mut output = filled(device, &vec![0_u8; (tokens * rows) as usize * 4]);
                device
                    .run(&[kernels
                        .gemv_nax_decode(shape, tokens, &packed, &half, &mut output)
                        .expect("a dispatch")])
                    .expect("ran");
                for byte in output.as_bytes() {
                    hash = (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        eprintln!("DECODEBITS {fp:?} {hash:#018x}");
        if hash != pinned {
            mismatches.push(format!("{fp:?} {hash:#018x} against {pinned:#018x}"));
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:?}");
}

// Re-pinned 2026-10-26: the small-matrix K split of the FP4 decode kernels went from sixteen groups to
// eight (the sum's order over K, within the exact-sum tolerance; 404 against 371 GB/s). Before:
// MXFP4 0x1ffd_0a80_a3a7_d33f, NVFP4 0xad2d_2705_386a_6756.
const MXFP4_DECODE_BITS: u64 = 0x71b5_4712_9cda_3fca;
const NVFP4_DECODE_BITS: u64 = 0x2d61_cbc7_fc13_d08f;
// The same digests on a unit that adds a tile's products in ascending order in float (Apple M4,
// observed 2026-11-03; the M5 forced onto the same staging reproduces the pins above).
const MXFP4_DECODE_BITS_ORDERED: u64 = 0x5763_62a1_166a_ee66;
const NVFP4_DECODE_BITS_ORDERED: u64 = 0x391b_2b79_a406_c1a2;

/// One matrix of every format the prompt product's token tile is chosen for beyond the K-quants
/// (`the_narrow_token_tile_writes_the_bits_of_the_wide_one` holds those): the Q8 step, BF16, MXFP4,
/// NVFP4 and the affine settings, as resident bytes the kernels read (group shift 5).
fn tile_residents(
    numbers: &mut Numbers,
    rows: u32,
    columns: u32,
) -> Vec<(String, BlockFormat, Vec<u8>)> {
    use tenta_execution_artifact::AffineResident;
    let mut all = Vec::new();
    // Q8 step: any quants, the half scale of each 32-wide sub-block a normal number
    let q8 = BlockFormat::Q8Step;
    let mut bytes = vec![0_u8; rows as usize * (columns / 256) as usize * q8.block_bytes()];
    numbers.bytes(&mut bytes);
    for block in bytes.chunks_exact_mut(q8.block_bytes()) {
        for scale in block[..16].as_chunks_mut::<2>().0 {
            let bits = 0x2000_u16 + (numbers.signed_unit().abs() * 2000.0) as u16;
            *scale = bits.to_le_bytes();
        }
    }
    all.push(("Q8Step".to_owned(), q8, bytes));
    // Gemma 4's planes' blocks (Q4_0 with a normal half scale of either sign a block, and F16), under the test's
    // group shift: the tiles cut the grid alike whatever the rows' layout
    for format in [BlockFormat::Q40, BlockFormat::F16] {
        let (bytes, _) = super::gemma4_product::plane(numbers, format, rows, columns);
        all.push((format!("{format:?}"), format, bytes));
    }
    for fp in [Fp::Bf16, Fp::Mxfp4, Fp::Nvfp4] {
        all.push((
            format!("{fp:?}"),
            fp.format(),
            matrix(fp, numbers, rows, columns).0,
        ));
    }
    for (bits, group) in [(4_u32, 64_usize), (8, 128), (3, 32)] {
        let steps = columns as usize / 128;
        let header = 8 * (128 / group);
        let stride = header + 16 * bits as usize;
        let mut bytes = vec![0_u8; (rows as usize).div_ceil(32) * 32 * steps * stride];
        for row in 0..rows as usize {
            for step in 0..steps {
                let at = ((row / 32 * steps + step) * 32 + row % 32) * stride;
                for g in 0..128 / group {
                    let scale = (1 + (row + step + g) % 3) as f32 / 256.0;
                    let bias = ((row * 3 + step + g) % 7) as f32 / 32.0 - 0.125;
                    bytes[at + 8 * g..at + 8 * g + 4].copy_from_slice(&scale.to_le_bytes());
                    bytes[at + 8 * g + 4..at + 8 * g + 8].copy_from_slice(&bias.to_le_bytes());
                    for c in g * group..(g + 1) * group {
                        let q = ((row * 17 + step * 13 + c * 7) as u32) & ((1 << bits) - 1);
                        let chunk = c / 8;
                        let start = at + header + (chunk % 2 * 8 + chunk / 2) * bits as usize;
                        for bit in 0..bits as usize {
                            let position = (c % 8) * bits as usize + bit;
                            bytes[start + position / 8] |=
                                (((q >> bit) & 1) as u8) << (position % 8);
                        }
                    }
                }
            }
        }
        all.push((
            format!("Affine {bits} bits group {group}"),
            BlockFormat::Affine(AffineResident::new(bits, group).expect("an exact setting")),
            bytes,
        ));
    }
    all
}

/// **The two token tiles of the prompt product write the same bits in every format that has both**
/// (the K-quants are held by `the_narrow_token_tile_writes_the_bits_of_the_wide_one`): the Q8 step the
/// Gemma encoder holds, BF16, MXFP4, NVFP4 and three affine settings, token counts that end a tile,
/// cross one and fall short of one, a row count that is not a tile. The tile choice (`token_tile_for`)
/// is made from the product's format, rows, columns and tokens and the core count, and the encoder passes the packed
/// pass's token count, so the choice follows the pack: it is safe only because of this equality.
#[test]
#[ignore = "opens the Metal device"]
fn the_two_token_tiles_write_the_same_bits_in_every_format() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x7117_f0f0);
    let (rows, columns) = (160_u32, 512_u32);
    let mut compared = 0;
    for (label, format, resident) in tile_residents(&mut numbers, rows, columns) {
        if !kernels.mpp_gemm_serves(format, 64, columns) {
            eprintln!("{label}: the matrix-unit kernels do not serve it here: skipped");
            continue;
        }
        let weights = filled(device, &resident);
        for tokens in [33_u32, 64, 65, 128, 129, 513, 640] {
            let input: Vec<f32> = crate::test_support::round_half(
                &(0..tokens * columns)
                    .map(|_| numbers.signed_unit())
                    .collect::<Vec<f32>>(),
            );
            let source = filled(
                device,
                &input
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half)
                    .expect("a conversion")])
                .expect("it converts");
            let shape = GemmShape::new(format, tokens, rows, columns)
                .and_then(|shape| shape.with_group_shift(5))
                .expect("a shape");
            let mut answers = Vec::new();
            for tile in [128_usize, 64] {
                let mut output = filled(device, &vec![0xff_u8; (tokens * rows) as usize * 4]);
                device
                    .run(&[kernels
                        .gemm_mpp_f16_tiled(shape, tile, &weights, &half, &mut output)
                        .expect("a dispatch")])
                    .expect("it runs");
                answers.push(read(&output));
            }
            assert_eq!(answers[0].len(), (tokens * rows) as usize);
            for (index, (wide, narrow)) in answers[0].iter().zip(&answers[1]).enumerate() {
                assert_eq!(
                    wide.to_bits(),
                    narrow.to_bits(),
                    "{label} {tokens}x{rows}x{columns}: element {index} differs between the tiles"
                );
            }
            compared += 1;
        }
    }
    assert!(compared >= 7, "only {compared} compared");
}

/// **The MXFP4 stage of the prompt product writes, on the device, the bits of the scalar walk for every code under
/// every scale the transcoder admits** (`MXFP4_EXACT_SCALES`, 104..=128): the half4 decode (one half multiply of a
/// code's half, a subnormal for the codes of magnitude 0.5, by the scale carried as a normal half) against the probe
/// library's scalar walk (`MXFP4_STAGE_SCALAR`, the float multiply rounded to half) and against the source's meaning.
/// A matrix of 64 rows by 256 columns whose 512 blocks carry every scale twenty times and more, each block every code
/// twice at rotated places, is multiplied by one-hot rows (token `t` reads column `t` alone), so the product's output
/// is each staged weight itself, `w * 1` summed with zeros in `f32`: exact. Both token tiles. The proof is the
/// shader's own output: a GPU may treat a subnormal half input differently from the float path, which no host model
/// would show. The served source is compiled here without the open-time self-test (which asks the same stage a smaller
/// question, `selftest::mxfp4_stage`), so a wrong stage fails this test by name and is not only a device the self-test
/// refuses and every opened test skips.
#[test]
#[ignore = "opens the Metal device"]
#[allow(clippy::needless_range_loop)] // a token and a row index three tables at once
fn the_mxfp4_stage_writes_the_scalar_bits_for_every_code_and_scale() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let device = &MetalDevice::open_default().expect("the Mac has a supported Metal device");
    let served =
        crate::kernels::KernelSet::compile_probing(device, Some("")).expect("the served source");
    if !served.mpp_gemm_serves(BlockFormat::Mxfp4, 64, 256) {
        eprintln!("\n!!!!!! SKIPPED, NOT PASSED: no matrix-unit product on this device\n");
        return;
    }
    let kernels = &served;
    let scalar =
        crate::kernels::KernelSet::compile_probing(device, Some("#define MXFP4_STAGE_SCALAR 1\n"))
            .expect("the scalar library");
    let (rows, columns) = (64_u32, 256_u32);
    // the transcoder's `MXFP4_EXACT_SCALES` (not re-exported from its crate)
    let scales = 104_u8..=128;
    let span = u32::from(*scales.end() - *scales.start()) + 1;
    let mut source = Vec::new();
    let mut meaning: Vec<Vec<f64>> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for row in 0..rows {
        let mut step = vec![0_u8; Fp::Mxfp4.codes().2];
        for (block, bytes) in step.as_chunks_mut::<17>().0.iter_mut().enumerate() {
            let index = row * 8 + block as u32;
            let scale = *scales.start() + (index % span) as u8;
            bytes[0] = scale;
            let rotation = (index / span) as usize;
            for i in 0..16 {
                let low = ((i + rotation) % 16) as u8;
                let high = ((i + rotation + 8) % 16) as u8;
                bytes[1 + i] = low | (high << 4);
                seen.insert((scale, low));
                seen.insert((scale, high));
            }
        }
        meaning.push(Fp::Mxfp4.decode(&step));
        source.extend(step);
    }
    assert_eq!(
        seen.len(),
        16 * span as usize,
        "every code under every admitted scale"
    );
    let record = record(Fp::Mxfp4, rows, columns);
    let mut resident = vec![0_u8; record.destination_length as usize];
    write_resident_tensor(&record, &source, &mut resident).expect("the producer's transcode");
    let weights = filled(device, &resident);
    let tokens = columns;
    let one_hot: Vec<f32> = (0..tokens * columns)
        .map(|at| {
            if at / columns == at % columns {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let input = filled(
        device,
        &one_hot
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
    device
        .run(&[kernels
            .convert_f16(tokens * columns, &input, &mut half)
            .expect("a conversion")])
        .expect("it converts");
    let shape = GemmShape::new(BlockFormat::Mxfp4, tokens, rows, columns)
        .and_then(|shape| shape.with_group_shift(5))
        .expect("a shape");
    for tile in [128_usize, 64] {
        let mut answers = Vec::new();
        for library in [kernels, &scalar] {
            let mut output = filled(device, &vec![0xff_u8; (tokens * rows) as usize * 4]);
            device
                .run(&[library
                    .gemm_mpp_f16_tiled(shape, tile, &weights, &half, &mut output)
                    .expect("a dispatch")])
                .expect("it runs");
            answers.push(read(&output));
        }
        let mut differing = 0;
        for token in 0..tokens as usize {
            for row in 0..rows as usize {
                let at = token * rows as usize + row;
                let (vector, walk) = (answers[0][at], answers[1][at]);
                if vector.to_bits() != walk.to_bits() {
                    differing += 1;
                    eprintln!(
                        "tile {tile} row {row} column {token}: half4 {vector:e} against scalar {walk:e}"
                    );
                }
                assert_eq!(
                    f64::from(walk),
                    meaning[row][token],
                    "tile {tile} row {row} column {token}: the scalar walk against the source's meaning"
                );
            }
        }
        assert_eq!(
            differing, 0,
            "tile {tile}: elements whose served stage differs from the scalar walk"
        );
    }
}
