// =============================================================================
// File: encoder_device_tests.rs
// Description: Physical differential controls for bidirectional/sliding attention, compensated
//              rotary and encoder reduction/activation kernels, using independent arithmetic.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu encoder_primitives -- --ignored
// =============================================================================

use crate::device::{MetalBuffer, MetalDevice};
use crate::engine::{floats, uploaded};
use crate::kernels::KernelSet;
use crate::shape::{BlockFormat, ENCODER_TILE_WORDS, GatherShape};
use crate::shape::{
    ElementwiseShape, EncoderAttentionShape, KvPaging, RmsNormShape, RotaryPairing, RotaryShape,
};
use tenta_quant::{f32_to_fp16, fp16_to_f32};

fn read(buffer: &MetalBuffer) -> Vec<f32> {
    buffer
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn close(got: &[f32], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len());
    let mut worst = 0.0_f64;
    for (index, (&got, &want)) in got.iter().zip(want).enumerate() {
        assert!(
            got.is_finite() && want.is_finite(),
            "nonfinite index {index}"
        );
        let error = (f64::from(got) - want).abs();
        assert!(
            error <= tolerance,
            "index {index}: {got} versus {want}, error {error}"
        );
        worst = worst.max(error);
    }
    eprintln!(
        "encoder primitive values={} max_error={worst:.9}",
        got.len()
    );
}

#[test]
#[ignore = "opens the designated Metal device; run alone on the Apple GPU"]
#[allow(clippy::too_many_lines)]
fn encoder_primitives_match_independent_arithmetic() {
    let device = MetalDevice::open_default().expect("designated Metal device");
    let kernels = KernelSet::compile(&device).expect("family-7-valid source compiles");
    let mut packed = vec![0x80_u8; 128 * 2 * 272];
    let expected_word = |row: usize, column: usize| {
        let q = ((row * 7 + column * 3) % 255) as i32 - 127;
        q as f32 / 128.0
    };
    for row in 0..128 {
        for step in 0..2 {
            let at = ((row / 32 * 2 + step) * 32 + row % 32) * 272;
            for scale in 0..8 {
                packed[at + scale * 2..at + scale * 2 + 2]
                    .copy_from_slice(&f32_to_fp16(1.0 / 128.0).to_le_bytes());
            }
            for i in 0..256 {
                let q = (expected_word(row, step * 256 + i) * 128.0) as i8;
                packed[at + 16 + i] = (q as u8) ^ 0x80;
            }
        }
    }
    let ids = [127_u32, 0, 65, 31];
    let table = uploaded(&device, &packed).unwrap();
    let tokens = uploaded(
        &device,
        &ids.into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut gathered = device.allocate(ids.len() * 512 * 4).unwrap();
    let gather = GatherShape::new(BlockFormat::Q8Step, 128, 512, ids.len() as u32)
        .unwrap()
        .with_group_shift(5)
        .unwrap();
    device
        .run(&[kernels
            .gather_rows_f32(gather, &table, &tokens, &mut gathered)
            .unwrap()])
        .unwrap();
    let expected: Vec<f64> = ids
        .iter()
        .flat_map(|id| (0..512).map(move |column| f64::from(expected_word(*id as usize, column))))
        .collect();
    close(&read(&gathered), &expected, 0.0);
    for (width, query_heads, kv_heads, tokens, radius, nonzero, causal) in [
        (64, 32, 8, 37, None, true, false),
        (256, 4, 2, 37, Some(512), true, false),
        (512, 4, 1, 37, None, true, false),
        (256, 4, 2, 1025, Some(512), false, false),
        (512, 4, 1, 17, None, false, false),
        (512, 4, 1, 300, None, true, false),
        (128, 16, 8, 37, None, true, true),
        (128, 32, 8, 67, None, true, true),
        (128, 16, 8, 513, None, false, true),
    ] {
        let query_count = tokens * query_heads * width;
        let kv_count = tokens * kv_heads * width;
        let q: Vec<f32> = (0..query_count)
            .map(|i| {
                if nonzero {
                    ((i % 17) as f32 - 8.0) / 32.0
                } else {
                    0.0
                }
            })
            .collect();
        let half_values = |i: usize| f32_to_fp16(((i % 101) as f32 - 50.0) / 128.0);
        let k: Vec<u16> = (0..kv_count).map(half_values).collect();
        let v: Vec<u16> = (0..kv_count).map(|i| half_values(i * 7 + 13)).collect();
        let blocks = tokens.div_ceil(16);
        let paging = KvPaging::new((kv_heads * width) as u32, 16, blocks as u32).unwrap();
        // The blocks in reverse order, so a kernel that found a row by its position and not by the table would read
        // another position's keys.
        let block_table: Vec<u32> = (0..blocks as u32).rev().collect();
        let row_elements = kv_heads * width;
        let padded = |values: &[u16]| {
            let mut bytes = vec![0_u8; paging.key_cache_bytes()];
            for (at, value) in values.iter().enumerate() {
                let position = at / row_elements;
                let row = block_table[position / 16] as usize * 16 + position % 16;
                let to = row * row_elements + at % row_elements;
                bytes[to * 2..to * 2 + 2].copy_from_slice(&value.to_le_bytes());
            }
            bytes
        };
        let query = uploaded(&device, &floats(&q)).unwrap();
        let keys = uploaded(&device, &padded(&k)).unwrap();
        let values = uploaded(&device, &padded(&v)).unwrap();
        let table_bytes: Vec<u8> = block_table.iter().flat_map(|b| b.to_le_bytes()).collect();
        let table = uploaded(&device, &table_bytes).unwrap();
        let mut output = uploaded(&device, &floats(&vec![13.25; query_count])).unwrap();
        let scale = if width == 64 { 0.125 } else { 1.0 };
        // The query rows in windows of 13: a tile is any run of up to 64 rows of an input.
        let windows: Vec<u32> = (0..tokens)
            .step_by(13)
            .flat_map(|first| {
                let rows = (tokens - first).min(13);
                [0, tokens as u32, 0, first as u32, rows as u32]
            })
            .collect();
        let tile_count = windows.len() / ENCODER_TILE_WORDS;
        let tiles = uploaded(
            &device,
            &windows
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        let shape = EncoderAttentionShape::new(
            query_heads as u32,
            kv_heads as u32,
            width as u32,
            tokens as u32,
            tile_count as u32,
            tokens as u32,
            radius,
            scale,
        )
        .unwrap()
        .with_causal(causal);
        device
            .run(&[kernels
                .encoder_attention_paged_f16(
                    shape,
                    paging,
                    &query,
                    &tiles,
                    &table,
                    (&keys, &values),
                    &mut output,
                )
                .unwrap()])
            .unwrap();
        let mut expected = vec![0.0_f64; query_count];
        for row in 0..tokens {
            let start = row.saturating_sub(radius.unwrap_or(u32::MAX) as usize);
            let end = row
                .saturating_add(radius.unwrap_or(u32::MAX) as usize)
                .saturating_add(1)
                .min(if causal { row + 1 } else { tokens });
            for head in 0..query_heads {
                let kv = head / (query_heads / kv_heads);
                let scores: Vec<f64> = (start..end)
                    .map(|position| {
                        (0..width)
                            .map(|column| {
                                f64::from(q[(row * query_heads + head) * width + column])
                                    * f64::from(fp16_to_f32(
                                        k[(position * kv_heads + kv) * width + column],
                                    ))
                            })
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
                let denominator: f64 = weights.iter().sum();
                for column in 0..width {
                    expected[(row * query_heads + head) * width + column] = (start..end)
                        .zip(&weights)
                        .map(|(position, weight)| {
                            weight
                                * f64::from(fp16_to_f32(
                                    v[(position * kv_heads + kv) * width + column],
                                ))
                        })
                        .sum::<f64>()
                        / denominator;
                }
            }
        }
        // On the matrix units (widths 64, 128, 256) the query and the weights are rounded to half.
        let tolerance = if matches!(width, 64 | 128 | 256) {
            2e-4
        } else {
            3e-5
        };
        close(&read(&output), &expected, tolerance);
        eprintln!(
            "attention width={width} tokens={tokens} radius={radius:?} causal={causal} verdict=pass"
        );
    }
    for (width, pairing) in [
        (64, RotaryPairing::Adjacent),
        (128, RotaryPairing::Split),
        (256, RotaryPairing::Split),
        (512, RotaryPairing::Split),
    ] {
        let rates: Vec<f64> = (0..width / 2)
            .map(|p| 1e6_f64.powf(-2.0 * f64::from(p) / f64::from(width)) / std::f64::consts::TAU)
            .collect();
        let split: Vec<f32> = rates
            .iter()
            .flat_map(|x| {
                let hi = *x as f32;
                [hi, (*x - f64::from(hi)) as f32]
            })
            .collect();
        let rate_buffer = uploaded(&device, &floats(&split)).unwrap();
        for position in [0_u32, 8191, 65535] {
            let input: Vec<f32> = (0..width).map(|i| (i as f32 - 13.0) / 1024.0).collect();
            let mut values = uploaded(&device, &floats(&input)).unwrap();
            let shape = RotaryShape::new(1, 1, width, width, pairing).unwrap();
            let positions = uploaded(&device, &position.to_le_bytes()).unwrap();
            device
                .run(&[kernels
                    .encoder_rotary_f32(shape, &positions, &mut values, &rate_buffer)
                    .unwrap()])
                .unwrap();
            let mut expected: Vec<f64> = input.iter().map(|x| f64::from(*x)).collect();
            for (p, rate) in rates.iter().enumerate() {
                let (lo, hi) = if pairing == RotaryPairing::Adjacent {
                    (2 * p, 2 * p + 1)
                } else {
                    (p, p + width as usize / 2)
                };
                let (s, c) = (f64::from(position) * rate * std::f64::consts::TAU).sin_cos();
                expected[lo] = f64::from(input[lo]) * c - f64::from(input[hi]) * s;
                expected[hi] = f64::from(input[lo]) * s + f64::from(input[hi]) * c;
            }
            close(&read(&values), &expected, 2e-5);
        }
    }
    let input: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) / 128.0).collect();
    let left = uploaded(&device, &floats(&input)).unwrap();
    let right = uploaded(&device, &floats(&vec![0.75; 1024])).unwrap();
    let mut output = device.allocate(4096).unwrap();
    for mode in 0..3 {
        device
            .run(&[kernels
                .encoder_elementwise_f32(
                    ElementwiseShape::new(1024).unwrap(),
                    mode,
                    1.25,
                    &left,
                    &right,
                    &mut output,
                )
                .unwrap()])
            .unwrap();
        let expected: Vec<f64> = input
            .iter()
            .map(|x| {
                let x = f64::from(*x);
                match mode {
                    0 => x * 1.25,
                    1 => x * 0.75,
                    _ => {
                        0.5 * x
                            * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh())
                            * 0.75
                    }
                }
            })
            .collect();
        close(&read(&output), &expected, 3e-6);
    }
    let mut mean = device.allocate(128 * 4).unwrap();
    device
        .run(&[kernels
            .encoder_mean_f32(RmsNormShape::new(8, 128, 1e-5).unwrap(), &left, &mut mean)
            .unwrap()])
        .unwrap();
    let expected: Vec<f64> = (0..128)
        .map(|c| (0..8).map(|r| f64::from(input[r * 128 + c])).sum::<f64>() / 8.0)
        .collect();
    close(&read(&mean), &expected, 1e-6);
}

/// **The definition of an affine product's weight** (`affine_weight` of the prompt product and the decode tile): the
/// code, the scale and the bias each as half, `code · scale + bias` rounded to half once (one `fma` in half). The exact
/// sum is taken in `f64` and is an `f32` here (the settings' codes, scales and biases span fewer than 24 bits), so the one
/// rounding to half is `f32_to_fp16`'s. The gather keeps the `f32` weight, `fma(scale, code, bias)`.
fn affine_product_weight(code: u32, scale: f32, bias: f32) -> f32 {
    let half = |value: f32| f64::from(fp16_to_f32(f32_to_fp16(value)));
    let exact = half(code as f32).mul_add(half(scale), half(bias));
    #[allow(clippy::cast_possible_truncation)]
    let narrow = exact as f32;
    assert_eq!(
        f64::from(narrow),
        exact,
        "the setting's weight is not an f32"
    );
    fp16_to_f32(f32_to_fp16(narrow))
}

#[test]
#[ignore = "opens the designated Metal device; run alone on the Apple GPU"]
fn affine_products_and_gather_read_every_exact_setting() {
    use crate::shape::GemmShape;
    use tenta_execution_artifact::AffineResident;
    let device = MetalDevice::open_default().expect("designated Metal device");
    let kernels = KernelSet::compile(&device).expect("family-7-valid source compiles");
    for bits in [2_u32, 3, 4, 5, 6, 8] {
        for group in [32_usize, 64, 128] {
            for columns in [384_usize, 896] {
                let rows = 37_usize;
                let tokens = 67_usize;
                let steps = columns / 128;
                let header = 8 * (128 / group);
                let stride = header + 16 * bits as usize;
                let mut bytes = vec![0_u8; 128 * steps * stride];
                let mut weights = vec![0_f32; rows * columns];
                let mut product_weights = vec![0_f32; rows * columns];
                for row in 0..rows {
                    for step in 0..steps {
                        let at = ((row / 32 * steps + step) * 32 + row % 32) * stride;
                        for g in 0..128 / group {
                            // neither held by half exactly, so the products' rounding of them is read
                            let scale = (1 + (row + step + g) % 3) as f32 / 300.0;
                            let bias = ((row * 3 + step + g) % 7) as f32 / 30.0 - 0.125;
                            bytes[at + 8 * g..at + 8 * g + 4].copy_from_slice(&scale.to_le_bytes());
                            bytes[at + 8 * g + 4..at + 8 * g + 8]
                                .copy_from_slice(&bias.to_le_bytes());
                            for c in g * group..(g + 1) * group {
                                let q = ((row * 17 + step * 13 + c * 7) as u32) & ((1 << bits) - 1);
                                weights[row * columns + step * 128 + c] =
                                    scale.mul_add(q as f32, bias);
                                product_weights[row * columns + step * 128 + c] =
                                    affine_product_weight(q, scale, bias);
                                let chunk = c / 8;
                                let start =
                                    at + header + (chunk % 2 * 8 + chunk / 2) * bits as usize;
                                for bit in 0..bits as usize {
                                    let position = (c % 8) * bits as usize + bit;
                                    bytes[start + position / 8] |=
                                        (((q >> bit) & 1) as u8) << (position % 8);
                                }
                            }
                        }
                    }
                }
                let format = BlockFormat::Affine(AffineResident::new(bits, group).unwrap());
                let table = uploaded(&device, &bytes).unwrap();
                let ids = [36_u32, 0, 31, 32, 36];
                let named = uploaded(
                    &device,
                    &ids.into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect::<Vec<_>>(),
                )
                .unwrap();
                let mut gathered = device.allocate(ids.len() * columns * 4).unwrap();
                let shape = GatherShape::new(format, rows as u32, columns as u32, ids.len() as u32)
                    .unwrap()
                    .with_group_shift(5)
                    .unwrap();
                device
                    .run(&[kernels
                        .gather_rows_f32(shape, &table, &named, &mut gathered)
                        .unwrap()])
                    .unwrap();
                let expected: Vec<f64> = ids
                    .iter()
                    .flat_map(|id| {
                        weights[*id as usize * columns..(*id as usize + 1) * columns]
                            .iter()
                            .map(|x| f64::from(*x))
                    })
                    .collect();
                close(&read(&gathered), &expected, 0.0);
                let input: Vec<f32> = (0..tokens * columns)
                    .map(|i| ((i * 11 % 101) as f32 - 50.0) / 128.0)
                    .collect();
                let operands = uploaded(&device, &floats(&input)).unwrap();
                for count in [1, tokens] {
                    let mut result =
                        uploaded(&device, &floats(&vec![13.25; count * rows])).unwrap();
                    crate::test_support::run_product(
                        &device,
                        &kernels,
                        GemmShape::new(format, count as u32, rows as u32, columns as u32)
                            .unwrap()
                            .with_group_shift(5)
                            .unwrap(),
                        &table,
                        &operands,
                        &mut result,
                    )
                    .unwrap();
                    let mut expected = Vec::with_capacity(count * rows);
                    let mut bound = 1e-6_f64;
                    for token in 0..count {
                        for row in 0..rows {
                            let terms = (0..columns).map(|c| {
                                f64::from(input[token * columns + c])
                                    * f64::from(product_weights[row * columns + c])
                            });
                            let sum: f64 = terms.clone().sum();
                            let absolute: f64 = terms.map(f64::abs).sum();
                            bound = bound.max(2e-6 * absolute + 1e-6);
                            expected.push(sum);
                        }
                    }
                    close(&read(&result), &expected, bound);
                    eprintln!(
                        "affine bits={bits} group={group} columns={columns} rows={rows} tokens={count} bound={bound:.9} verdict=pass"
                    );
                }
            }
        }
    }
    one_accumulator_products_read_their_definition(&device, &kernels);
}

/// **The products of a matrix summed with one accumulator** (`AFFINE_ONE_ACCUMULATOR`: a long-K reducing matrix past
/// `NAXD_SMALL_BYTES` or an 8-bit widening one at most it, split 1) against the host's definition of that order: each token's activations
/// rounded to half, each weight the product's (`affine_product_weight`), one `f32` accumulator from +0.0 adding the
/// products in k order. The matrix unit adds sixteen products of an operation in its own way, so the device stands
/// within a bound of the definition, and of the exact sum, rather than on its bits. One and three tokens take the
/// decode tile, forty the prompt product (`run_product`).
fn one_accumulator_products_read_their_definition(device: &MetalDevice, kernels: &KernelSet) {
    use crate::shape::{GemmShape, GemvShape};
    use tenta_execution_artifact::AffineResident;
    for (bits, group, rows, columns) in [
        (8_u32, 64_usize, 2_050_usize, 16_384_usize),
        (8, 32, 2_040, 14_336),
        (4, 64, 2_070, 28_672),
        (4, 128, 2_050, 32_768),
        (8, 64, 4_100, 2_048),
    ] {
        let format = BlockFormat::Affine(AffineResident::new(bits, group).unwrap());
        let gemv = GemvShape::new(format, rows as u32, columns as u32)
            .unwrap()
            .with_group_shift(5)
            .unwrap();
        assert_eq!(
            kernels.product_split_of(gemv),
            1,
            "{bits} bits group {group} {rows}x{columns}: a matrix of one accumulator"
        );
        let table = uploaded(device, &affine_resident(bits, group, rows, columns)).unwrap();
        let most = 40_usize;
        let input: Vec<f32> = (0..most * columns)
            .map(|i| ((i * 11 % 101) as f32 - 50.0) / 128.0)
            .collect();
        let halves: Vec<f32> = input.iter().map(|x| fp16_to_f32(f32_to_fp16(*x))).collect();
        let operands = uploaded(device, &floats(&input)).unwrap();
        for count in [1_usize, 3, most] {
            let mut result = uploaded(device, &floats(&vec![13.25; count * rows])).unwrap();
            crate::test_support::run_product(
                device,
                kernels,
                GemmShape::new(format, count as u32, rows as u32, columns as u32)
                    .unwrap()
                    .with_group_shift(5)
                    .unwrap(),
                &table,
                &operands,
                &mut result,
            )
            .unwrap();
            let got = read(&result);
            let mut worst = 0.0_f64;
            for row in 0..rows {
                let weights: Vec<f32> = (0..columns)
                    .map(|c| {
                        let (step, within) = (c / 128, c % 128);
                        let (scale, bias) = affine_resident_scale(row, step, within / group);
                        affine_product_weight(
                            affine_resident_code(bits, row, step, within),
                            scale,
                            bias,
                        )
                    })
                    .collect();
                for token in 0..count {
                    let x = &halves[token * columns..(token + 1) * columns];
                    let mut accumulator = 0.0_f32;
                    let mut exact = 0.0_f64;
                    let mut absolute = 0.0_f64;
                    for (a, w) in x.iter().zip(&weights) {
                        // a product of two halves is an f32 exactly
                        accumulator += a * w;
                        exact += f64::from(*a) * f64::from(*w);
                        absolute += (f64::from(*a) * f64::from(*w)).abs();
                    }
                    let bound = 2e-6 * absolute + 1e-6;
                    let device_sum = f64::from(got[token * rows + row]);
                    let off = (device_sum - f64::from(accumulator))
                        .abs()
                        .max((device_sum - exact).abs());
                    assert!(
                        off <= bound,
                        "{bits} bits group {group} {rows}x{columns}, {count} tokens: token {token} row {row}: device {device_sum} against the definition {accumulator} and the exact {exact} (bound {bound})"
                    );
                    worst = worst.max(off / bound);
                }
            }
            eprintln!(
                "affine one accumulator bits={bits} group={group} {rows}x{columns} tokens={count} worst={worst:.3} of the bound verdict=pass"
            );
        }
    }
}

/// **Several inputs in one attention dispatch answer each input's bits as its own dispatch does.**
/// Three inputs of different lengths (a tile of 64 rows or fewer, one longer than a tile) are laid
/// one after another with their keys at whole cache blocks, as an encoder pass lays them; one
/// dispatch over the three and one dispatch per input write the same bytes, for the generic
/// kernel's width and the matrix units' widths.
#[test]
#[ignore = "opens the designated Metal device; run alone on the Apple GPU"]
#[allow(clippy::too_many_lines)]
fn packed_attention_inputs_answer_the_bits_of_each_alone() {
    let device = MetalDevice::open_default().expect("designated Metal device");
    let kernels = KernelSet::compile(&device).expect("family-7-valid source compiles");
    let lengths = [37_usize, 20, 150];
    for (width, query_heads, kv_heads, radius, causal) in [
        (64_usize, 8_usize, 2_usize, None, false),
        (128, 8, 2, None, true),
        (256, 4, 2, Some(24), false),
        (512, 4, 1, None, false),
        (96, 4, 2, None, false),
    ] {
        let blocks: Vec<usize> = lengths.iter().map(|length| length.div_ceil(16)).collect();
        let total_blocks: usize = blocks.iter().sum();
        let rows: usize = lengths.iter().sum();
        let q: Vec<f32> = (0..rows * query_heads * width)
            .map(|i| ((i * 31 % 17) as f32 - 8.0) / 32.0)
            .collect();
        let paging = KvPaging::new((kv_heads * width) as u32, 16, total_blocks as u32).unwrap();
        let cache = |salt: usize| {
            let mut bytes = vec![0_u8; paging.key_cache_bytes()];
            let mut block_base = 0;
            for (input, &length) in lengths.iter().enumerate() {
                for position in 0..length {
                    for element in 0..kv_heads * width {
                        let value = f32_to_fp16(
                            (((input * 5 + position * 3 + element * 7 + salt) % 101) as f32 - 50.0)
                                / 128.0,
                        );
                        let at = ((block_base * 16 + position) * kv_heads * width + element) * 2;
                        bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
                    }
                }
                block_base += blocks[input];
            }
            bytes
        };
        let query = uploaded(&device, &floats(&q)).unwrap();
        let keys = uploaded(&device, &cache(1)).unwrap();
        let values = uploaded(&device, &cache(13)).unwrap();
        let table_bytes: Vec<u8> = (0..total_blocks as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        let table = uploaded(&device, &table_bytes).unwrap();
        let tiles_of = |inputs: &[usize]| {
            let mut words: Vec<u32> = Vec::new();
            for &input in inputs {
                let row_base: usize = lengths[..input].iter().sum();
                let block_base: usize = blocks[..input].iter().sum();
                for first in (0..lengths[input]).step_by(64) {
                    words.extend([
                        row_base as u32,
                        lengths[input] as u32,
                        block_base as u32,
                        first as u32,
                        (lengths[input] - first).min(64) as u32,
                    ]);
                }
            }
            words
        };
        let run = |inputs: &[usize], output: &mut MetalBuffer| {
            let words = tiles_of(inputs);
            let tiles = uploaded(
                &device,
                &words
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap();
            let shape = EncoderAttentionShape::new(
                query_heads as u32,
                kv_heads as u32,
                width as u32,
                rows as u32,
                (words.len() / ENCODER_TILE_WORDS) as u32,
                total_blocks as u32 * 16,
                radius,
                if width == 64 { 0.125 } else { 1.0 },
            )
            .unwrap()
            .with_causal(causal);
            device
                .run(&[kernels
                    .encoder_attention_paged_f16(
                        shape,
                        paging,
                        &query,
                        &tiles,
                        &table,
                        (&keys, &values),
                        output,
                    )
                    .unwrap()])
                .unwrap();
        };
        let fill = floats(&vec![13.25; rows * query_heads * width]);
        let mut together = uploaded(&device, &fill).unwrap();
        run(&[0, 1, 2], &mut together);
        let mut apart = uploaded(&device, &fill).unwrap();
        for input in 0..lengths.len() {
            run(&[input], &mut apart);
        }
        assert_eq!(
            together.as_bytes(),
            apart.as_bytes(),
            "width {width}: packed inputs differ from each alone"
        );
        assert!(read(&together).iter().all(|value| *value != 13.25));
    }
}

/// The scale and bias of group `g` of step `step` of `row` in [`affine_resident`]'s pattern.
fn affine_resident_scale(row: usize, step: usize, g: usize) -> (f32, f32) {
    let scale = (1 + (row + step + g) % 3) as f32 / 256.0;
    let bias = ((row * 3 + step + g) % 7) as f32 / 32.0 - 0.125;
    (scale, bias)
}

/// The code at `c` (0 to 127) of step `step` of `row` in [`affine_resident`]'s pattern.
fn affine_resident_code(bits: u32, row: usize, step: usize, c: usize) -> u32 {
    ((row * 17 + step * 13 + c * 7 + (row ^ c) * 5) as u32) & ((1 << bits) - 1)
}

/// An affine resident of `rows` x `columns`, 32-row interleaved (`group_shift` 5, a resident model's layout), whose
/// scales, biases and codes are a fixed pattern.
fn affine_resident(bits: u32, group: usize, rows: usize, columns: usize) -> Vec<u8> {
    let steps = columns / 128;
    let header = 8 * (128 / group);
    let stride = header + 16 * bits as usize;
    let mut bytes = vec![0_u8; rows.div_ceil(32) * 32 * steps * stride];
    for row in 0..rows {
        for step in 0..steps {
            let at = ((row / 32 * steps + step) * 32 + row % 32) * stride;
            for g in 0..128 / group {
                let (scale, bias) = affine_resident_scale(row, step, g);
                bytes[at + 8 * g..at + 8 * g + 4].copy_from_slice(&scale.to_le_bytes());
                bytes[at + 8 * g + 4..at + 8 * g + 8].copy_from_slice(&bias.to_le_bytes());
            }
            for c in 0..128 {
                let q = affine_resident_code(bits, row, step, c);
                let chunk = c / 8;
                let start = at + header + (chunk % 2 * 8 + chunk / 2) * bits as usize;
                for bit in 0..bits as usize {
                    let position = (c % 8) * bits as usize + bit;
                    bytes[start + position / 8] |= (((q >> bit) & 1) as u8) << (position % 8);
                }
            }
        }
    }
    bytes
}

/// **The affine decode tile writes the bits of the prompt product** (the permanent equality behind
/// `gemv_nax_decode`'s affine route, ADR-0050's one-order rule): every setting the engines read (2 to 8 bits, groups of
/// 32, 64 and 128), matrices of each split `product_split` gives (eight at most `NAXD_SMALL_BYTES`, four above it, one
/// for a long-K reducing matrix above it and an 8-bit widening one at most it: `AFFINE_ONE_ACCUMULATOR`), each with a
/// row count that ends no
/// tile, the tokens batched (2, 3, 5, 16 and 37: two full tiles of 16 and a tail) and each alone, against the prompt
/// product over the same input. Every element is compared bit for bit, the sign of a zero included.
#[test]
#[ignore = "opens the designated Metal device; run alone on the Apple GPU"]
fn the_affine_decode_tile_writes_the_bits_of_the_prompt_product() {
    use crate::shape::{GemmShape, GemvShape};
    use tenta_execution_artifact::AffineResident;
    let device = MetalDevice::open_default().expect("designated Metal device");
    let kernels = KernelSet::compile(&device).expect("family-7-valid source compiles");
    if !kernels.nax_decode_serves(
        BlockFormat::Affine(AffineResident::new(4, 64).unwrap()),
        1_024,
    ) {
        eprintln!("the matrix-unit kernels did not compile on this device: SKIPPED");
        return;
    }
    let tokens = 37_usize;
    let mut short_launches = 0_usize;
    for (bits, group, rows, columns, expected_split) in [
        (2_u32, 32_usize, 70_usize, 512_usize, 8_usize),
        (3, 128, 40, 896, 8),
        (4, 64, 70, 1_024, 8),
        (5, 64, 33, 1_280, 8),
        (6, 32, 64, 2_048, 8),
        (8, 64, 100, 1_024, 8),
        (4, 32, 5_120, 9_216, 8),
        // past `NAXD_SMALL_BYTES`: four where K is short against N, one for an 8-bit K of at least three times N and a
        // 4-bit K of at least four times N
        (4, 64, 11_030, 5_376, 4),
        (8, 128, 8_704, 4_096, 4),
        (8, 64, 6_000, 8_192, 4),
        (4, 64, 8_190, 16_384, 4),
        (8, 64, 2_050, 16_384, 1),
        (8, 32, 2_040, 14_336, 1),
        (4, 64, 2_070, 28_672, 1),
        (4, 32, 2_050, 24_576, 1),
        (4, 128, 2_050, 32_768, 1),
        // at most `NAXD_SMALL_BYTES`: one for an 8-bit matrix of at least twice as many rows as its K of at least 2,048
        // (Qwen4-35B-A3B's `qkv` and `z`), eight beside it (its output, a shorter K, fewer rows, 4 bits)
        (8, 64, 4_100, 2_048, 1),
        (8, 32, 8_190, 2_048, 1),
        (8, 64, 4_000, 2_048, 8),
        (8, 64, 2_050, 4_096, 8),
        (8, 64, 4_100, 1_920, 8),
        (4, 64, 4_100, 2_048, 8),
        // VoxCPM2's MLX int4 planes (ADR-0071): the local stacks' joined q, k, v, their gate and up and their down, the
        // LMs' gate and up and their down, the stop head's two rows and the DiT's out-projection
        (4, 64, 2_560, 1_024, 8),
        (4, 64, 8_192, 1_024, 8),
        (4, 64, 1_024, 4_096, 8),
        (4, 64, 12_288, 2_048, 8),
        (4, 64, 2_048, 6_144, 8),
        (4, 64, 2, 2_048, 8),
        (4, 64, 64, 1_024, 8),
        // matrices of few rows, which run in tiles of 16 weight rows (`affine_short_tile`): Qwen4-35B-A3B's stream
        // `[down | inject]`, its index, its key and value and its gates, and a row count that ends no such tile
        (8, 64, 260, 8_192, 8),
        (8, 64, 640, 2_048, 8),
        (8, 128, 512, 2_048, 8),
        (8, 64, 32, 2_048, 8),
        (6, 64, 650, 2_048, 8),
        (4, 32, 1_023, 4_096, 8),
    ] {
        let format = BlockFormat::Affine(AffineResident::new(bits, group).unwrap());
        let bytes = affine_resident(bits, group, rows, columns);
        let table = uploaded(&device, &bytes).unwrap();
        let gemv = GemvShape::new(format, rows as u32, columns as u32)
            .unwrap()
            .with_group_shift(5)
            .unwrap();
        let split = kernels.product_split_of(gemv);
        assert_eq!(
            split, expected_split,
            "{bits} bits group {group} {rows}x{columns}: the split of the matrix"
        );
        short_launches += [1, 2, 3, 5, 16, tokens]
            .iter()
            .filter(|&&count| kernels.affine_short_tile(gemv, count as u32).is_some())
            .count();
        // some activations negative zero and some products cancelling, so a sum of a zero sign is reached
        let input: Vec<f32> = (0..tokens * columns)
            .map(|i| {
                if i % 97 == 0 {
                    -0.0
                } else {
                    ((i * 11 % 101) as f32 - 50.0) / 128.0
                }
            })
            .collect();
        let source = uploaded(&device, &floats(&input)).unwrap();
        let mut half = device.allocate(tokens * columns * 2).unwrap();
        device
            .run(&[kernels
                .convert_f16((tokens * columns) as u32, &source, &mut half)
                .unwrap()])
            .unwrap();
        let mut prompt = uploaded(&device, &floats(&vec![f32::NAN; tokens * rows])).unwrap();
        device
            .run(&[kernels
                .gemm_mpp_f16(
                    GemmShape::new(format, tokens as u32, rows as u32, columns as u32)
                        .unwrap()
                        .with_group_shift(5)
                        .unwrap(),
                    &table,
                    &half,
                    &mut prompt,
                )
                .unwrap()])
            .unwrap();
        let prompt = read(&prompt);
        for count in [2_usize, 3, 5, 16, tokens] {
            let mut batched = uploaded(&device, &floats(&vec![f32::NAN; count * rows])).unwrap();
            device
                .run(&[kernels
                    .gemv_nax_decode(gemv, count as u32, &table, &half, &mut batched)
                    .unwrap()])
                .unwrap();
            let batched = read(&batched);
            for (at, (got, want)) in batched.iter().zip(&prompt).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{bits} bits group {group} {rows}x{columns} (split {split}): {count} tokens, element {at} batched decode {got} against the prompt product {want}"
                );
            }
        }
        for token in [0_usize, 15, 16, tokens - 1] {
            let row = uploaded(
                &device,
                &floats(&input[token * columns..(token + 1) * columns]),
            )
            .unwrap();
            let mut row_half = device.allocate(columns * 2).unwrap();
            device
                .run(&[kernels
                    .convert_f16(columns as u32, &row, &mut row_half)
                    .unwrap()])
                .unwrap();
            let mut alone = uploaded(&device, &floats(&vec![f32::NAN; rows])).unwrap();
            device
                .run(&[kernels
                    .gemv_nax_decode(gemv, 1, &table, &row_half, &mut alone)
                    .unwrap()])
                .unwrap();
            let alone = read(&alone);
            for r in 0..rows {
                assert_eq!(
                    alone[r].to_bits(),
                    prompt[token * rows + r].to_bits(),
                    "{bits} bits group {group} {rows}x{columns} (split {split}): token {token} row {r} alone"
                );
            }
        }
        eprintln!(
            "affine {bits} bits group {group} {rows}x{columns} split {split}: decode tile equals the prompt product"
        );
    }
    eprintln!("{short_launches} of the launches' shapes ran in tiles of 16 weight rows");
    assert_eq!(
        short_launches > 0,
        crate::kernels::short_tile_of(&device).expect("the probe runs"),
        "a device that takes the 16-row tile runs it for a matrix of few rows"
    );
}

/// **The two routes of a product agree on both sides of the row limit that chooses between them** (the choice is by
/// the pass's total rows, so it must never move a bit): an affine plane takes the decode tile below 33 rows
/// (`ENCODER_AFFINE_DECODE_MAX_TOKENS`) and the prompt product from 33, a Q8 step plane the tile below 192
/// (`ENCODER_DECODE_MAX_TOKENS`) and the prompt product from 192; the affine plane at a split of eight and an 8-bit one
/// at a split of one. Each row count is run through both kernels over the same input and every element compared.
#[test]
#[ignore = "opens the designated Metal device; run alone on the Apple GPU"]
fn the_decode_tile_and_the_prompt_product_agree_at_the_row_limits_of_the_encoder() {
    use crate::shape::{GemmShape, GemvShape};
    use tenta_execution_artifact::AffineResident;
    let device = MetalDevice::open_default().expect("designated Metal device");
    let kernels = KernelSet::compile(&device).expect("family-7-valid source compiles");
    let (rows, columns) = (96_usize, 1_024_usize);
    let affine = BlockFormat::Affine(AffineResident::new(4, 64).unwrap());
    if !kernels.nax_decode_serves(affine, columns as u32) {
        eprintln!("the matrix-unit kernels did not compile on this device: SKIPPED");
        return;
    }
    // a Q8 step plane: eight valid half scales and 256 values stored XOR 0x80 a step
    let mut state = 0x9e37_79b9_u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 16
    };
    let mut q8 = Vec::new();
    for _ in 0..rows * columns / 256 {
        for _ in 0..8 {
            q8.extend((0x2400_u16 + (next() % 0x300) as u16).to_le_bytes());
        }
        for _ in 0..256 {
            q8.push((next() & 0xff) as u8);
        }
    }
    // an 8-bit plane past `NAXD_SMALL_BYTES`, summed with one accumulator (`AFFINE_ONE_ACCUMULATOR`)
    let (one_rows, one_columns) = (2_050_usize, 16_384_usize);
    let one = BlockFormat::Affine(AffineResident::new(8, 64).unwrap());
    for (format, rows, columns, bytes, counts) in [
        (
            affine,
            rows,
            columns,
            affine_resident(4, 64, rows, columns),
            [31_usize, 32, 33, 34],
        ),
        (
            one,
            one_rows,
            one_columns,
            affine_resident(8, 64, one_rows, one_columns),
            [31, 32, 33, 34],
        ),
        (BlockFormat::Q8Step, rows, columns, q8, [191, 192, 193, 194]),
    ] {
        let table = uploaded(&device, &bytes).unwrap();
        let gemv = GemvShape::new(format, rows as u32, columns as u32)
            .unwrap()
            .with_group_shift(if matches!(format, BlockFormat::Q8Step) {
                0
            } else {
                5
            })
            .unwrap();
        for tokens in counts {
            let input: Vec<f32> = (0..tokens * columns)
                .map(|i| ((i * 13 % 103) as f32 - 51.0) / 128.0)
                .collect();
            let source = uploaded(&device, &floats(&input)).unwrap();
            let mut half = device.allocate(tokens * columns * 2).unwrap();
            device
                .run(&[kernels
                    .convert_f16((tokens * columns) as u32, &source, &mut half)
                    .unwrap()])
                .unwrap();
            let mut prompt = uploaded(&device, &floats(&vec![f32::NAN; tokens * rows])).unwrap();
            device
                .run(&[kernels
                    .gemm_mpp_f16(
                        GemmShape::new(format, tokens as u32, rows as u32, columns as u32)
                            .unwrap()
                            .with_group_shift(gemv.group_shift())
                            .unwrap(),
                        &table,
                        &half,
                        &mut prompt,
                    )
                    .unwrap()])
                .unwrap();
            let mut tile = uploaded(&device, &floats(&vec![f32::NAN; tokens * rows])).unwrap();
            device
                .run(&[kernels
                    .gemv_nax_decode(gemv, tokens as u32, &table, &half, &mut tile)
                    .unwrap()])
                .unwrap();
            for (at, (got, want)) in read(&tile).iter().zip(read(&prompt)).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{format:?} {tokens} rows: element {at}: decode tile {got} against the prompt product {want}"
                );
            }
            eprintln!("{format:?}: {tokens} rows, both routes equal");
        }
    }
}

/// Qwen3-Reranker 4B's causal encoder attention (32 query heads, 8 key heads, width 128) at `length` positions:
/// one warm dispatch and `runs` timed ones, each its own command buffer, with an FNV-1a digest of the output bytes.
fn timed_long_attention(
    device: &MetalDevice,
    kernels: &KernelSet,
    length: usize,
    runs: usize,
) -> (Vec<f64>, u64) {
    let (query_heads, kv_heads, width) = (32_usize, 8_usize, 128_usize);
    let blocks = length.div_ceil(16);
    let q: Vec<f32> = (0..length * query_heads * width)
        .map(|i| ((i.wrapping_mul(2_654_435_761) >> 7) % 257) as f32 / 256.0 - 0.5)
        .collect();
    let paging = KvPaging::new((kv_heads * width) as u32, 16, blocks as u32).unwrap();
    let cache = |salt: usize| -> Vec<u8> {
        (0..length * kv_heads * width)
            .flat_map(|i| {
                f32_to_fp16(((i.wrapping_mul(40_503) + salt) % 199) as f32 / 128.0 - 0.75)
                    .to_le_bytes()
            })
            .collect()
    };
    let query = uploaded(device, &floats(&q)).unwrap();
    let keys = uploaded(device, &cache(3)).unwrap();
    let values = uploaded(device, &cache(11)).unwrap();
    let table_bytes: Vec<u8> = (0..blocks as u32).flat_map(u32::to_le_bytes).collect();
    let table = uploaded(device, &table_bytes).unwrap();
    let mut words: Vec<u32> = Vec::new();
    for first in (0..length).step_by(64) {
        words.extend([
            0,
            length as u32,
            0,
            first as u32,
            (length - first).min(64) as u32,
        ]);
    }
    let tiles = uploaded(
        device,
        &words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    let shape = EncoderAttentionShape::new(
        query_heads as u32,
        kv_heads as u32,
        width as u32,
        length as u32,
        (words.len() / ENCODER_TILE_WORDS) as u32,
        blocks as u32 * 16,
        None,
        1.0 / (width as f32).sqrt(),
    )
    .unwrap()
    .with_causal(true);
    let mut output = uploaded(device, &floats(&vec![0.0; length * query_heads * width])).unwrap();
    let mut times = Vec::new();
    for run in 0..=runs {
        let started = std::time::Instant::now();
        device
            .run(&[kernels
                .encoder_attention_paged_f16(
                    shape,
                    paging,
                    &query,
                    &tiles,
                    &table,
                    (&keys, &values),
                    &mut output,
                )
                .unwrap()])
            .unwrap();
        if run > 0 {
            times.push(started.elapsed().as_secs_f64());
        }
    }
    let digest = output
        .as_bytes()
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
        });
    (times, digest)
}

/// **Diagnostic, not a gate: the encoder attention alone at 8,192 and 32,768 causal positions** (Qwen3-Reranker 4B's
/// geometry: 32 query heads, 8 key heads, width 128), five timed dispatches after one warm, with a digest of the
/// output bytes so a change of the kernel that claims the same bits is checked against the one before it.
#[test]
#[ignore = "opens the designated Metal device; run alone on the Apple GPU"]
fn diagnostic_encoder_attention_at_long_inputs() {
    let device = MetalDevice::open_default().expect("designated Metal device");
    // the served library, then probe libraries on the same bytes at 8,192 positions: no key or value read, no
    // exponent, no P V product, no rescale, no value read; and the cache read as one block (flat rows)
    let libraries: Vec<(&str, KernelSet)> = [
        ("served", None),
        ("no kv", Some("#define ATTN_PROBE_NO_KV 1\n")),
        ("no exp", Some("#define ATTN_PROBE_NO_EXP 1\n")),
        ("no pv", Some("#define ATTN_PROBE_NO_PV 1\n")),
        ("no rescale", Some("#define ATTN_PROBE_NO_RESCALE 1\n")),
        ("flat rows", Some("#define ATTN_PROBE_FLAT_ROWS 1\n")),
        ("no v", Some("#define ATTN_PROBE_NO_V 1\n")),
    ]
    .into_iter()
    .map(|(label, text)| {
        (
            label,
            KernelSet::compile_probing(&device, text).expect("family-7-valid source compiles"),
        )
    })
    .collect();
    for (label, kernels) in &libraries {
        let (query_heads, width) = (32_usize, 128_usize);
        for length in [8_192_usize, 32_768] {
            if label.starts_with("no ") && length > 8_192 {
                continue;
            }
            let (times, digest) = timed_long_attention(&device, kernels, length, 5);
            let best = times.iter().copied().fold(f64::INFINITY, f64::min);
            // the causal products: QK^T and PV over half the square, per head
            let flops =
                4.0 * (length as f64) * (length as f64) / 2.0 * width as f64 * query_heads as f64;
            eprintln!(
                "encoder attention ({label}) length={length} best_ms={:.2} times_ms={:?} tflops={:.1} digest={digest:016x}",
                best * 1e3,
                times
                    .iter()
                    .map(|t| (t * 1e5).round() / 100.0)
                    .collect::<Vec<_>>(),
                flops / best / 1e12
            );
        }
    }
}

/// **Diagnostic, not a gate: the device's clock under sustained attention.** Qwen3-Reranker 4B's attention at 32,768
/// causal positions, `SUSTAINED_DISPATCHES` back to back, then the same after each rest of `SUSTAINED_RESTS`, each
/// dispatch's time printed with the phase's offset from the start, so a rise of the times under load (the throttle
/// the long cells read) is seen where it begins and how far a rest lifts it. Each phase prints its output digest, to
/// compare with `diagnostic_encoder_attention_at_long_inputs`'s served one.
#[test]
#[ignore = "opens the designated Metal device; run alone on the Apple GPU"]
fn diagnostic_encoder_attention_sustained() {
    const SUSTAINED_DISPATCHES: usize = 40;
    const SUSTAINED_RESTS: [u64; 3] = [0, 60, 300];
    let device = MetalDevice::open_default().expect("designated Metal device");
    let kernels = KernelSet::compile_probing(&device, None).expect("the served source");
    let start = std::time::Instant::now();
    for rest in SUSTAINED_RESTS {
        std::thread::sleep(std::time::Duration::from_secs(rest));
        let at = start.elapsed().as_secs_f64();
        let (times, digest) = timed_long_attention(&device, &kernels, 32_768, SUSTAINED_DISPATCHES);
        eprintln!(
            "sustained attention (rest_s={rest}) from_s={at:.1} times_ms={:?} digest={digest:016x}",
            times
                .iter()
                .map(|t| (t * 1e5).round() / 100.0)
                .collect::<Vec<_>>()
        );
    }
}
