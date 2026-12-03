// =============================================================================
// File: fp8_cache_tests.rs
// Description: The FP8 paged key and value cache (ADR-0050 roles kv-cache-key / kv-cache-value) on
//              the device: the append writes the E4M3 codes and scales an independent host
//              quantizer writes, and every attention kernel reads them as the tested f32
//              attention reads the dequantized values.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu fp8_cache -- --include-ignored
// =============================================================================

use super::*;
use crate::shape::{KvCacheFormat, KvPaging, KvPlane, PagedAppendShape};

/// **E4M3's value of a code** (bias 7, no infinity; 0x7F and 0xFF are NaN and never written):
/// written from the format's definition, not from the kernel's bit tricks.
fn e4m3_value(code: u8) -> f32 {
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = f32::from(code & 7);
    let magnitude = if exponent == 0 {
        mantissa / 8.0 * 2.0f32.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2.0f32.powi(exponent - 7)
    };
    if code & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// **The code nearest to `y`, ties to the even code**, by looking at every code: a quantizer that
/// shares nothing with the kernel's arithmetic. Clamps to +-448 first, as the kernel does.
fn e4m3_nearest(y: f32) -> u8 {
    let target = y.abs().min(448.0);
    let mut best = 0u8;
    for code in 1..=0x7eu8 {
        let (here, there) = (
            (e4m3_value(code) - target).abs(),
            (e4m3_value(best) - target).abs(),
        );
        if here < there || (here == there && code & 1 == 0 && best & 1 == 1) {
            best = code;
        }
    }
    if y.is_sign_negative() {
        best | 0x80
    } else {
        best
    }
}

/// Every block of an FP8 cache cut for `paging` with `table` and the rows of `source` (position
/// major, `row_elements` each) written at positions `first ..`, over `base` bytes.
fn quantized(
    paging: KvPaging,
    table: &[u32],
    first: u32,
    source: &[f32],
    mut base: Vec<u8>,
) -> Vec<u8> {
    let KvCacheFormat::Fp8 { head_width } = paging.format() else {
        panic!("an FP8 paging");
    };
    let (row, width) = (paging.row_elements() as usize, head_width as usize);
    let heads = row / width;
    let positions = paging.block_positions() as usize;
    let block_bytes = paging.key_block_bytes();
    for (token, rows) in source.chunks(row).enumerate() {
        let position = first as usize + token;
        let block = table[position / positions] as usize * block_bytes;
        let offset = position % positions;
        for head in 0..heads {
            let slice = &rows[head * width..(head + 1) * width];
            let peak = slice
                .iter()
                .fold(0.0f32, |peak, value| peak.max(value.abs()));
            let scale = peak / 448.0;
            for (column, value) in slice.iter().enumerate() {
                let code = if scale > 0.0 {
                    e4m3_nearest(value / scale)
                } else {
                    0
                };
                base[block + offset * row + head * width + column] = code;
            }
            let at = block + positions * row + (offset * heads + head) * 4;
            base[at..at + 4].copy_from_slice(&scale.to_le_bytes());
        }
    }
    base
}

/// The values an FP8 cache holds at positions `0 .. positions`, as the attention kernels read them
/// (a code's value times its scale, in f32), position-major rows of `row_elements`.
fn dequantized(paging: KvPaging, table: &[u32], bytes: &[u8], positions: u32) -> Vec<f32> {
    let KvCacheFormat::Fp8 { head_width } = paging.format() else {
        panic!("an FP8 paging");
    };
    let (row, width) = (paging.row_elements() as usize, head_width as usize);
    let heads = row / width;
    let per_block = paging.block_positions() as usize;
    let mut out = Vec::with_capacity(positions as usize * row);
    for position in 0..positions as usize {
        let block = table[position / per_block] as usize * paging.key_block_bytes();
        let offset = position % per_block;
        for head in 0..heads {
            let at = block + per_block * row + (offset * heads + head) * 4;
            let scale = f32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
            for column in 0..width {
                out.push(e4m3_value(bytes[block + offset * row + head * width + column]) * scale);
            }
        }
    }
    out
}

/// **The kernels' decode of a code is its value** (`fp8_half4` in `kernels_mpp.metal`): the code's seven magnitude bits
/// at a half's bit 7 and its sign at bit 15, read as a half and multiplied by 256 in `f32`, give the format's value of
/// every one of the 256 codes bit for bit (both zeros' signs included), so the product with a row's scale that follows
/// rounds the same real number the definition's product does. The two codes S.1111.111 (0x7F, 0xFF, E4M3's NaN, never
/// written by the quantizer) are ±480 on both sides: `e4m3_value` and the kernels' old `e4m3_to_float` read them as
/// 1.875 x 2^8, and the shifted half is 1.875 x 2^0 times 256; so a key that held one stays on the road it took before.
#[test]
fn a_shifted_code_is_the_e4m3_value() {
    assert_eq!(e4m3_value(0x7F), 480.0);
    assert_eq!(e4m3_value(0xFF), -480.0);
    for code in 0..=255_u8 {
        let bits = (u16::from(code & 0x80) << 8) | (u16::from(code & 0x7F) << 7);
        let shifted = f16_bits_to_f32(bits) * 256.0;
        assert_eq!(
            shifted.to_bits(),
            e4m3_value(code).to_bits(),
            "code {code:#04x}: {shifted} against {}",
            e4m3_value(code)
        );
    }
}

/// A half's value from its bits, written from the format (sign, five exponent bits of bias 15, ten mantissa bits).
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 0x1F);
    let mantissa = f32::from(bits & 0x3FF);
    let magnitude = match exponent {
        0 => mantissa / 1024.0 * 2.0f32.powi(-14),
        _ => (1.0 + mantissa / 1024.0) * 2.0f32.powi(exponent - 15),
    };
    sign * magnitude
}

/// **The host quantizer agrees with E4M3's definition where it is easy to be wrong**: the ties,
/// the subnormals, the largest code and the clamp.
#[test]
fn the_host_quantizer_is_e4m3() {
    assert_eq!(e4m3_value(0x7e), 448.0);
    assert_eq!(e4m3_value(0x08), 2.0f32.powi(-6));
    assert_eq!(e4m3_value(0x01), 2.0f32.powi(-9));
    // 1.0625 is halfway between 1.0 (0x38, even) and 1.125 (0x39): the even one.
    assert_eq!(e4m3_nearest(1.0625), 0x38);
    // 1.1875 is halfway between 1.125 (0x39) and 1.25 (0x3a, even).
    assert_eq!(e4m3_nearest(1.1875), 0x3a);
    // Half the smallest subnormal rounds to zero (even), three halves to two steps.
    assert_eq!(e4m3_nearest(2.0f32.powi(-10)), 0);
    assert_eq!(e4m3_nearest(3.0 * 2.0f32.powi(-10)), 2);
    // Seven and a half subnormal steps tie between 7 and the smallest normal (code 8, even).
    assert_eq!(e4m3_nearest(7.5 * 2.0f32.powi(-9)), 8);
    assert_eq!(e4m3_nearest(1000.0), 0x7e);
    assert_eq!(e4m3_nearest(-1000.0), 0xfe);
    assert_eq!(e4m3_nearest(-0.0), 0x80);
}

/// **The FP8 append writes the codes and scales the host quantizer writes, where the table says,
/// and nothing else**: the whole cache is compared byte for byte, sentinel bytes included.
///
/// The data holds a head of zeros (scale 0), a head with a lone 448-peak and every tie of the
/// format under scale 1, a head of subnormal-sized values and values at both signs.
///
/// **Mutation.** Round half up instead of to even, skip the clamp, write the scale of the wrong
/// head or ignore the table: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_fp8_append_writes_the_codes_and_scales_of_the_host_quantizer() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_f8a0);
    for (kv_heads, width, block_positions) in [(4u32, 128u32, 16u32), (2, 256, 16), (3, 64, 8)] {
        let row_elements = kv_heads * width;
        let blocks = 7u32;
        let paging = KvPaging::with_format(
            row_elements,
            block_positions,
            blocks,
            KvCacheFormat::Fp8 { head_width: width },
        )
        .expect("a paging");
        for (first, tokens) in [(0u32, 1u32), (0, 21), (15, 2), (30, 1)] {
            let positions = first + tokens;
            let table = super::plumbing::scrambled_table(
                &mut numbers,
                paging.table_entries(positions),
                blocks,
            );
            let table_buffer = filled(device, &super::plumbing::u32_bytes(&table));
            let mut source: Vec<f32> = (0..tokens * row_elements)
                .map(|_| numbers.signed_unit() * 5.0)
                .collect();
            // Row 0: head 0 zeros (scale 0), head 1 the format's ties under a 448 peak (scale
            // exactly 1), head 2 (if any) a slowly growing alternating ramp.
            let w = width as usize;
            source[..w].fill(0.0);
            let ties = [
                448.0,
                1.0625,
                -1.1875,
                2.0f32.powi(-10),
                3.0 * 2.0f32.powi(-10),
                -7.5 * 2.0f32.powi(-9),
                0.015625,
                -240.0,
                17.0,
                0.3,
            ];
            for (i, value) in ties.iter().enumerate() {
                source[w + i] = *value;
            }
            if kv_heads > 2 {
                for i in 0..w {
                    source[2 * w + i] =
                        (i as f32 + 1.0) * 3.0e-7 * if i % 2 == 0 { 1.0 } else { -1.0 };
                }
            }
            let source_buffer = filled(device, &f32_bytes(&source));
            let blank = vec![0xee_u8; paging.key_cache_bytes()];
            let mut cache = filled(device, &blank);
            let shape = PagedAppendShape::new(paging, first, tokens).expect("a shape");
            device
                .run(&[kernels
                    .kv_append_paged(
                        shape,
                        KvPlane::Key,
                        &source_buffer,
                        &table_buffer,
                        &mut cache,
                    )
                    .expect("a dispatch")])
                .expect("it runs");
            let expected = quantized(paging, &table, first, &source, blank);
            let written = cache.as_bytes();
            if written != expected.as_slice() {
                let at = written
                    .iter()
                    .zip(&expected)
                    .position(|(a, b)| a != b)
                    .unwrap();
                panic!(
                    "{kv_heads}x{width}, {first} + {tokens}: byte {at} is {:#x}, the host wrote {:#x}",
                    written[at], expected[at]
                );
            }
        }
    }
}

/// **Every attention kernel reads an FP8 cache as the f32 attention reads the dequantized
/// values**: a decode row and a verify pass are bit-equal to it, the plain prefill is bit-equal,
/// the split decode is within summation order, and the flash prefill (from 32 rows, half Q and P)
/// is within the half-precision bound of the half-cache test.
///
/// **Mutation.** Read a scale of the wrong position or head, or the codes of the wrong block:
/// this fails.
#[test]
#[ignore = "opens the Metal device"]
fn fp8_attention_is_the_f32_attention_over_the_dequantized_values() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_f8a1);
    for (query_heads, kv_heads, width, tokens, history, block_positions) in [
        (32u32, 8u32, 128u32, 1u32, 0u32, 16u32),
        (32, 8, 128, 1, 37, 16),
        (32, 8, 128, 1, 600, 64),
        (24, 4, 256, 1, 100, 16),
        (32, 8, 128, 9, 0, 16),
        (32, 8, 128, 31, 13, 16),
        (32, 8, 128, 70, 13, 16),
        (16, 4, 256, 40, 5, 16),
        (6, 3, 64, 5, 3, 4),
    ] {
        let scale = 1.0 / (width as f32).sqrt();
        let shape = AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale)
            .expect("a shape");
        let positions = history + tokens;
        let row_elements = kv_heads * width;
        let paging = KvPaging::with_format(
            row_elements,
            block_positions,
            positions.div_ceil(block_positions) + 3,
            KvCacheFormat::Fp8 { head_width: width },
        )
        .expect("a paging");
        let table = super::plumbing::scrambled_table(
            &mut numbers,
            paging.table_entries(positions),
            paging.blocks(),
        );
        let query: Vec<f32> = (0..tokens * query_heads * width)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let cache_elements = (positions * row_elements) as usize;
        let keys: Vec<f32> = (0..cache_elements)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let values: Vec<f32> = (0..cache_elements).map(|_| numbers.signed_unit()).collect();
        let blank = vec![0x7e_u8; paging.key_cache_bytes()];
        let paged_keys_bytes = quantized(paging, &table, 0, &keys, blank.clone());
        let paged_values_bytes = quantized(paging, &table, 0, &values, blank);
        let held_keys = dequantized(paging, &table, &paged_keys_bytes, positions);
        let held_values = dequantized(paging, &table, &paged_values_bytes, positions);

        let query_buffer = filled(device, &f32_bytes(&query));
        let (contiguous_keys, contiguous_values) = (
            filled(device, &f32_bytes(&held_keys)),
            filled(device, &f32_bytes(&held_values)),
        );
        let (paged_keys, paged_values) = (
            filled(device, &paged_keys_bytes),
            filled(device, &paged_values_bytes),
        );
        let table_buffer = filled(device, &super::plumbing::u32_bytes(&table));
        let outputs = query.len();
        let mut f32_output = filled(device, &f32_bytes(&vec![sentinel(); outputs + TAIL]));
        let mut paged_output = filled(device, &f32_bytes(&vec![sentinel(); outputs + TAIL]));
        device
            .run(&[
                kernels
                    .attention_f32(
                        shape,
                        &query_buffer,
                        &contiguous_keys,
                        &contiguous_values,
                        &mut f32_output,
                    )
                    .expect("a dispatch"),
                kernels
                    .attention_paged(
                        shape,
                        paging,
                        &query_buffer,
                        &table_buffer,
                        (&paged_keys, &paged_values),
                        &mut paged_output,
                    )
                    .expect("a dispatch"),
            ])
            .expect("it runs");
        let (expected, got) = (read_f32s(&f32_output), read_f32s(&paged_output));
        assert_tail_untouched(&got, outputs);
        let label = format!("{query_heads}/{kv_heads}x{width}, {tokens} rows after {history}");
        let matrix_units_bound = 4e-3;
        for (index, (left, right)) in expected.iter().zip(&got).enumerate().take(outputs) {
            assert!(
                (left - right).abs() <= matrix_units_bound * (1.0 + left.abs()),
                "{label}: element {index}: {left} against {right}"
            );
        }
        // The chunk partials and their combine (what a decode step and a verify row run) give every
        // row the bits the prompt walk gave it.
        if KernelSet::attention_chunk_serves(shape) {
            let mut partials = device
                .allocate(KernelSet::attention_chunk_bytes(shape).max(4))
                .expect("partials");
            let mut chunk_output = filled(device, &f32_bytes(&vec![sentinel(); outputs + TAIL]));
            device
                .run(&[kernels
                    .attention_chunk_partials(
                        shape,
                        paging,
                        &query_buffer,
                        &table_buffer,
                        (&paged_keys, &paged_values),
                        &mut partials,
                    )
                    .expect("a dispatch")])
                .expect("it runs");
            device
                .run(&[kernels
                    .attention_chunk_combine(shape, paging, &partials, &mut chunk_output)
                    .expect("a dispatch")])
                .expect("it runs");
            let chunked = read_f32s(&chunk_output);
            assert_tail_untouched(&chunked, outputs);
            for (index, (left, right)) in got.iter().zip(&chunked).enumerate().take(outputs) {
                assert_eq!(
                    left.to_bits(),
                    right.to_bits(),
                    "{label}: chunked element {index}"
                );
            }
        }
    }
}

/// **A prompt attended in parts of its span has the resident bits over an FP8 cache** (ADR-0069 B3): the half-cache
/// test's cases (heads of 128 and 256, after a history and from zero, cuts of one chunk and of several) over E4M3 codes
/// under their scales.
///
/// **Mutation.** Reset the running sum at a part after the first: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_prompt_attended_in_parts_of_its_span_has_the_resident_bits_over_an_fp8_cache() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_f8b3);
    for (query_heads, kv_heads, width, tokens, history, block_positions, cuts) in [
        (
            32u32,
            8u32,
            128u32,
            70u32,
            300u32,
            16u32,
            vec![64u32, 192, 320],
        ),
        (32, 8, 128, 130, 0, 16, vec![64]),
        (16, 4, 256, 40, 200, 16, vec![128, 192]),
    ] {
        let scale = 1.0 / (width as f32).sqrt();
        let shape = AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale)
            .expect("a shape");
        let positions = history + tokens;
        let row_elements = kv_heads * width;
        let paging = KvPaging::with_format(
            row_elements,
            block_positions,
            positions.div_ceil(block_positions) + 3,
            KvCacheFormat::Fp8 { head_width: width },
        )
        .expect("a paging");
        let table = super::plumbing::scrambled_table(
            &mut numbers,
            paging.table_entries(positions),
            paging.blocks(),
        );
        let query: Vec<f32> = (0..tokens * query_heads * width)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let cache_elements = (positions * row_elements) as usize;
        let keys: Vec<f32> = (0..cache_elements)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let values: Vec<f32> = (0..cache_elements).map(|_| numbers.signed_unit()).collect();
        let blank = vec![0x7e_u8; paging.key_cache_bytes()];
        let (keys, values) = (
            filled(device, &quantized(paging, &table, 0, &keys, blank.clone())),
            filled(device, &quantized(paging, &table, 0, &values, blank)),
        );
        super::plumbing::prompt_parts_match(
            device,
            kernels,
            (shape, paging),
            (&filled(device, &f32_bytes(&query)), &table),
            (&keys, &values),
            &cuts,
            &format!("fp8 {query_heads}/{kv_heads}x{width}, {tokens} rows after {history}"),
        );
    }
}

/// **The FP8 cache's prompt rows read one staged copy a threadgroup, bit for bit** (`attention_prompt_rows_staged`,
/// `evidence/TF-P02-104/apple-fp8-prompt-staged-20261125.md`): the prompt attention against the walk compiled with
/// `ATTENTION_PROBE_FP8_UNSTAGED`, in which every SIMD group decodes the codes itself, on every head width, on prompts
/// that end inside a SIMD group's sixteen rows and inside a threadgroup's 64 (so a SIMD group walks a chunk past its own
/// rows, or has no rows), after histories that start inside a chunk, and on a span attended in parts, whose carry a SIMD
/// group with no rows must neither read nor write. Every output element and the tail past it are compared as bits.
///
/// **Mutation.** Merge a chunk past a SIMD group's own last row, stage the values from the next chunk, or read a key row
/// one position off: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_fp8_prompt_rows_read_one_staged_copy_bit_for_bit() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let unstaged =
        KernelSet::compile_probing(device, Some("#define ATTENTION_PROBE_FP8_UNSTAGED 1\n"))
            .expect("the unstaged library");
    let mut numbers = Numbers(0x5eed_f8c4);
    for (query_heads, kv_heads, width, tokens, history, cuts) in [
        (24u32, 4u32, 256u32, 1u32, 0u32, vec![]),
        (24, 4, 256, 5, 13, vec![]),
        (24, 4, 256, 37, 300, vec![]),
        (24, 4, 256, 70, 1_000, vec![]),
        (24, 4, 256, 256, 77, vec![]),
        (24, 4, 256, 200, 640, vec![256u32, 576, 704]),
        (32, 8, 128, 130, 13, vec![]),
        (32, 8, 128, 70, 300, vec![64, 192, 320]),
        (16, 4, 256, 40, 200, vec![128, 192]),
        (6, 3, 64, 90, 3, vec![]),
        (6, 3, 64, 33, 100, vec![64]),
    ] {
        let scale = 1.0 / (width as f32).sqrt();
        let shape = AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale)
            .expect("a shape");
        let positions = history + tokens;
        let row_elements = kv_heads * width;
        let paging = KvPaging::with_format(
            row_elements,
            16,
            positions.div_ceil(16) + 3,
            KvCacheFormat::Fp8 { head_width: width },
        )
        .expect("a paging");
        let table = super::plumbing::scrambled_table(
            &mut numbers,
            paging.table_entries(positions),
            paging.blocks(),
        );
        let query: Vec<f32> = (0..tokens * query_heads * width)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let cache_elements = (positions * row_elements) as usize;
        let keys: Vec<f32> = (0..cache_elements)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let values: Vec<f32> = (0..cache_elements).map(|_| numbers.signed_unit()).collect();
        let blank = vec![0x7e_u8; paging.key_cache_bytes()];
        let (keys, values) = (
            filled(device, &quantized(paging, &table, 0, &keys, blank.clone())),
            filled(device, &quantized(paging, &table, 0, &values, blank)),
        );
        let query = filled(device, &f32_bytes(&query));
        let table_buffer = filled(device, &super::plumbing::u32_bytes(&table));
        let outputs = (tokens * query_heads * width) as usize;
        let label = format!("{query_heads}/{kv_heads}x{width}, {tokens} rows after {history}");
        let mut answers = Vec::new();
        for set in [kernels, &unstaged] {
            let mut output = filled(device, &f32_bytes(&vec![sentinel(); outputs + TAIL]));
            device
                .run(&[set
                    .attention_paged(
                        shape,
                        paging,
                        &query,
                        &table_buffer,
                        (&keys, &values),
                        &mut output,
                    )
                    .expect("a dispatch")])
                .expect("it runs");
            let got = read_f32s(&output);
            assert_tail_untouched(&got, outputs);
            answers.push(got);
        }
        for (index, (staged, unstaged)) in answers[0].iter().zip(&answers[1]).enumerate() {
            assert_eq!(
                staged.to_bits(),
                unstaged.to_bits(),
                "{label}: element {index}: staged {staged} against unstaged {unstaged}"
            );
        }
        if !cuts.is_empty() {
            super::plumbing::prompt_parts_match(
                device,
                kernels,
                (shape, paging),
                (&query, &table),
                (&keys, &values),
                &cuts,
                &format!("staged fp8 {label}"),
            );
        }
    }
}

/// **Decode and verify rows attended in parts of their span have the resident bits over an FP8 cache** (ADR-0069 B3):
/// the half-cache test's cases over E4M3 codes under their scales.
///
/// **Mutation.** Let a part write the records of a chunk outside it: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn decode_rows_attended_in_parts_of_their_span_have_the_resident_bits_over_an_fp8_cache() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_f8dc);
    for (query_heads, kv_heads, width, tokens, history, block_positions, cuts) in [
        (
            32u32,
            8u32,
            128u32,
            1u32,
            600u32,
            16u32,
            vec![64u32, 256, 512],
        ),
        (32, 8, 128, 6, 300, 16, vec![128]),
        (24, 4, 256, 1, 400, 16, vec![64, 320]),
    ] {
        let scale = 1.0 / (width as f32).sqrt();
        let shape = AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale)
            .expect("a shape");
        let positions = history + tokens;
        let row_elements = kv_heads * width;
        let paging = KvPaging::with_format(
            row_elements,
            block_positions,
            positions.div_ceil(block_positions) + 3,
            KvCacheFormat::Fp8 { head_width: width },
        )
        .expect("a paging");
        let table = super::plumbing::scrambled_table(
            &mut numbers,
            paging.table_entries(positions),
            paging.blocks(),
        );
        let query: Vec<f32> = (0..tokens * query_heads * width)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let cache_elements = (positions * row_elements) as usize;
        let keys: Vec<f32> = (0..cache_elements)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let values: Vec<f32> = (0..cache_elements).map(|_| numbers.signed_unit()).collect();
        let blank = vec![0x7e_u8; paging.key_cache_bytes()];
        let (keys, values) = (
            filled(device, &quantized(paging, &table, 0, &keys, blank.clone())),
            filled(device, &quantized(paging, &table, 0, &values, blank)),
        );
        super::plumbing::decode_parts_match(
            device,
            kernels,
            (shape, paging),
            (&filled(device, &f32_bytes(&query)), &table),
            (&keys, &values),
            &cuts,
            &format!("fp8 {query_heads}/{kv_heads}x{width}, {tokens} rows after {history}"),
        );
    }
}

/// **An FP8 cache refuses what its scales cannot be read for**: a shape whose head is not the
/// cache's scale group, a head width that is not a multiple of eight, a block of positions that
/// does not keep the scales four-byte aligned.
#[test]
#[ignore = "opens the Metal device"]
fn an_fp8_cache_is_refused_a_head_it_has_no_scales_for() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let paging = KvPaging::with_format(4 * 128, 16, 4, KvCacheFormat::Fp8 { head_width: 64 })
        .expect("two scales a head of 128");
    let shape = AttentionShape::new(8, 4, 128, 1, 0, 0.1).expect("a shape");
    let table = filled(device, &super::plumbing::u32_bytes(&[0]));
    let query = filled(device, &f32_bytes(&vec![0.0; 8 * 128]));
    let cache = device.allocate(paging.key_cache_bytes()).expect("a cache");
    let mut output = device.allocate(8 * 128 * 4).expect("an output");
    assert!(matches!(
        kernels.attention_paged(shape, paging, &query, &table, (&cache, &cache), &mut output),
        Err(MetalError::InvalidShape { .. })
    ));
    for (row, positions, head) in [(512, 16, 12), (512, 16, 0), (500, 16, 100), (512, 6, 128)] {
        assert!(
            KvPaging::with_format(row, positions, 2, KvCacheFormat::Fp8 { head_width: head })
                .is_err(),
            "{row} elements, blocks of {positions}, scale group {head}"
        );
    }
    let fp8 =
        KvPaging::with_format(1024, 16, 3, KvCacheFormat::Fp8 { head_width: 256 }).expect("ok");
    let half = KvPaging::new(1024, 16, 3).expect("ok");
    assert_eq!(fp8.key_block_bytes(), 16 * 1024 + 16 * 4 * 4);
    assert_eq!(half.key_block_bytes(), 16 * 1024 * 2);
    assert!(fp8.key_cache_bytes() < half.key_cache_bytes() * 53 / 100);
}
