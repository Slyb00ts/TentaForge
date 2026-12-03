// =============================================================================
// File: plumbing_tests.rs
// Description: The engine plumbing of TF-P02-077's step B0 on the device: kernels bound to byte
//              ranges inside one buffer, and a paged half-precision key and value cache — the
//              append and the attention over it — held to the tested f32 kernels and the reference.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu plumbing -- --include-ignored
// =============================================================================

use super::*;
use crate::device::{MetalView, MetalViewMut};
use crate::shape::{GateShape, GemmShape, KvPaging, KvPlane, PagedAppendShape};
use crate::test_support::{run_product, run_product_views};

/// The half nearest to `value`, ties to even: the conversion the paged append promises, written
/// independently of the device.
fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa == 0 { 0 } else { 0x200 };
    }
    let biased = exponent - 127 + 15;
    if biased >= 0x1f {
        return sign | 0x7c00;
    }
    if biased <= 0 {
        if biased < -10 {
            return sign;
        }
        let full = mantissa | 0x80_0000;
        let shift = (14 - biased) as u32;
        let kept = full >> shift;
        let rest = full & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let rounded = if rest > halfway || (rest == halfway && kept & 1 == 1) {
            kept + 1
        } else {
            kept
        };
        return sign | rounded as u16;
    }
    let kept = ((biased as u32) << 10) | (mantissa >> 13);
    let rest = mantissa & 0x1fff;
    let rounded = if rest > 0x1000 || (rest == 0x1000 && kept & 1 == 1) {
        kept + 1
    } else {
        kept
    };
    sign | rounded as u16
}

fn rounded_to_half(value: f32) -> f32 {
    fp16_to_f32(f16_bits(value))
}

pub(super) fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// **A kernel bound to a view reads and writes exactly that range**: a `Q4_K` product whose
/// weights, input and output are views at offsets inside three larger buffers answers bit for bit
/// what it answers over buffers of their own, and no byte of the output buffer outside its view
/// moves. A view that is empty, misaligned or past its buffer is refused.
///
/// **Mutation.** Bind every view at offset zero (the old `setBuffer` offset): the product reads
/// the wrong weights and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_kernel_bound_to_a_view_sees_exactly_its_range() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_00b0);
    let (rows, columns) = (40u32, 4096u32);
    let shape = GemvShape::new(BlockFormat::Q4K, rows, columns).expect("a shape");
    let weights = q4_k_matrix(&mut numbers, rows, columns);
    let input = crate::test_support::round_half(
        &(0..columns)
            .map(|_| numbers.signed_unit())
            .collect::<Vec<f32>>(),
    );

    let own_weights = filled(device, &weights);
    let own_input = filled(device, &f32_bytes(&input));
    let mut own_output = filled(device, &f32_bytes(&vec![0.0; rows as usize]));
    let product = GemmShape::new(BlockFormat::Q4K, 1, rows, columns).expect("a shape");
    run_product(
        device,
        kernels,
        product,
        &own_weights,
        &own_input,
        &mut own_output,
    )
    .expect("it runs");

    // The same bytes placed at offsets inside larger buffers, with other bytes around them.
    let (weight_at, input_at, output_at) = (144 * 1000, 4 * 77, 4 * 13);
    let mut arena = vec![0x5a_u8; weight_at + weights.len() + 4096];
    arena[weight_at..weight_at + weights.len()].copy_from_slice(&weights);
    let mut inputs = f32_bytes(&vec![9.0; 77 + input.len() + 5]);
    inputs[input_at..input_at + input.len() * 4].copy_from_slice(&f32_bytes(&input));
    let arena = filled(device, &arena);
    let inputs = filled(device, &inputs);
    let around = vec![sentinel(); 13 + rows as usize + 7];
    let mut outputs = filled(device, &f32_bytes(&around));
    run_product_views(
        device,
        kernels,
        product,
        MetalView::new(&arena, weight_at, weights.len()).expect("a view"),
        MetalView::new(&inputs, input_at, input.len() * 4).expect("a view"),
        MetalViewMut::new(&mut outputs, output_at, rows as usize * 4).expect("a view"),
    )
    .expect("it runs");
    let viewed = read_f32s(&outputs);
    let own = read_f32s(&own_output);
    for row in 0..rows as usize {
        assert_eq!(viewed[13 + row].to_bits(), own[row].to_bits(), "row {row}");
    }
    for (index, value) in viewed.iter().enumerate() {
        if !(13..13 + rows as usize).contains(&index) {
            assert_eq!(
                value.to_bits(),
                sentinel().to_bits(),
                "element {index} moved"
            );
        }
    }

    for (offset, length) in [
        (0usize, 0usize),
        (2, 16),
        (inputs.byte_len() - 4, 8),
        (usize::MAX - 3, 8),
    ] {
        assert!(
            matches!(
                MetalView::new(&inputs, offset, length),
                Err(MetalError::InvalidView { .. })
            ),
            "offset {offset} length {length}"
        );
    }
    // A view shorter than the shape needs is refused by the kernel constructor.
    assert!(matches!(
        kernels.gemv_nax_decode(
            shape,
            1,
            MetalView::new(&arena, weight_at, weights.len() - 144).expect("a view"),
            &own_input,
            &mut own_output,
        ),
        Err(MetalError::BufferTooSmall { .. })
    ));
}

/// A table of `entries` blocks drawn without repetition from a cache of `blocks`, in a scrambled
/// order, so a kernel that ignored the table would read the wrong rows.
pub(super) fn scrambled_table(numbers: &mut Numbers, entries: u32, blocks: u32) -> Vec<u32> {
    let mut all: Vec<u32> = (0..blocks).collect();
    for index in (1..all.len()).rev() {
        let other = (numbers.next() % (index as u64 + 1)) as usize;
        all.swap(index, other);
    }
    all.truncate(entries as usize);
    all
}

/// **The paged append writes each value as its nearest half, at the row its table names, and
/// nothing else**: the cache is read back bit for bit against an independent conversion, and
/// every element of every block the table does not name keeps its sentinel.
///
/// **Mutation.** Ignore the table (write block `p / block_positions`), or truncate instead of
/// rounding: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_paged_append_writes_nearest_halves_where_the_table_says() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_00b1);
    // A row of eight heads of 128 (eight elements a thread, one row each) and a row of 60 (a thread's eight cross rows).
    for (first, tokens, row_elements) in [
        (0u32, 1u32, 8 * 128u32),
        (0, 40, 8 * 128),
        (17, 1, 8 * 128),
        (30, 18, 8 * 128),
        (47, 1, 8 * 128),
        (0, 3, 60),
        (13, 21, 60),
    ] {
        let (block_positions, blocks) = (16u32, 9u32);
        let paging = KvPaging::new(row_elements, block_positions, blocks).expect("a paging");
        let positions = first + tokens;
        let table = scrambled_table(&mut numbers, paging.table_entries(positions), blocks);
        let table_buffer = filled(device, &u32_bytes(&table));
        let mut source: Vec<f32> = (0..tokens * row_elements)
            .map(|_| numbers.signed_unit() * 3.0)
            .collect();
        // Values a truncating conversion would get wrong, and a tie that rounds to even.
        source[0] = 1.0 + 3.0 / 2048.0;
        if source.len() > 1 {
            source[1] = 1.0 + 1.0 / 2048.0;
        }
        let source_buffer = filled(device, &f32_bytes(&source));
        let mut cache = filled(device, &vec![0xee; paging.key_cache_bytes()]);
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
        let written = cache.as_bytes();
        let mut expected = vec![0xee_u8; paging.key_cache_bytes()];
        for token in 0..tokens {
            let position = first + token;
            let block = table[(position / block_positions) as usize];
            let row = (block * block_positions + position % block_positions) as usize;
            for element in 0..row_elements as usize {
                let half = f16_bits(source[(token * row_elements) as usize + element]);
                let at = (row * row_elements as usize + element) * 2;
                expected[at..at + 2].copy_from_slice(&half.to_le_bytes());
            }
        }
        assert!(
            written == expected.as_slice(),
            "{first} + {tokens} rows of {row_elements}"
        );
    }
    assert_eq!(f16_bits(1.0 + 1.0 / 2048.0), 0x3c00, "a tie rounds to even");
    assert_eq!(f16_bits(1.0 + 3.0 / 2048.0), 0x3c02, "a tie rounds to even");
}

/// **The encoder's append writes each row as its nearest halves, at the position its row names, through the table, and
/// nothing else**: rows of several inputs at scattered positions, read back bit for bit against an independent
/// conversion, every element no row names keeping its sentinel; a row of eight heads of 128 and one of 60, whose threads'
/// eight elements cross rows.
///
/// **Mutation.** Read one position for all of a thread's eight elements where they cross rows, or ignore the table:
/// this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_encoder_append_writes_each_row_where_its_position_says() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_00b2);
    let (block_positions, blocks) = (16u32, 9u32);
    for row_elements in [8 * 128u32, 60] {
        let paging = KvPaging::new(row_elements, block_positions, blocks).expect("a paging");
        let reach = block_positions * blocks;
        let table = scrambled_table(&mut numbers, blocks, blocks);
        let table_buffer = filled(device, &u32_bytes(&table));
        // Two inputs' rows, the second's starting in another block, not in order of position.
        let positions: Vec<u32> = [0u32, 1, 2, 15, 16, 17, 40, 41, 42, 43, 100, 143, 5]
            .into_iter()
            .collect();
        let rows = positions.len() as u32;
        let source: Vec<f32> = (0..rows * row_elements)
            .map(|_| numbers.signed_unit() * 3.0)
            .collect();
        let source_buffer = filled(device, &f32_bytes(&source));
        let positions_buffer = filled(device, &u32_bytes(&positions));
        let mut cache = filled(device, &vec![0xee; paging.key_cache_bytes()]);
        device
            .run(&[kernels
                .kv_append_rows_f16(
                    paging,
                    rows,
                    reach,
                    KvPlane::Key,
                    &source_buffer,
                    &positions_buffer,
                    &table_buffer,
                    &mut cache,
                )
                .expect("a dispatch")])
            .expect("it runs");
        let mut expected = vec![0xee_u8; paging.key_cache_bytes()];
        for (row, &position) in positions.iter().enumerate() {
            let block = table[(position / block_positions) as usize];
            let at_row = (block * block_positions + position % block_positions) as usize;
            for element in 0..row_elements as usize {
                let half = f16_bits(source[row * row_elements as usize + element]);
                let at = (at_row * row_elements as usize + element) * 2;
                expected[at..at + 2].copy_from_slice(&half.to_le_bytes());
            }
        }
        assert!(
            cache.as_bytes() == expected.as_slice(),
            "rows of {row_elements}"
        );
    }
}

/// **The table a part of a span binds**: `table`'s entries for the blocks of positions `[begin, end)`, every other
/// entry a block the span does not hold (as a stream window names only the round's blocks): a part that read a chunk
/// outside itself would read that block's bytes.
fn part_table(paging: KvPaging, table: &[u32], (begin, end): (u32, u32)) -> Vec<u32> {
    let stranger = (0..paging.blocks())
        .find(|block| !table.contains(block))
        .expect("a block the span does not hold");
    let positions = paging.block_positions();
    table
        .iter()
        .enumerate()
        .map(|(index, &block)| {
            let first = index as u32 * positions;
            if first >= begin && first < end {
                block
            } else {
                stranger
            }
        })
        .collect()
}

/// **The prompt's attention in parts of its span is the resident run, bit for bit** (ADR-0069 B3: a span past the
/// stream window): the same rows attended in one dispatch and in parts `cuts` (whole chunks, in order, each part after
/// the first resuming the carry, the last writing the output) give the same bits, and nothing past the output.
pub(super) fn prompt_parts_match(
    device: &MetalDevice,
    kernels: &KernelSet,
    (shape, paging): (AttentionShape, KvPaging),
    (query, table): (&MetalBuffer, &[u32]),
    (keys, values): (&MetalBuffer, &MetalBuffer),
    cuts: &[u32],
    label: &str,
) {
    use crate::kernels::PromptPart;
    let whole_table = filled(device, &u32_bytes(table));
    let outputs = (shape.tokens() * shape.query_heads() * shape.width()) as usize;
    let mut resident = filled(device, &f32_bytes(&vec![sentinel(); outputs + TAIL]));
    device
        .run(&[kernels
            .attention_paged(
                shape,
                paging,
                query,
                &whole_table,
                (keys, values),
                &mut resident,
            )
            .expect("a dispatch")])
        .expect("it runs");
    let mut parted = filled(device, &f32_bytes(&vec![sentinel(); outputs + TAIL]));
    let carry_bytes = PromptPart::carry_bytes(shape);
    let mut carry = device.allocate(carry_bytes).expect("a carry");
    let mut bounds = vec![0];
    bounds.extend_from_slice(cuts);
    bounds.push(u32::MAX);
    for (index, pair) in bounds.windows(2).enumerate() {
        let part = PromptPart::of(
            pair[0],
            pair[1],
            index == 0,
            index + 2 == bounds.len(),
            shape.tokens(),
        );
        let view = MetalViewMut::new(&mut carry, 0, carry_bytes).expect("the carry's view");
        let part_table = filled(
            device,
            &u32_bytes(&part_table(paging, table, (pair[0], pair[1]))),
        );
        device
            .run(&[kernels
                .attention_paged_in_part(
                    shape,
                    paging,
                    (query, &part_table),
                    (keys, values),
                    &mut parted,
                    (part, Some(view)),
                )
                .expect("a part's dispatch")])
            .expect("it runs");
    }
    let (whole, parts) = (read_f32s(&resident), read_f32s(&parted));
    assert_tail_untouched(&parts, outputs);
    for (index, (left, right)) in whole.iter().zip(&parts).enumerate().take(outputs) {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "{label}: element {index} in parts {cuts:?}"
        );
    }
}

/// **Decode and verify rows attended in parts of their span are the resident run, bit for bit** (ADR-0069 B3): the
/// chunk partials of the whole span and its combine, against the partials of parts `cuts` (whole chunks, in order,
/// over one partials buffer) and the same combine; nothing past the output.
pub(super) fn decode_parts_match(
    device: &MetalDevice,
    kernels: &KernelSet,
    (shape, paging): (AttentionShape, KvPaging),
    (query, table): (&MetalBuffer, &[u32]),
    (keys, values): (&MetalBuffer, &MetalBuffer),
    cuts: &[u32],
    label: &str,
) {
    assert!(
        KernelSet::attention_chunk_serves(shape),
        "{label}: a chunked shape"
    );
    let outputs = (shape.tokens() * shape.query_heads() * shape.width()) as usize;
    let partial_bytes = KernelSet::attention_chunk_bytes(shape).max(4);
    let run = |bounds: &[(u32, u32)]| -> Vec<f32> {
        let mut partials = device.allocate(partial_bytes).expect("partials");
        for &range in bounds {
            let table = filled(device, &u32_bytes(&part_table(paging, table, range)));
            device
                .run(&[kernels
                    .attention_chunk_partials_in_part(
                        shape,
                        paging,
                        (query, &table),
                        (keys, values),
                        &mut partials,
                        range,
                    )
                    .expect("a part's dispatch")])
                .expect("it runs");
        }
        let mut output = filled(device, &f32_bytes(&vec![sentinel(); outputs + TAIL]));
        device
            .run(&[kernels
                .attention_chunk_combine(shape, paging, &partials, &mut output)
                .expect("the combine")])
            .expect("it runs");
        read_f32s(&output)
    };
    let whole = run(&[(0, u32::MAX)]);
    let mut edges = vec![0];
    edges.extend_from_slice(cuts);
    edges.push(u32::MAX);
    let parts = run(&edges
        .windows(2)
        .map(|pair| (pair[0], pair[1]))
        .collect::<Vec<_>>());
    assert_tail_untouched(&parts, outputs);
    for (index, (left, right)) in whole.iter().zip(&parts).enumerate().take(outputs) {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "{label}: element {index} in parts {cuts:?}"
        );
    }
}

/// **Decode and verify rows attended in parts of their span have the resident bits** (half cache; ADR-0069 B3):
/// a step's one row and a verify run of several, heads of 128 and 256, parts of one chunk and of several.
///
/// **Mutation.** Let a part write the records of a chunk outside it, or skip the last part's chunks: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn decode_rows_attended_in_parts_of_their_span_have_the_resident_bits() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_de0c);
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
        (16, 4, 256, 4, 200, 16, vec![64, 128, 192]),
    ] {
        let scale = 1.0 / (width as f32).sqrt();
        let shape = AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale)
            .expect("a shape");
        let positions = history + tokens;
        let paging = KvPaging::new(
            kv_heads * width,
            block_positions,
            positions.div_ceil(block_positions) + 3,
        )
        .expect("a paging");
        let table = scrambled_table(
            &mut numbers,
            paging.table_entries(positions),
            paging.blocks(),
        );
        let query: Vec<f32> = (0..tokens * query_heads * width)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let bytes = paging.key_cache_bytes();
        let cache = |numbers: &mut Numbers| -> Vec<u8> {
            (0..bytes / 2)
                .flat_map(|_| f16_bits(numbers.signed_unit()).to_le_bytes())
                .collect()
        };
        let (keys, values) = (
            filled(device, &cache(&mut numbers)),
            filled(device, &cache(&mut numbers)),
        );
        decode_parts_match(
            device,
            kernels,
            (shape, paging),
            (&filled(device, &f32_bytes(&query)), &table),
            (&keys, &values),
            &cuts,
            &format!("half {query_heads}/{kv_heads}x{width}, {tokens} rows after {history}"),
        );
    }
}

/// **A prompt attended in parts of its span has the resident bits** (half cache; ADR-0069 B3's carried running
/// maximum, sum and accumulation): heads of 128 and 256, a prompt after a history and from position zero, parts of one
/// chunk, of several, and one cut inside the rows' own span.
///
/// **Mutation.** Reset the running maximum at a part after the first, or let a part before the last write the
/// output: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_prompt_attended_in_parts_of_its_span_has_the_resident_bits() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_9a27);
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
        (24, 4, 256, 33, 7, 16, vec![64]),
    ] {
        let scale = 1.0 / (width as f32).sqrt();
        let shape = AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale)
            .expect("a shape");
        let positions = history + tokens;
        let row_elements = kv_heads * width;
        let paging = KvPaging::new(
            row_elements,
            block_positions,
            positions.div_ceil(block_positions) + 3,
        )
        .expect("a paging");
        let table = scrambled_table(
            &mut numbers,
            paging.table_entries(positions),
            paging.blocks(),
        );
        let query: Vec<f32> = (0..tokens * query_heads * width)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let bytes = paging.key_cache_bytes();
        let cache = |numbers: &mut Numbers| -> Vec<u8> {
            (0..bytes / 2)
                .flat_map(|_| f16_bits(numbers.signed_unit()).to_le_bytes())
                .collect()
        };
        let (keys, values) = (
            filled(device, &cache(&mut numbers)),
            filled(device, &cache(&mut numbers)),
        );
        prompt_parts_match(
            device,
            kernels,
            (shape, paging),
            (&filled(device, &f32_bytes(&query)), &table),
            (&keys, &values),
            &cuts,
            &format!("half {query_heads}/{kv_heads}x{width}, {tokens} rows after {history}"),
        );
    }
}

/// **Attention over a paged half cache is the tested f32 attention over the same values**: the
/// keys and values rounded to halves, laid out contiguously for `attention_f32` and scattered
/// into scrambled blocks for `attention_paged_f16`, give the same output bit for bit, for decode
/// and prefill shapes, Bielik's 32/8 heads of 128 among them; and the paged output is within the
/// f32 test's operand bound of the reference over the rounded values.
///
/// **Mutation.** Read the table for the wrong block (`position / block_positions + 1`), or the row
/// within a block from the start: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn paged_half_attention_is_the_f32_attention_over_the_same_values() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_00b2);
    for (query_heads, kv_heads, width, tokens, history, block_positions) in [
        (32u32, 8u32, 128u32, 1u32, 0u32, 16u32),
        (32, 8, 128, 1, 37, 16),
        (32, 8, 128, 1, 600, 64),
        (24, 4, 256, 1, 100, 16),
        (32, 8, 128, 9, 0, 16),
        (32, 8, 128, 70, 13, 16),
        (6, 3, 64, 5, 3, 4),
    ] {
        let scale = 1.0 / (width as f32).sqrt();
        let shape = AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale)
            .expect("a shape");
        let positions = history + tokens;
        let row_elements = kv_heads * width;
        let paging = KvPaging::new(
            row_elements,
            block_positions,
            positions.div_ceil(block_positions) + 3,
        )
        .expect("a paging");
        let table = scrambled_table(
            &mut numbers,
            paging.table_entries(positions),
            paging.blocks(),
        );
        let query: Vec<f32> = (0..tokens * query_heads * width)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let cache_elements = (positions * row_elements) as usize;
        let keys: Vec<f32> = (0..cache_elements)
            .map(|_| rounded_to_half(numbers.signed_unit() * 2.0))
            .collect();
        let values: Vec<f32> = (0..cache_elements)
            .map(|_| rounded_to_half(numbers.signed_unit()))
            .collect();
        let scatter = |rows: &[f32]| -> Vec<u8> {
            let mut paged = vec![0x7e_u8; paging.key_cache_bytes()];
            for position in 0..positions {
                let block = table[(position / block_positions) as usize];
                let row = (block * block_positions + position % block_positions) as usize;
                for element in 0..row_elements as usize {
                    let value = rows[(position * row_elements) as usize + element];
                    let at = (row * row_elements as usize + element) * 2;
                    paged[at..at + 2].copy_from_slice(&f16_bits(value).to_le_bytes());
                }
            }
            paged
        };
        let query_buffer = filled(device, &f32_bytes(&query));
        let (contiguous_keys, contiguous_values) = (
            filled(device, &f32_bytes(&keys)),
            filled(device, &f32_bytes(&values)),
        );
        let (paged_keys, paged_values) = (
            filled(device, &scatter(&keys)),
            filled(device, &scatter(&values)),
        );
        let table_buffer = filled(device, &u32_bytes(&table));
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
        // The paged kernel runs on the matrix units with half Q and P: bounded against the f32
        // attention, not bit-equal (the row-by-row equalities are in
        // `attention_rows_have_one_answer_whichever_pass_carries_them`).
        for (index, (left, right)) in expected.iter().zip(&got).enumerate().take(outputs) {
            assert!(
                (left - right).abs() <= 4e-3 * (1.0 + left.abs()),
                "{query_heads}/{kv_heads}x{width}, {tokens} rows after {history}: element \
                 {index}: {left} against {right}"
            );
        }
        // And against the reference, over the rounded values, for the first and last head.
        let width_us = width as usize;
        let group = (query_heads / kv_heads) as usize;
        for token in [0, tokens as usize - 1] {
            let visible = history as usize + token + 1;
            for head in [0, query_heads as usize - 1] {
                let kv = head / group;
                let gather = |cache: &[f32]| -> Vec<f32> {
                    (0..visible)
                        .flat_map(|position| {
                            let start = (position * kv_heads as usize + kv) * width_us;
                            cache[start..start + width_us].to_vec()
                        })
                        .collect()
                };
                let row = (token * query_heads as usize + head) * width_us;
                let mut reference = vec![0.0f32; width_us];
                attend(
                    &query[row..row + width_us],
                    &gather(&keys),
                    &gather(&values),
                    visible,
                    &mut reference,
                );
                for element in 0..width_us {
                    let difference = (got[row + element] - reference[element]).abs();
                    assert!(
                        difference <= 4e-3 * (1.0 + reference[element].abs()),
                        "token {token} head {head} element {element}: {} against {}",
                        got[row + element],
                        reference[element]
                    );
                }
            }
        }
    }
}

/// **The attention has one answer for a row, whoever carries it** (ADR on the one summation
/// order): the prompt walk over many rows, the same rows one at a time, the same rows cut into two
/// passes at an arbitrary point, and the chunk partials with their combine (what a decode step and
/// a verify row run) give every row the same bits; and they are within the matrix units' operand
/// bound of the f32 reference over the rounded values.
#[test]
#[ignore = "opens the Metal device"]
fn attention_rows_have_one_answer_whichever_pass_carries_them() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_00c3);
    for (query_heads, kv_heads, width, tokens, history, block_positions) in [
        (32u32, 8u32, 128u32, 1u32, 0u32, 16u32),
        (32, 8, 128, 1, 37, 16),
        (32, 8, 128, 7, 600, 64),
        (24, 4, 256, 9, 100, 16),
        (32, 8, 128, 70, 13, 16),
        (16, 4, 128, 33, 190, 32),
        (8, 2, 64, 21, 63, 16),
        (8, 2, 256, 130, 0, 64),
    ] {
        let scale = 1.0 / (width as f32).sqrt();
        let shape = AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale)
            .expect("a shape");
        let positions = history + tokens;
        let row_elements = kv_heads * width;
        let paging = KvPaging::new(
            row_elements,
            block_positions,
            positions.div_ceil(block_positions) + 3,
        )
        .expect("a paging");
        let table = scrambled_table(
            &mut numbers,
            paging.table_entries(positions),
            paging.blocks(),
        );
        let query: Vec<f32> = (0..tokens * query_heads * width)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let cache_elements = (positions * row_elements) as usize;
        let keys: Vec<f32> = (0..cache_elements)
            .map(|_| rounded_to_half(numbers.signed_unit() * 2.0))
            .collect();
        let values: Vec<f32> = (0..cache_elements)
            .map(|_| rounded_to_half(numbers.signed_unit()))
            .collect();
        let scatter = |rows: &[f32]| -> Vec<u8> {
            let mut paged = vec![0x7e_u8; paging.key_cache_bytes()];
            for position in 0..positions {
                let block = table[(position / block_positions) as usize];
                let row = (block * block_positions + position % block_positions) as usize;
                for element in 0..row_elements as usize {
                    let value = rows[(position * row_elements) as usize + element];
                    let at = (row * row_elements as usize + element) * 2;
                    paged[at..at + 2].copy_from_slice(&f16_bits(value).to_le_bytes());
                }
            }
            paged
        };
        let table_buffer = filled(device, &u32_bytes(&table));
        let (paged_keys, paged_values) = (
            filled(device, &scatter(&keys)),
            filled(device, &scatter(&values)),
        );
        let row_floats = (query_heads * width) as usize;
        // One pass over rows `first..first + count` (the history grows by `first`).
        let walk = |first: u32, count: u32| -> Vec<f32> {
            let part =
                AttentionShape::new(query_heads, kv_heads, width, count, history + first, scale)
                    .expect("a shape");
            let slice = &query[first as usize * row_floats..(first + count) as usize * row_floats];
            let input = filled(device, &f32_bytes(slice));
            let mut output = filled(device, &f32_bytes(&vec![sentinel(); slice.len() + TAIL]));
            device
                .run(&[kernels
                    .attention_paged(
                        part,
                        paging,
                        &input,
                        &table_buffer,
                        (&paged_keys, &paged_values),
                        &mut output,
                    )
                    .expect("a dispatch")])
                .expect("it runs");
            let got = read_f32s(&output);
            assert_tail_untouched(&got, slice.len());
            got[..slice.len()].to_vec()
        };
        let whole = walk(0, tokens);
        // The same rows, one at a time.
        for row in 0..tokens {
            let single = walk(row, 1);
            for (e, value) in single.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    whole[row as usize * row_floats + e].to_bits(),
                    "{query_heads}/{kv_heads}x{width}, {tokens} rows after {history}: row {row} \
                     alone differs at element {e}"
                );
            }
        }
        // The same rows in two passes, cut inside the pass and inside a chunk.
        if tokens > 2 {
            let cut = tokens / 2 + 1;
            let mut pieces = walk(0, cut);
            pieces.extend(walk(cut, tokens - cut));
            for (e, value) in pieces.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    whole[e].to_bits(),
                    "{query_heads}/{kv_heads}x{width}, {tokens} rows after {history}: cut at {cut} \
                     differs at element {e}"
                );
            }
        }
        // The chunk partials and their combine.
        if KernelSet::attention_chunk_serves(shape) {
            let query_buffer = filled(device, &f32_bytes(&query));
            let mut partials = device
                .allocate(KernelSet::attention_chunk_bytes(shape).max(4))
                .expect("partials");
            let mut output = filled(device, &f32_bytes(&vec![sentinel(); query.len() + TAIL]));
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
                    .attention_chunk_combine(shape, paging, &partials, &mut output)
                    .expect("a dispatch")])
                .expect("it runs");
            let got = read_f32s(&output);
            assert_tail_untouched(&got, query.len());
            for (e, value) in got.iter().take(query.len()).enumerate() {
                assert_eq!(
                    value.to_bits(),
                    whole[e].to_bits(),
                    "{query_heads}/{kv_heads}x{width}, {tokens} rows after {history}: the chunk \
                     partials differ at element {e}"
                );
            }
            // A step's row: each row through the one-row partials (the kernel a pass of one row takes),
            // against its row of the pass of every row (the verify kernel, past one row).
            for row in 0..tokens {
                let part =
                    AttentionShape::new(query_heads, kv_heads, width, 1, history + row, scale)
                        .expect("a shape");
                let slice = &query[row as usize * row_floats..(row as usize + 1) * row_floats];
                let input = filled(device, &f32_bytes(slice));
                let mut partials = device
                    .allocate(KernelSet::attention_chunk_bytes(part).max(4))
                    .expect("partials");
                let mut single = filled(device, &f32_bytes(&vec![sentinel(); slice.len() + TAIL]));
                device
                    .run(&[kernels
                        .attention_chunk_partials(
                            part,
                            paging,
                            &input,
                            &table_buffer,
                            (&paged_keys, &paged_values),
                            &mut partials,
                        )
                        .expect("a dispatch")])
                    .expect("it runs");
                device
                    .run(&[kernels
                        .attention_chunk_combine(part, paging, &partials, &mut single)
                        .expect("a dispatch")])
                    .expect("it runs");
                let single = read_f32s(&single);
                assert_tail_untouched(&single, slice.len());
                for (e, value) in single.iter().take(slice.len()).enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        got[row as usize * row_floats + e].to_bits(),
                        "{query_heads}/{kv_heads}x{width}, {tokens} rows after {history}: row {row}'s step \
                         partials differ from the pass's at element {e}"
                    );
                }
            }
        }
        // And against the reference, over the rounded values, for the first and last head.
        let width_us = width as usize;
        let group = (query_heads / kv_heads) as usize;
        for token in [0, tokens as usize - 1] {
            let visible = history as usize + token + 1;
            for head in [0, query_heads as usize - 1] {
                let kv = head / group;
                let gather = |cache: &[f32]| -> Vec<f32> {
                    (0..visible)
                        .flat_map(|position| {
                            let start = (position * kv_heads as usize + kv) * width_us;
                            cache[start..start + width_us].to_vec()
                        })
                        .collect()
                };
                let row = (token * query_heads as usize + head) * width_us;
                let mut reference = vec![0.0f32; width_us];
                attend(
                    &query[row..row + width_us],
                    &gather(&keys),
                    &gather(&values),
                    visible,
                    &mut reference,
                );
                for element in 0..width_us {
                    let difference = (whole[row + element] - reference[element]).abs();
                    assert!(
                        difference <= 4e-3 * (1.0 + reference[element].abs()),
                        "token {token} head {head} element {element}: {} against {}",
                        whole[row + element],
                        reference[element]
                    );
                }
            }
        }
    }
}

/// **A table that names a block outside the cache, or is too short, is refused before anything
/// is dispatched**, by the append and by the attention alike; so is a cache of another row width.
///
/// **Mutation.** Skip `admit_table` in either constructor: the out-of-range entry is dispatched
/// and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_table_outside_its_cache_is_refused_before_dispatch() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let paging = KvPaging::new(8 * 128, 16, 4).expect("a paging");
    let source = filled(device, &f32_bytes(&vec![0.5; 8 * 128]));
    let mut cache = filled(device, &vec![0; paging.key_cache_bytes()]);
    let past = filled(device, &u32_bytes(&[0, 4]));
    let short = filled(device, &u32_bytes(&[0]));
    let append = PagedAppendShape::new(paging, 16, 1).expect("a shape");
    for table in [&past, &short] {
        assert!(matches!(
            kernels.kv_append_paged(append, KvPlane::Key, &source, table, &mut cache),
            Err(MetalError::InvalidShape { .. })
        ));
    }
    let query = filled(device, &f32_bytes(&vec![0.5; 32 * 128]));
    let mut output = filled(device, &f32_bytes(&vec![0.0; 32 * 128]));
    let attention = AttentionShape::new(32, 8, 128, 1, 16, 0.1).expect("a shape");
    for table in [&past, &short] {
        assert!(matches!(
            kernels.attention_paged(
                attention,
                paging,
                &query,
                table,
                (&cache, &cache),
                &mut output
            ),
            Err(MetalError::InvalidShape { .. })
        ));
    }
    let other_width = KvPaging::new(4 * 128, 16, 4).expect("a paging");
    let fine = filled(device, &u32_bytes(&[0, 1]));
    assert!(matches!(
        kernels.attention_paged(
            attention,
            other_width,
            &query,
            &fine,
            (&cache, &cache),
            &mut output
        ),
        Err(MetalError::InvalidShape { .. })
    ));
}

/// Qwen's interleaved query projection: `tokens` rows of `heads` heads, each `[query | gate]`.
fn interleaved(numbers: &mut Numbers, tokens: u32, heads: u32, width: u32) -> Vec<f32> {
    (0..tokens * heads * 2 * width)
        .map(|_| numbers.signed_unit() * 3.0)
        .collect()
}

/// **A strided RMSNorm de-interleaves while it normalizes**: per-head norms read from Qwen's
/// `[query | gate]` rows at stride 512 answer bit for bit what the contiguous norm answers over the
/// queries copied out first, are within the reference's bound, and write nothing past the output.
///
/// **Mutation.** Read the input at the output's stride: the gate halves are normalized and this
/// fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_strided_rms_norm_reads_every_stride_th_row() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_00b3);
    let (tokens, heads, width) = (3u32, 24u32, 256u32);
    let mixed = interleaved(&mut numbers, tokens, heads, width);
    let queries: Vec<f32> = mixed
        .chunks_exact(2 * width as usize)
        .flat_map(|row| row[..width as usize].to_vec())
        .collect();
    let weight: Vec<f32> = (0..width)
        .map(|_| 0.5 + numbers.signed_unit().abs())
        .collect();
    let rows = tokens * heads;
    let contiguous = RmsNormShape::new(rows, width, 1e-6).expect("a shape");
    let strided = contiguous.with_input_stride(2 * width).expect("a stride");
    let (mixed_buffer, queries_buffer, weight_buffer) = (
        filled(device, &f32_bytes(&mixed)),
        filled(device, &f32_bytes(&queries)),
        filled(device, &f32_bytes(&weight)),
    );
    let elements = (rows * width) as usize;
    let mut from_strided = filled(device, &f32_bytes(&vec![sentinel(); elements + TAIL]));
    let mut from_contiguous = filled(device, &f32_bytes(&vec![sentinel(); elements + TAIL]));
    device
        .run(&[
            kernels
                .rms_norm_f32(strided, &mixed_buffer, &weight_buffer, &mut from_strided)
                .expect("a dispatch"),
            kernels
                .rms_norm_f32(
                    contiguous,
                    &queries_buffer,
                    &weight_buffer,
                    &mut from_contiguous,
                )
                .expect("a dispatch"),
        ])
        .expect("it runs");
    let (got, expected) = (read_f32s(&from_strided), read_f32s(&from_contiguous));
    assert_tail_untouched(&got, elements);
    for (index, (left, right)) in got.iter().zip(&expected).enumerate() {
        assert_eq!(left.to_bits(), right.to_bits(), "element {index}");
    }
    let relative = (width as f32 / 2.0 + 16.0) * 2.0 * UNIT_ROUNDOFF;
    for (row, chunk) in queries.chunks_exact(width as usize).enumerate() {
        let reference = rms_norm(chunk, &weight, 1e-6).expect("reference");
        for (column, value) in reference.iter().enumerate() {
            let at = row * width as usize + column;
            assert!(
                (got[at] - value).abs() <= relative * value.abs(),
                "row {row}"
            );
        }
    }
    assert!(contiguous.with_input_stride(width - 1).is_err());
    assert!(matches!(
        kernels.rms_norm_f32(strided, &queries_buffer, &weight_buffer, &mut from_strided),
        Err(MetalError::BufferTooSmall { .. })
    ));
}

/// **A grouped L2 norm normalizes the query and key heads inside each token's projection row and
/// touches nothing else**: sixteen rows of 128 at the start of every 10240-element token row,
/// bit for bit the contiguous norm over the same rows, every value and key element unchanged.
///
/// **Mutation.** Ignore the group stride (rows read contiguously): the second token's heads are
/// read from the first token's values and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_grouped_l2_norm_stays_inside_its_groups() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_00b4);
    let (tokens, heads, width, stride) = (4u32, 16u32, 128u32, 10_240u32);
    let rows = tokens * heads;
    let projection: Vec<f32> = (0..tokens * stride)
        .map(|_| numbers.signed_unit() * 2.0)
        .collect();
    let heads_only: Vec<f32> = projection
        .chunks_exact(stride as usize)
        .flat_map(|row| row[..(heads * width) as usize].to_vec())
        .collect();
    let grouped = L2NormShape::new(rows, width, 1e-6)
        .expect("a shape")
        .grouped(heads, stride)
        .expect("groups");
    let contiguous = L2NormShape::new(rows, width, 1e-6).expect("a shape");
    let mut in_place = filled(device, &f32_bytes(&projection));
    let mut packed = filled(device, &f32_bytes(&heads_only));
    device
        .run(&[
            kernels
                .l2_norm_f32(grouped, &mut in_place)
                .expect("a dispatch"),
            kernels
                .l2_norm_f32(contiguous, &mut packed)
                .expect("a dispatch"),
        ])
        .expect("it runs");
    let (got, expected) = (read_f32s(&in_place), read_f32s(&packed));
    for token in 0..tokens as usize {
        for element in 0..stride as usize {
            let at = token * stride as usize + element;
            if element < (heads * width) as usize {
                let packed_at = token * (heads * width) as usize + element;
                assert_eq!(
                    got[at].to_bits(),
                    expected[packed_at].to_bits(),
                    "token {token} {element}"
                );
            } else {
                assert_eq!(
                    got[at].to_bits(),
                    projection[at].to_bits(),
                    "untouched {token} {element}"
                );
            }
        }
    }
    assert!(
        contiguous.grouped(5, stride).is_err(),
        "rows not whole groups"
    );
    assert!(
        contiguous.grouped(heads, heads * width - 1).is_err(),
        "stride shorter than a group"
    );
}

/// **The sigmoid gate multiplies each value by the logistic of its gate, read at the gate's
/// stride**: Qwen's attended rows against the gate halves of the interleaved projection, within a
/// few roundings of `value * sigmoid(gate)`, including gates far into both tails.
///
/// **Mutation.** Read the gate contiguously, or multiply by `exp(-g)` instead of the logistic:
/// this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_sigmoid_gate_matches_the_reference() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_00b5);
    let (tokens, heads, width) = (5u32, 24u32, 256u32);
    let mut mixed = interleaved(&mut numbers, tokens, heads, width);
    for (index, gate) in [-90.0f32, -20.0, 0.0, 20.0, 90.0].into_iter().enumerate() {
        mixed[width as usize + index] = gate;
    }
    let values: Vec<f32> = (0..tokens * heads * width)
        .map(|_| numbers.signed_unit() * 4.0)
        .collect();
    let shape = GateShape::new(tokens * heads, width, 2 * width).expect("a shape");
    let mixed_buffer = filled(device, &f32_bytes(&mixed));
    let mut stored = values.clone();
    stored.extend(std::iter::repeat_n(sentinel(), TAIL));
    let mut value_buffer = filled(device, &f32_bytes(&stored));
    device
        .run(&[kernels
            .sigmoid_gate_f32(
                shape,
                MetalView::new(
                    &mixed_buffer,
                    width as usize * 4,
                    mixed.len() * 4 - width as usize * 4,
                )
                .expect("the gate halves"),
                &mut value_buffer,
            )
            .expect("a dispatch")])
        .expect("it runs");
    let got = read_f32s(&value_buffer);
    assert_tail_untouched(&got, values.len());
    for (index, value) in values.iter().enumerate() {
        let row = index / width as usize;
        let gate = mixed[row * 2 * width as usize + width as usize + index % width as usize];
        let expected = value * sigmoid(gate);
        assert!(
            (got[index] - expected).abs()
                <= 8.0 * UNIT_ROUNDOFF * expected.abs() + f32::MIN_POSITIVE,
            "element {index}: gate {gate}, {} against {expected}",
            got[index]
        );
    }
    assert!(GateShape::new(4, 256, 255).is_err());
}

/// **A parameter block is its kernel's struct exactly**: the compiler's reflection says how many
/// bytes the `constant` struct at an index holds, and a checked dispatch whose inline bytes are
/// shorter or longer is refused before anything is encoded — a short block would leave the kernel
/// reading past what it was given. Every kernel constructor of the set passes it (every other test
/// here runs through it).
///
/// **Mutation.** Drop the comparison in `encode`, or let an unreflected index pass: a wrong block
/// is encoded and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_parameter_block_of_the_wrong_size_is_refused() {
    let Opened { device, .. } = &open!();
    let library = device
        .compile(
            "#include <metal_stdlib>\nusing namespace metal;\n\
             struct Params { uint count; uint value; float scale; };\n\
             kernel void probe(device uint *out [[buffer(0)]], constant Params &p [[buffer(1)]],\n\
                               uint i [[thread_position_in_grid]]) {\n\
                 if (i < p.count) { out[i] = p.value + uint(p.scale); }\n\
             }\n",
        )
        .expect("compiles");
    let pipeline = device.pipeline(&library, "probe").expect("a pipeline");
    assert_eq!(
        pipeline.buffer_data_size(1),
        Some(12),
        "the struct the compiler saw"
    );
    let mut output = filled(device, &[0; 64]);
    for bytes in [8usize, 16] {
        let dispatch = MetalDispatch::checked(
            &pipeline,
            vec![
                MetalBinding::Write(&mut output),
                MetalBinding::Inline(vec![0; bytes]),
            ],
            [1, 1, 1],
            [16, 1, 1],
        );
        assert!(
            matches!(
                device.run(&[dispatch]),
                Err(MetalError::ParameterSize {
                    index: 1,
                    expected: 12,
                    ..
                })
            ),
            "{bytes} bytes"
        );
    }
    let fitting = MetalDispatch::checked(
        &pipeline,
        vec![
            MetalBinding::Write(&mut output),
            MetalBinding::Inline([4u32, 7, 0].iter().flat_map(|w| w.to_le_bytes()).collect()),
        ],
        [1, 1, 1],
        [16, 1, 1],
    );
    device.run(&[fitting]).expect("the struct's own size runs");
    // **Fail closed**: a parameter block at an index the compiler gave no size for is refused,
    // not encoded unchecked.
    let unreflected = MetalDispatch::checked(
        &pipeline,
        vec![
            MetalBinding::Write(&mut output),
            MetalBinding::Inline([4u32, 7, 0].iter().flat_map(|w| w.to_le_bytes()).collect()),
            MetalBinding::Inline(vec![0; 4]),
        ],
        [1, 1, 1],
        [16, 1, 1],
    );
    assert!(matches!(
        device.run(&[unreflected]),
        Err(MetalError::ParameterUnreflected { index: 2, .. })
    ));
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn read_f32(buffer: &MetalBuffer) -> Vec<f32> {
    buffer
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// **A batch orders a dispatch after the one that wrote what it reads**, in one command buffer:
/// `b = a + a`, then `c = b + a`, then `a = c + b` reads every earlier write. Wrong ordering or a
/// dispatch that read its input before the write landed shows in the values.
///
/// **Mutation.** Encode the third dispatch's inputs as `c, c`: `a` ends at 6 instead of 5.
#[test]
#[ignore = "opens the Metal device"]
fn a_batch_runs_dependent_dispatches_in_order() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let count = 1 << 16;
    let shape = ElementwiseShape::new(count as u32).expect("a shape");
    let mut set = vec![
        filled(device, &f32_bytes(&vec![1.0; count])),
        filled(device, &f32_bytes(&vec![0.0; count])),
        filled(device, &f32_bytes(&vec![0.0; count])),
    ];
    let mut batch = device.batch(&mut set).expect("a batch");
    for (left, right, output) in [(0, 0, 1), (1, 0, 2), (2, 1, 0)] {
        batch
            .encode(move |set| {
                let ([left, right], [output]) = set.slots([left, right], [output])?;
                kernels.residual_add_f32(shape, left, right, output)
            })
            .expect("encoded");
    }
    assert_eq!(batch.dispatches(), 3);
    batch.finish().expect("completed");
    assert!(read_f32(&set[1]).iter().all(|value| *value == 2.0));
    assert!(read_f32(&set[2]).iter().all(|value| *value == 3.0));
    assert!(read_f32(&set[0]).iter().all(|value| *value == 5.0));
}

/// A batch dropped without `finish` still commits and waits, so its set is complete afterwards.
#[test]
#[ignore = "opens the Metal device"]
fn a_dropped_batch_completes_before_its_set_is_returned() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let count = 1 << 16;
    let shape = ElementwiseShape::new(count as u32).expect("a shape");
    let mut set = vec![
        filled(device, &f32_bytes(&vec![1.5; count])),
        filled(device, &f32_bytes(&vec![0.0; count])),
    ];
    {
        let mut batch = device.batch(&mut set).expect("a batch");
        batch
            .encode(move |set| {
                let ([input], [output]) = set.slots([0], [1])?;
                kernels.residual_add_f32(shape, input, input, output)
            })
            .expect("encoded");
    }
    assert!(read_f32(&set[1]).iter().all(|value| *value == 3.0));
}

/// **A slot written is not also read or written twice, and every slot is inside the set.**
///
/// **Mutation.** Drop the read check: `([0], [0])` hands out `&` and `&mut` of one buffer.
#[test]
#[ignore = "opens the Metal device"]
fn slots_refuse_aliasing_and_strangers() {
    let Opened { device, .. } = &open!();
    let mut set = vec![
        filled(device, &[0; 16]),
        filled(device, &[0; 16]),
        filled(device, &[0; 16]),
    ];
    assert!(
        crate::device::slots(&mut set, [0], [0]).is_err(),
        "read and written"
    );
    assert!(
        crate::device::slots(&mut set, [], [1, 1]).is_err(),
        "written twice"
    );
    assert!(
        crate::device::slots(&mut set, [3], [0]).is_err(),
        "a read outside"
    );
    assert!(
        crate::device::slots(&mut set, [0], [3]).is_err(),
        "a write outside"
    );
    let ([first, again], [last]) =
        crate::device::slots(&mut set, [0, 0], [2]).expect("one buffer read twice is fine");
    assert!(std::ptr::eq(first, again));
    assert_eq!(last.byte_len(), 16);
}

/// One prompt-attention case on a scrambled paged cache: the prompt attention's output and its best device time over
/// `runs` runs.
fn prompt_attention_case(
    device: &MetalDevice,
    kernels: &KernelSet,
    numbers: &mut Numbers,
    (query_heads, kv_heads, width, tokens, history): (u32, u32, u32, u32, u32),
    runs: usize,
) -> (Vec<u8>, f64) {
    let block_positions = 16u32;
    let scale = 1.0 / (width as f32).sqrt();
    let shape =
        AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale).expect("a shape");
    let positions = history + tokens;
    let row_elements = kv_heads * width;
    let paging = KvPaging::new(
        row_elements,
        block_positions,
        positions.div_ceil(block_positions) + 3,
    )
    .expect("a paging");
    let table = scrambled_table(numbers, paging.table_entries(positions), paging.blocks());
    let query: Vec<f32> = (0..tokens * query_heads * width)
        .map(|_| numbers.signed_unit() * 2.0)
        .collect();
    let mut cache = |spread: f32| -> Vec<u8> {
        let mut paged = vec![0x7e_u8; paging.key_cache_bytes()];
        for position in 0..positions {
            let block = table[(position / block_positions) as usize];
            let row = (block * block_positions + position % block_positions) as usize;
            for element in 0..row_elements as usize {
                let at = (row * row_elements as usize + element) * 2;
                paged[at..at + 2]
                    .copy_from_slice(&f16_bits(numbers.signed_unit() * spread).to_le_bytes());
            }
        }
        paged
    };
    let (keys, values) = (filled(device, &cache(2.0)), filled(device, &cache(1.0)));
    let table_buffer = filled(device, &u32_bytes(&table));
    let input = filled(device, &f32_bytes(&query));
    let mut output = filled(device, &f32_bytes(&vec![0.0; query.len()]));
    let mut best = f64::MAX;
    for _ in 0..runs {
        let report = device
            .run(&[kernels
                .attention_paged(
                    shape,
                    paging,
                    &input,
                    &table_buffer,
                    (&keys, &values),
                    &mut output,
                )
                .expect("a dispatch")])
            .expect("it runs");
        best = best.min(report.gpu_seconds);
    }
    (output.as_bytes().to_vec(), best)
}

/// The prompt attention's device time at the 27B's attention (24 query heads over 4 KV heads of 256), a pass of 256 rows
/// after a growing history, and at Bielik 7B's (32 query heads over 8 KV heads of 128), a pass of 512 rows. A timing, not
/// a check; each case prints a digest of its output so a change that claims the same bits is checked against the one
/// before it.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn prompt_attention_speed() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x0a77_9e1e);
    for history in [0u32, 0, 2_048, 8_192, 15_360] {
        let (_, time) = prompt_attention_case(
            device,
            kernels,
            &mut numbers,
            (24, 4, 256, 256, history),
            40,
        );
        eprintln!("ATTN 256 rows after {history}: {:.0} us", time * 1e6);
    }
    for history in [0u32, 0, 1_536, 7_680, 31_744] {
        let (output, time) = prompt_attention_case(
            device,
            kernels,
            &mut numbers,
            (32, 8, 128, 512, history),
            20,
        );
        let digest = output.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
        });
        eprintln!(
            "ATTN 32x8x128 512 rows after {history}: {:.0} us digest={digest:016x}",
            time * 1e6
        );
    }
}

/// One decode-attention case at the 27B's attention (24 query heads over 4 KV heads of 256): `rows` decode rows (one a
/// step, more a verify run) after `history` positions of a paged cache whose blocks are scrambled or, `in_order`, the
/// table's own order (a fresh prompt's); the best device times of the chunk partials and of their combine, each run
/// alone.
fn decode_attention_case(
    device: &MetalDevice,
    kernels: &KernelSet,
    numbers: &mut Numbers,
    (history, rows): (u32, u32),
    runs: usize,
    in_order: bool,
) -> (f64, f64) {
    let (query_heads, kv_heads, width, block_positions) = (24u32, 4u32, 256u32, 16u32);
    let scale = 1.0 / (width as f32).sqrt();
    let row_elements = kv_heads * width;
    let shape =
        AttentionShape::new(query_heads, kv_heads, width, rows, history, scale).expect("a shape");
    let positions = history + rows;
    let paging = KvPaging::new(
        row_elements,
        block_positions,
        positions.div_ceil(block_positions) + 3,
    )
    .expect("a paging");
    let table = if in_order {
        (0..paging.table_entries(positions)).collect()
    } else {
        scrambled_table(numbers, paging.table_entries(positions), paging.blocks())
    };
    let cache: Vec<u8> = (0..paging.key_cache_bytes() / 2)
        .flat_map(|_| f16_bits(numbers.signed_unit()).to_le_bytes())
        .collect();
    let (keys, values) = (filled(device, &cache), filled(device, &cache));
    let table_buffer = filled(device, &u32_bytes(&table));
    let query: Vec<f32> = (0..rows * query_heads * width)
        .map(|_| numbers.signed_unit() * 2.0)
        .collect();
    let input = filled(device, &f32_bytes(&query));
    let mut partials = device
        .allocate(KernelSet::attention_chunk_bytes(shape).max(4))
        .expect("partials");
    let mut output = filled(device, &f32_bytes(&vec![0.0; query.len()]));
    let (mut best_partials, mut best_combine) = (f64::MAX, f64::MAX);
    for _ in 0..runs {
        let report = device
            .run(&[kernels
                .attention_chunk_partials(
                    shape,
                    paging,
                    &input,
                    &table_buffer,
                    (&keys, &values),
                    &mut partials,
                )
                .expect("a dispatch")])
            .expect("it runs");
        best_partials = best_partials.min(report.gpu_seconds);
        let report = device
            .run(&[kernels
                .attention_chunk_combine(shape, paging, &partials, &mut output)
                .expect("a dispatch")])
            .expect("it runs");
        best_combine = best_combine.min(report.gpu_seconds);
    }
    (best_partials, best_combine)
}

/// The K/V bytes one decode row of the 27B's attention reads after `history` positions.
fn decode_attention_bytes(history: u32) -> f64 {
    f64::from(history + 1) * 4.0 * 256.0 * 2.0 * 2.0
}

/// The decode attention's device time at the 27B's attention after a growing history, one row (a step) and sixteen (a
/// DSpine verify run): the chunk partials and their combine, with the K/V bytes the cache holds (the first rows warm the
/// GPU), over scrambled blocks and over blocks in order. A timing, not a check.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn decode_attention_speed() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x0dec_a77e);
    for (history, rows, in_order) in [
        (4_096u32, 1u32, false),
        (4_096, 1, false),
        (4_096, 1, false),
        (32_768, 1, false),
        (65_536, 1, false),
        (131_072, 1, false),
        (32_768, 1, true),
        (131_072, 1, true),
        (4_096, 16, false),
        (32_768, 16, false),
        (131_072, 16, false),
        (131_072, 16, true),
    ] {
        let (partials, combine) =
            decode_attention_case(device, kernels, &mut numbers, (history, rows), 30, in_order);
        let blocks = if in_order {
            "blocks in order"
        } else {
            "blocks scrambled"
        };
        eprintln!(
            "DECODE-ATTN {rows} rows after {history} ({blocks}): partials {:.0} us ({:.0} GB/s of K/V), combine {:.0} us, \
             x16 layers {:.2} ms",
            partials * 1e6,
            decode_attention_bytes(history) / partials / 1e9,
            combine * 1e6,
            (partials + combine) * 16.0 * 1e3
        );
    }
}

/// What the decode chunk partials' time at 131,072 positions is made of: the same case with the score ops, the key
/// loads, the value ops or the value loads compiled out (wrong answers, a timing only).
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn decode_attention_probe_speed() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let probes: [(&str, Option<&str>); 6] = [
        ("full", None),
        (
            "no score ops",
            Some("#define ATTENTION_PROBE_NO_SCORE_OPS 1\n"),
        ),
        (
            "no key loads",
            Some("#define ATTENTION_PROBE_NO_KEY_LOADS 1\n"),
        ),
        (
            "no value ops",
            Some("#define ATTENTION_PROBE_NO_VALUE_OPS 1\n"),
        ),
        (
            "no value loads",
            Some("#define ATTENTION_PROBE_NO_VALUE_LOADS 1\n"),
        ),
        (
            "no loads",
            Some(
                "#define ATTENTION_PROBE_NO_KEY_LOADS 1\n#define ATTENTION_PROBE_NO_VALUE_LOADS 1\n",
            ),
        ),
    ];
    let mut numbers = Numbers(0x0dec_a77f);
    decode_attention_case(device, kernels, &mut numbers, (32_768, 1), 30, false);
    for (name, defines) in probes {
        let probing;
        let set = match defines {
            None => kernels,
            Some(text) => {
                probing = KernelSet::compile_probing(device, Some(text)).expect("a probe library");
                &probing
            }
        };
        let (partials, _) =
            decode_attention_case(device, set, &mut numbers, (131_072, 1), 30, false);
        eprintln!(
            "DECODE-PROBE {name}: partials {:.0} us ({:.0} GB/s of K/V)",
            partials * 1e6,
            decode_attention_bytes(131_072) / partials / 1e9
        );
    }
}

/// The decode chunk partials against the cache's streaming rate: one case at 131,072 positions, the kernels and probe
/// libraries that only read the same key and value bytes (`ATTENTION_PROBE_STREAM`: whole lines, and the half-line order
/// the partials' values once had) run in turn, interleaved, the best of 40 each; the GPU warmed first. The probes'
/// answers are not attention. A timing, not a check.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn decode_attention_against_streaming() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let probes: Vec<(&str, KernelSet)> = [
        ("whole lines", "#define ATTENTION_PROBE_STREAM 1\n"),
        ("half lines", "#define ATTENTION_PROBE_STREAM 2\n"),
    ]
    .iter()
    .map(|(name, text)| {
        (
            *name,
            KernelSet::compile_probing(device, Some(text)).expect("a probe library"),
        )
    })
    .collect();
    let mut numbers = Numbers(0x0dec_a780);
    let history = 131_072u32;
    let (query_heads, kv_heads, width, block_positions) = (24u32, 4u32, 256u32, 16u32);
    let scale = 1.0 / (width as f32).sqrt();
    let shape =
        AttentionShape::new(query_heads, kv_heads, width, 1, history, scale).expect("a shape");
    let positions = history + 1;
    let paging = KvPaging::new(
        kv_heads * width,
        block_positions,
        positions.div_ceil(block_positions) + 3,
    )
    .expect("a paging");
    let table = scrambled_table(
        &mut numbers,
        paging.table_entries(positions),
        paging.blocks(),
    );
    let cache: Vec<u8> = (0..paging.key_cache_bytes() / 2)
        .flat_map(|_| f16_bits(numbers.signed_unit()).to_le_bytes())
        .collect();
    let (keys, values) = (filled(device, &cache), filled(device, &cache));
    let table_buffer = filled(device, &u32_bytes(&table));
    let query: Vec<f32> = (0..query_heads * width)
        .map(|_| numbers.signed_unit() * 2.0)
        .collect();
    let input = filled(device, &f32_bytes(&query));
    let mut partials = device
        .allocate(KernelSet::attention_chunk_bytes(shape))
        .expect("partials");
    let mut run = |set: &KernelSet| -> f64 {
        device
            .run(&[set
                .attention_chunk_partials(
                    shape,
                    paging,
                    &input,
                    &table_buffer,
                    (&keys, &values),
                    &mut partials,
                )
                .expect("a dispatch")])
            .expect("it runs")
            .gpu_seconds
    };
    for _ in 0..20 {
        run(kernels);
    }
    let mut best = vec![f64::MAX; probes.len() + 1];
    for _ in 0..40 {
        for (index, set) in std::iter::once(kernels)
            .chain(probes.iter().map(|(_, set)| set))
            .enumerate()
        {
            best[index] = best[index].min(run(set));
        }
    }
    let bytes = decode_attention_bytes(history);
    eprintln!(
        "DECODE-STREAM the partials: {:.0} us ({:.0} GB/s of K/V)",
        best[0] * 1e6,
        bytes / best[0] / 1e9
    );
    for (index, (name, _)) in probes.iter().enumerate() {
        eprintln!(
            "DECODE-STREAM {name}: {:.0} us ({:.0} GB/s)",
            best[index + 1] * 1e6,
            bytes / best[index + 1] / 1e9
        );
    }
}

/// The FNV-1a fingerprint of a buffer's bytes.
fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// **The attention keeps its bytes** (the pins of a device whose matrix unit is not an ordered adder and whose tensors
/// have the hand layout, the M5 class): for fixed inputs, the prompt attention's rows and the decode chunk partials'
/// combined rows are fingerprinted and compared with the fingerprints of 2026-11-11's kernels. A rewrite of the chunk
/// functions that moves a bit on such a device fails here; another device prints its fingerprints and checks nothing.
#[test]
#[ignore = "opens the Metal device"]
fn the_attention_keeps_its_bytes() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x0a77_b17e);
    let mut found = Vec::new();
    for (query_heads, kv_heads, width, tokens, history) in [
        (24u32, 4u32, 256u32, 100u32, 37u32),
        (24, 4, 256, 3, 900),
        (16, 8, 128, 64, 70),
        (8, 1, 64, 21, 63),
    ] {
        let block_positions = 16u32;
        let scale = 1.0 / (width as f32).sqrt();
        let shape = AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale)
            .expect("a shape");
        let positions = history + tokens;
        let row_elements = kv_heads * width;
        let paging = KvPaging::new(
            row_elements,
            block_positions,
            positions.div_ceil(block_positions) + 3,
        )
        .expect("a paging");
        let table = scrambled_table(
            &mut numbers,
            paging.table_entries(positions),
            paging.blocks(),
        );
        let query: Vec<f32> = (0..tokens * query_heads * width)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let mut cache = |spread: f32| -> Vec<u8> {
            let mut paged = vec![0x7e_u8; paging.key_cache_bytes()];
            for position in 0..positions {
                let block = table[(position / block_positions) as usize];
                let row = (block * block_positions + position % block_positions) as usize;
                for element in 0..row_elements as usize {
                    let at = (row * row_elements as usize + element) * 2;
                    paged[at..at + 2]
                        .copy_from_slice(&f16_bits(numbers.signed_unit() * spread).to_le_bytes());
                }
            }
            paged
        };
        let (keys, values) = (filled(device, &cache(2.0)), filled(device, &cache(1.0)));
        let table_buffer = filled(device, &u32_bytes(&table));
        let input = filled(device, &f32_bytes(&query));
        let mut output = filled(device, &f32_bytes(&vec![0.0; query.len()]));
        device
            .run(&[kernels
                .attention_paged(
                    shape,
                    paging,
                    &input,
                    &table_buffer,
                    (&keys, &values),
                    &mut output,
                )
                .expect("a dispatch")])
            .expect("it runs");
        found.push(fingerprint(output.as_bytes()));
        if KernelSet::attention_chunk_serves(shape) {
            let mut partials = device
                .allocate(KernelSet::attention_chunk_bytes(shape).max(4))
                .expect("partials");
            let mut combined = filled(device, &f32_bytes(&vec![0.0; query.len()]));
            device
                .run(&[kernels
                    .attention_chunk_partials(
                        shape,
                        paging,
                        &input,
                        &table_buffer,
                        (&keys, &values),
                        &mut partials,
                    )
                    .expect("a dispatch")])
                .expect("it runs");
            device
                .run(&[kernels
                    .attention_chunk_combine(shape, paging, &partials, &mut combined)
                    .expect("a dispatch")])
                .expect("it runs");
            found.push(fingerprint(combined.as_bytes()));
        }
    }
    eprintln!(
        "attention fingerprints (wide steps {}): {found:016x?}",
        kernels.attention_wide_steps()
    );
    const M5_CLASS: &[u64] = &[
        0x9051_ce4b_4783_4dfc,
        0x9051_ce4b_4783_4dfc,
        0x7550_6e7a_cda5_95e2,
        0x7550_6e7a_cda5_95e2,
        0x51ae_f840_fb93_1510,
        0x51ae_f840_fb93_1510,
        0xdf7d_5fcc_0535_e761,
        0xdf7d_5fcc_0535_e761,
    ];
    if kernels.matrix_unit_is_m5_class() {
        assert_eq!(found, M5_CLASS, "the attention moved a bit on this device");
    }
}

/// **What bounds the prompt attention** at the 27B's shape (24 over 4 heads of 256, 256 rows after 15,360 positions): the
/// device time of the kernel and of probe libraries that take away the score ops, the key loads, the value products, or
/// several of them (`KernelSet::compile_probing`). A diagnostic; the probes' answers are not attention.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn prompt_attention_probe_speed() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let probes = [
        ("the kernel", None),
        (
            "no score ops",
            Some("#define ATTENTION_PROBE_NO_SCORE_OPS 1\n"),
        ),
        (
            "no key loads",
            Some("#define ATTENTION_PROBE_NO_KEY_LOADS 1\n"),
        ),
        (
            "no value products",
            Some("#define ATTENTION_PROBE_NO_VALUES 1\n"),
        ),
        (
            "no value ops (loads kept)",
            Some("#define ATTENTION_PROBE_NO_VALUE_OPS 1\n"),
        ),
        (
            "no value loads (ops kept)",
            Some("#define ATTENTION_PROBE_NO_VALUE_LOADS 1\n"),
        ),
        (
            "softmax only (no score ops, key loads or values)",
            Some(
                "#define ATTENTION_PROBE_NO_SCORE_OPS 1\n#define ATTENTION_PROBE_NO_KEY_LOADS 1\n#define ATTENTION_PROBE_NO_VALUES 1\n",
            ),
        ),
    ];
    for (name, defines) in probes {
        let probing;
        let set = match defines {
            None => kernels,
            Some(text) => {
                probing = KernelSet::compile_probing(device, Some(text)).expect("a probe library");
                &probing
            }
        };
        let mut numbers = Numbers(0x0a77_9e1f);
        let (_, time) =
            prompt_attention_case(device, set, &mut numbers, (24, 4, 256, 256, 15_360), 30);
        eprintln!("ATTN-PROBE {name}: {:.0} us", time * 1e6);
    }
}

/// One prompt-attention case on a scrambled FP8 paged cache: the output and the best device time over `runs` runs.
fn prompt_attention_case_fp8(
    device: &MetalDevice,
    kernels: &KernelSet,
    numbers: &mut Numbers,
    (query_heads, kv_heads, width, tokens, history): (u32, u32, u32, u32, u32),
    runs: usize,
) -> (Vec<u8>, f64) {
    let block_positions = 16u32;
    let scale = 1.0 / (width as f32).sqrt();
    let shape =
        AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale).expect("a shape");
    let positions = history + tokens;
    let row_elements = kv_heads * width;
    let paging = KvPaging::with_format(
        row_elements,
        block_positions,
        positions.div_ceil(block_positions) + 3,
        crate::shape::KvCacheFormat::Fp8 { head_width: width },
    )
    .expect("a paging");
    let table = scrambled_table(numbers, paging.table_entries(positions), paging.blocks());
    let query: Vec<f32> = (0..tokens * query_heads * width)
        .map(|_| numbers.signed_unit() * 2.0)
        .collect();
    let mut cache = |spread: f32| -> Vec<u8> {
        let mut paged = vec![0_u8; paging.key_cache_bytes()];
        let block_bytes = paging.key_block_bytes();
        let codes = (block_positions * row_elements) as usize;
        for block in 0..paging.blocks() as usize {
            let base = block * block_bytes;
            for at in 0..codes {
                let code = (numbers.signed_unit().abs() * 126.0) as u8;
                let sign = if numbers.signed_unit() < 0.0 { 0x80 } else { 0 };
                paged[base + at] = code.min(0x7E) | sign;
            }
            for head in 0..(block_positions * kv_heads) as usize {
                let s = (spread / 448.0) * (0.5 + numbers.signed_unit().abs());
                let at = base + codes + head * 4;
                paged[at..at + 4].copy_from_slice(&s.to_le_bytes());
            }
        }
        paged
    };
    let (keys, values) = (filled(device, &cache(2.0)), filled(device, &cache(1.0)));
    let table_buffer = filled(device, &u32_bytes(&table));
    let input = filled(device, &f32_bytes(&query));
    let mut output = filled(device, &f32_bytes(&vec![0.0; query.len()]));
    let mut best = f64::MAX;
    for _ in 0..runs {
        let report = device
            .run(&[kernels
                .attention_paged(
                    shape,
                    paging,
                    &input,
                    &table_buffer,
                    (&keys, &values),
                    &mut output,
                )
                .expect("a dispatch")])
            .expect("it runs");
        best = best.min(report.gpu_seconds);
    }
    (output.as_bytes().to_vec(), best)
}

/// **What the FP8 cache's prompt attention spends** at the 27B's shape (24 over 4 heads of 256), 256 and 512 rows
/// after 15,360 and 32,256 positions: the kernel, the walk in which every SIMD group decodes the codes itself, and the
/// f16 cache's kernel on the same shape (`evidence/TF-P02-104/apple-fp8-prompt-staged-20261125.md`). A diagnostic.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn prompt_attention_fp8_probe_speed() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let probes = [
        ("fp8 kernel", None),
        (
            "fp8 unstaged (every SIMD group decodes)",
            Some("#define ATTENTION_PROBE_FP8_UNSTAGED 1\n"),
        ),
    ];
    let sets: Vec<(&str, Option<KernelSet>)> = probes
        .iter()
        .map(|(name, defines)| {
            (
                *name,
                defines.map(|text| {
                    KernelSet::compile_probing(device, Some(text)).expect("a probe library")
                }),
            )
        })
        .collect();
    for &(tokens, history) in &[
        (256u32, 0u32),
        (256, 1_792),
        (256, 7_936),
        (256, 15_360),
        (512, 15_360),
        (512, 32_256),
    ] {
        let shape = (24, 4, 256, tokens, history);
        // Warm the clock.
        let _ = prompt_attention_case(device, kernels, &mut Numbers(1), shape, 10);
        let (_, f16) = prompt_attention_case(device, kernels, &mut Numbers(0x0a77_9e1f), shape, 20);
        eprintln!(
            "FP8-PROBE {tokens} after {history}: f16 kernel {:.0} us",
            f16 * 1e6
        );
        let mut reference = Vec::new();
        for (name, set) in &sets {
            let set = set.as_ref().unwrap_or(kernels);
            let (bytes, time) =
                prompt_attention_case_fp8(device, set, &mut Numbers(0x0a77_9e20), shape, 20);
            if reference.is_empty() {
                reference = bytes.clone();
            }
            eprintln!(
                "FP8-PROBE {tokens} after {history}: {name} {:.0} us, bits {}",
                time * 1e6,
                if bytes == reference {
                    "equal"
                } else {
                    "differ"
                }
            );
        }
    }
}

/// One variant of [`POOL_VARIANTS`]: its name, its shape, whether its cache is FP8 and whether it is the prompt
/// attention (else the decode attention's chunk partials).
type PoolVariant = (&'static str, (u32, u32, u32, u32, u32), bool, bool);

/// **The attention variants [`the_chunk_kernels_take_no_driver_pool`] runs, each in a process of its own**: a name,
/// the shape (query heads, key heads, head width, rows, history), whether the cache is FP8 and whether it is the
/// prompt attention. The decode partials' one-row kernel and verify kernel (rows above one), which share one score
/// loop unrolled four ops at a time, and the prompt attention, which keeps that loop unrolled whole, at the head
/// widths served (128: Bielik 7B; 256: the Qwen 3.x).
const POOL_VARIANTS: [PoolVariant; 10] = [
    (
        "decode partials, one row, width 256, f16 cache",
        (24, 4, 256, 1, 900),
        false,
        false,
    ),
    (
        "decode partials, one row, width 128, f16 cache",
        (32, 8, 128, 1, 900),
        false,
        false,
    ),
    (
        "decode partials, verify of 8 rows, width 128, f16 cache",
        (32, 8, 128, 8, 900),
        false,
        false,
    ),
    (
        "decode partials, verify of 8 rows, width 256, f16 cache",
        (24, 4, 256, 8, 900),
        false,
        false,
    ),
    (
        "decode partials, one row, width 256, FP8 cache",
        (24, 4, 256, 1, 900),
        true,
        false,
    ),
    (
        "decode partials, one row, width 128, FP8 cache",
        (32, 8, 128, 1, 900),
        true,
        false,
    ),
    (
        "decode partials, verify of 8 rows, width 128, FP8 cache",
        (32, 8, 128, 8, 900),
        true,
        false,
    ),
    (
        "decode partials, verify of 8 rows, width 256, FP8 cache",
        (24, 4, 256, 8, 900),
        true,
        false,
    ),
    (
        "prompt attention, 512 rows, width 128, f16 cache",
        (32, 8, 128, 512, 900),
        false,
        true,
    ),
    (
        "prompt attention, 256 rows, width 256, f16 cache",
        (24, 4, 256, 256, 900),
        false,
        true,
    ),
];

/// One dispatch of the kernel of [`POOL_VARIANTS`]`[index]`, then a pause long enough for the parent to read
/// the process (the driver trims its pool only after about a second idle).
fn pool_child(index: usize) {
    let Opened {
        device, kernels, ..
    } = &open!();
    let (_, (query_heads, kv_heads, width, tokens, history), fp8, prompt) = POOL_VARIANTS[index];
    let block_positions = 16u32;
    let shape = AttentionShape::new(
        query_heads,
        kv_heads,
        width,
        tokens,
        history,
        1.0 / (width as f32).sqrt(),
    )
    .expect("a shape");
    let positions = history + tokens;
    let blocks = positions.div_ceil(block_positions) + 3;
    let paging = if fp8 {
        KvPaging::with_format(
            kv_heads * width,
            block_positions,
            blocks,
            crate::shape::KvCacheFormat::Fp8 { head_width: width },
        )
    } else {
        KvPaging::new(kv_heads * width, block_positions, blocks)
    }
    .expect("a paging");
    let mut numbers = Numbers(0x0900_1bad);
    let table = scrambled_table(
        &mut numbers,
        paging.table_entries(positions),
        paging.blocks(),
    );
    let query = vec![0.5_f32; (tokens * query_heads * width) as usize];
    let (keys, values) = (
        filled(device, &vec![0x3c_u8; paging.key_cache_bytes()]),
        filled(device, &vec![0x3c_u8; paging.value_cache_bytes()]),
    );
    let table_buffer = filled(device, &u32_bytes(&table));
    let input = filled(device, &f32_bytes(&query));
    if prompt {
        let mut output = filled(device, &f32_bytes(&vec![0.0; query.len()]));
        device
            .run(&[kernels
                .attention_paged(
                    shape,
                    paging,
                    &input,
                    &table_buffer,
                    (&keys, &values),
                    &mut output,
                )
                .expect("a dispatch")])
            .expect("it runs");
    } else {
        let mut partials = device
            .allocate(KernelSet::attention_chunk_bytes(shape).max(4))
            .expect("partials");
        device
            .run(&[kernels
                .attention_chunk_partials(
                    shape,
                    paging,
                    &input,
                    &table_buffer,
                    (&keys, &values),
                    &mut partials,
                )
                .expect("a dispatch")])
            .expect("it runs");
    }
    std::thread::sleep(std::time::Duration::from_millis(600));
}

macro_rules! pool_children {
    ($($name:ident: $index:expr,)*) => {
        $(
            #[test]
            #[ignore = "the child of the_chunk_kernels_take_no_driver_pool: one kernel variant in its own process"]
            fn $name() {
                pool_child($index);
            }
        )*
        /// The children's test names, in [`POOL_VARIANTS`]' order.
        const POOL_CHILDREN: [&str; POOL_VARIANTS.len()] = [$(stringify!($name),)*];
    };
}

pool_children! {
    pool_child_one_row_256: 0,
    pool_child_one_row_128: 1,
    pool_child_verify_128: 2,
    pool_child_verify_256: 3,
    pool_child_one_row_256_fp8: 4,
    pool_child_one_row_128_fp8: 5,
    pool_child_verify_128_fp8: 6,
    pool_child_verify_256_fp8: 7,
    pool_child_prompt_128: 8,
    pool_child_prompt_256: 9,
}

/// The regions of "Owned physical footprint (unmapped) (graphics)" `footprint` shows for process `pid`: `Ok(0)` where
/// it shows no such line, `Err(None)` where the tool is not there or the process is gone, `Err(Some(line))` where the
/// line is there and its regions cannot be read (the tool's layout changed).
fn unmapped_graphics_regions(pid: u32) -> Result<u64, Option<String>> {
    let output = std::process::Command::new("/usr/bin/footprint")
        .args(["-p", &pid.to_string()])
        .output()
        .map_err(|_| None)?;
    if !output.status.success() {
        return Err(None);
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let Some(line) = text
        .lines()
        .find(|line| line.contains("Owned physical footprint (unmapped) (graphics)"))
    else {
        return Ok(0);
    };
    // "<dirty> <unit> <clean> <unit> <reclaimable> <unit> <regions> Owned physical .."
    line.split_whitespace()
        .nth(6)
        .and_then(|regions| regions.parse().ok())
        .ok_or_else(|| Some(line.to_owned()))
}

/// **None of the attention variants of [`POOL_VARIANTS`] makes the driver take its pool** (TF-P02-104, 2026-11-20,
/// `evidence/TF-P02-104/apple-unmapped-graphics-pool-20261120.md`). A Metal compute kernel whose compiled body is
/// large enough (here: the score loop of `chunk_scores_within` unrolled whole) is backed by the driver with a pool
/// of about 1.2 GB of unmapped graphics memory a process, 150 regions of 8 MiB in `footprint`, taken at the kernel's
/// first dispatch, outside `MTLDevice.currentAllocatedSize` and so outside every figure the backend prices; it stood
/// in every server of a hybrid model or a drafter. The prompt attention shares the loop and keeps it unrolled whole
/// (its kernel never took the pool; a count equal to the loop's trips left it 20 to 40 % slower), so it is read here
/// too. Each variant of [`POOL_VARIANTS`] runs once in a process of its
/// own (this test binary, the child's test alone) and the process's regions are read while it lives: a process that
/// only opened the device shows 18, a kernel that does not trip the pool 18 to 31 with a passing reading of 33 to 47
/// now and then (memory the driver holds for a moment, seen in about one run of five), one that does 150 to 157. The
/// bound is 80, between the two. A child that read fewer than ten regions was not measured (its test did not run,
/// or `footprint` never caught it alive) and fails the test; a child the open-time self-test skipped skips it.
///
/// **Mutation.** `#pragma unroll` on that loop in `kernels_mpp.metal`: the one-row kernel at width 256 and both
/// verify kernels read 150 to 157, over the f16 cache and over the FP8 cache alike (six of the eight variants; the
/// one-row kernel at width 128 stays at 18 to 25), and this fails naming them. A new or reshaped kernel belongs in
/// [`POOL_VARIANTS`].
#[test]
#[ignore = "spawns this test binary under /usr/bin/footprint, a process a kernel variant; run with --ignored"]
fn the_chunk_kernels_take_no_driver_pool() {
    const BOUND: u64 = 80;
    // a process that opened the device and ran a kernel shows at least this many
    const MEASURED: u64 = 10;
    if unmapped_graphics_regions(std::process::id()) == Err(None) {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: /usr/bin/footprint does not answer for this process"
        );
        return;
    }
    let binary = std::env::current_exe().expect("this test binary");
    let mut tripped = Vec::new();
    for (index, child) in POOL_CHILDREN.iter().enumerate() {
        let name = POOL_VARIANTS[index].0;
        let mut process = std::process::Command::new(&binary)
            .args([
                "--exact",
                &format!("device_tests::plumbing::{child}"),
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("the child starts");
        let started = std::time::Instant::now();
        let mut peak = 0;
        loop {
            if process
                .try_wait()
                .expect("the child is waited for")
                .is_some()
            {
                break;
            }
            assert!(
                started.elapsed() < std::time::Duration::from_secs(120),
                "the child {child} did not end"
            );
            match unmapped_graphics_regions(process.id()) {
                Ok(regions) => peak = peak.max(regions),
                Err(None) => {}
                Err(Some(line)) => panic!("footprint's line cannot be read: {line}"),
            }
        }
        let output = process.wait_with_output().expect("the child's output");
        let (said, wrote) = (
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(output.status.success(), "the child {child} failed: {wrote}");
        if wrote.contains("SKIPPED, NOT PASSED") {
            eprintln!("\n!!!!!! SKIPPED, NOT PASSED: the child {child} was skipped: {wrote}");
            return;
        }
        assert!(
            said.contains("1 passed"),
            "the child {child} ran no test: {said}"
        );
        eprintln!("driver-pool {name}: {peak} regions");
        assert!(
            peak >= MEASURED,
            "{name}: {peak} regions read, the kernel's process was not measured"
        );
        if peak > BOUND {
            tripped.push(format!("{name} ({peak} regions)"));
        }
    }
    assert!(
        tripped.is_empty(),
        "the driver took its pool of unmapped graphics memory for: {}",
        tripped.join("; ")
    );
}
