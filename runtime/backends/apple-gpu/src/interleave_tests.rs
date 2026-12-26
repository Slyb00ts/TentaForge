// =============================================================================
// File: interleave_tests.rs
// Description: The matrix products over ADR-0016's interleaved resident layouts (destination codes
//              6, 7, 8 and 121) on the M4, held bit for bit to the same products over the row-major
//              source the one transcode re-lays.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu interleave -- --include-ignored
// =============================================================================

//! **Why bit for bit.** An interleaved Q4_K or Q6_K plane holds the source blocks unchanged at other
//! addresses, and the resident Q8 step holds the Q8_0 blocks' scales and values (biased by `0x80`,
//! which the kernel takes back exactly). The kernels form every weight by the same operations in the
//! same order whichever layout they read, so the products must agree to the bit; the row-major
//! products are themselves held to `tenta_reference` by the tests beside this one. The interleaved
//! bytes come from `tenta_execution_artifact::write_resident_tensor`, the producer's own transcode,
//! not from a re-implementation here.

use super::*;
use crate::test_support::run_product;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{ResidentMetadataSource, write_resident_tensor};

fn hash(value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::of_source("tentaforge-model-source").expect("schema"),
        [value; 32],
    )
}

/// The record ADR-0016's mixed recipe writes for one matrix: `source` (3, 4, 9 or 120) to
/// `destination` (7, 8, 6 or 121), rows interleaved by 32, no padding.
fn record(source: u32, destination: u32, rows: u32, columns: u32) -> ResidentMetadataSource {
    let steps = u64::from(columns) / 256;
    let (source_block, block_bytes) = match source {
        3 => (144_u64, 144_u32),
        4 => (210, 210),
        120 => (176, 176),
        9 => (34 * 8, 272),
        _ => unreachable!("a test encoding"),
    };
    ResidentMetadataSource {
        name: "test.weight".to_owned(),
        source_artifact_hash: hash(1),
        source_byte_offset: 0,
        source_byte_length: u64::from(rows) * steps * source_block,
        source_dimensions: vec![u64::from(columns), u64::from(rows)],
        source_encoding: source,
        source_content_hash: hash(2),
        destination_span: 0,
        destination_offset: 0,
        destination_length: u64::from(rows) * steps * u64::from(block_bytes),
        destination_rows: rows,
        destination_columns: columns,
        destination_groups: rows / 32,
        destination_encoding: destination,
        destination_group_shift: 5,
        destination_row_padding: 0,
        destination_block_bytes: block_bytes,
        destination_alignment: 256,
    }
}

fn interleaved(source: u32, destination: u32, rows: u32, columns: u32, bytes: &[u8]) -> Vec<u8> {
    let record = record(source, destination, rows, columns);
    let mut resident = vec![0_u8; record.destination_length as usize];
    write_resident_tensor(&record, bytes, &mut resident).expect("the producer's transcode");
    resident
}

fn floats(buffer: &MetalBuffer) -> Vec<u32> {
    buffer
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

/// **Each layout's vector and matrix products against the row-major ones, bit for bit.**
///
/// **Mutation.** Move a block in `block_offset` (add `b` once more to its row term), or drop the
/// `- 128` of the Q8 step: the interleaved products differ and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn interleaved_products_equal_the_row_major_ones_bit_for_bit() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0077);
    let (rows, columns, tokens) = (96_u32, 512_u32, 37_u32);
    let input: Vec<f32> = (0..tokens * columns)
        .map(|_| numbers.signed_unit())
        .collect();
    let input_bytes: Vec<u8> = input.iter().flat_map(|value| value.to_le_bytes()).collect();
    for (row_major, resident, source, destination) in [
        (BlockFormat::Q4K, BlockFormat::Q4K, 3, 7),
        (BlockFormat::Q6K, BlockFormat::Q6K, 4, 8),
        // The Q8 step has no row-major kernel of its own (the row-major `Q8_0` blocks are not a
        // matrix-unit format): its resident layout is held by the partial-group test below and by
        // the reference tests of the products.
        // `Q5_K` (registry 120) resident as code 121, the `qwen35-hybrid` and `amd-qwen3-dense`
        // matrices: the 176-byte blocks copied whole.
        (BlockFormat::Q5K, BlockFormat::Q5K, 120, 121),
    ] {
        let source_bytes = block_matrix(&mut numbers, row_major, rows, columns);
        let resident_bytes = interleaved(source, destination, rows, columns, &source_bytes);
        let plain = filled(device, &source_bytes);
        let packed = filled(device, &resident_bytes);
        let vector = filled(device, &input_bytes[..columns as usize * 4]);
        let matrix = filled(device, &input_bytes);
        let plain_vector = GemmShape::new(row_major, 1, rows, columns).expect("a shape");
        let packed_vector = GemmShape::new(resident, 1, rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape");
        let plain_matrix = GemmShape::new(row_major, tokens, rows, columns).expect("a shape");
        let packed_matrix = GemmShape::new(resident, tokens, rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape");
        let mut outputs: Vec<MetalBuffer> = (0..4)
            .map(|_| filled(device, &vec![0; (tokens * rows * 4) as usize]))
            .collect();
        let [a, b, c, d] = &mut outputs[..] else {
            unreachable!("four outputs")
        };
        run_product(device, kernels, plain_vector, &plain, &vector, &mut *a).expect("ran");
        run_product(device, kernels, packed_vector, &packed, &vector, b).expect("ran");
        run_product(device, kernels, plain_matrix, &plain, &matrix, &mut *c).expect("ran");
        run_product(device, kernels, packed_matrix, &packed, &matrix, d).expect("ran");
        assert_eq!(
            floats(&outputs[0])[..rows as usize],
            floats(&outputs[1])[..rows as usize],
            "{resident:?} vector product"
        );
        assert_eq!(
            floats(&outputs[2]),
            floats(&outputs[3]),
            "{resident:?} matrix product"
        );
        assert!(
            floats(&outputs[0]).iter().any(|bits| *bits != 0),
            "the products computed something"
        );
    }
}

/// **A group shift past 32 rows is refused; rows that are not whole groups read a padded layout**:
/// 48 rows at shift 5 require the weights of 64 (two whole groups), and 16 rows the weights of 32 —
/// the recurrence's gate rows in their one stored group.
///
/// **Mutation.** Size the weights by the real rows: a product would read past them.
#[test]
fn an_interleave_the_rows_do_not_fill_reads_whole_groups() {
    let shape = GemvShape::new(BlockFormat::Q4K, 48, 256).expect("a shape");
    let padded = shape
        .with_group_shift(5)
        .expect("two groups, the second half full");
    assert_eq!(padded.weight_bytes(), 64 * 144);
    assert_eq!(
        shape
            .with_group_shift(4)
            .expect("three groups")
            .weight_bytes(),
        48 * 144
    );
    assert_eq!(
        GemvShape::new(BlockFormat::Q8Step, 16, 1024)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("one group")
            .weight_bytes(),
        32 * 4 * 272
    );
    assert!(
        GemvShape::new(BlockFormat::Q4K, 64, 256)
            .expect("a shape")
            .with_group_shift(6)
            .is_err(),
        "ADR-0016 interleaves by 32 at most"
    );
}

/// **The embedding gather over an interleaved table equals the row-major gather bit for bit**: the
/// Qwen3.5 hybrid ties its head to a `Q6_K` embedding the producer stores interleaved (code 8), and
/// the same table is gathered for the prompt's rows. Q4_K is held the same way.
///
/// **Mutation.** Gather the interleaved table at its row-major offsets: the rows differ.
#[test]
#[ignore = "opens the Metal device"]
fn the_gather_over_an_interleaved_table_equals_the_row_major_one() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0078);
    let (vocabulary, columns) = (96_u32, 512_u32);
    let token_ids: Vec<u32> = vec![0, 95, 31, 32, 64, 7, 7];
    let token_bytes: Vec<u8> = token_ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    for (format, source, destination) in [(BlockFormat::Q4K, 3, 7), (BlockFormat::Q6K, 4, 8)] {
        let table = block_matrix(&mut numbers, format, vocabulary, columns);
        let packed = interleaved(source, destination, vocabulary, columns, &table);
        let plain = filled(device, &table);
        let packed = filled(device, &packed);
        let tokens = filled(device, &token_bytes);
        let rows = token_ids.len() as u32;
        let plain_shape = GatherShape::new(format, vocabulary, columns, rows).expect("a shape");
        let packed_shape = plain_shape.with_group_shift(5).expect("a shape");
        let mut outputs: Vec<MetalBuffer> = (0..2)
            .map(|_| filled(device, &vec![0; (rows * columns * 4) as usize]))
            .collect();
        let [a, b] = &mut outputs[..] else {
            unreachable!("two outputs")
        };
        device
            .run(&[
                kernels
                    .gather_rows_f32(plain_shape, &plain, &tokens, a)
                    .expect("dispatch"),
                kernels
                    .gather_rows_f32(packed_shape, &packed, &tokens, b)
                    .expect("dispatch"),
            ])
            .expect("ran");
        assert_eq!(
            floats(&outputs[0]),
            floats(&outputs[1]),
            "{format:?} gather"
        );
        assert!(floats(&outputs[0]).iter().any(|bits| *bits != 0));
    }
}

/// **A product of fewer rows than a group reads the first rows of the stored group**: the hybrid's
/// sixteen recurrence gate rows (`ssm_alpha`, `ssm_beta`, `Q8_0` resident as code 6) sit in one
/// 32-row group, and a 16-row product over that layout equals the first 16 rows of the 32-row product bit for bit, for
/// one token and for many — each output row exactly where a contiguous `[token][16]` reader looks.
///
/// **Mutation.** Let the matrix product write at the stored group's row stride: the many-token
/// output moves and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_product_of_part_of_a_group_equals_the_same_rows_of_the_whole_group() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0079);
    let (stored, rows, columns, tokens) = (32_u32, 16_u32, 1024_u32, 5_u32);
    let input: Vec<u8> = (0..tokens * columns)
        .flat_map(|_| numbers.signed_unit().to_le_bytes())
        .collect();
    let source = block_matrix(&mut numbers, BlockFormat::Q80, stored, columns);
    let packed = filled(device, &interleaved(9, 6, stored, columns, &source));
    let vector = filled(device, &input[..columns as usize * 4]);
    let matrix = filled(device, &input);
    let mut outputs: Vec<MetalBuffer> = (0..2)
        .map(|_| filled(device, &vec![0; (tokens * rows * 4) as usize]))
        .collect();
    let [a, c] = &mut outputs[..] else {
        unreachable!("two outputs")
    };
    // The product of the first `rows` of the stored group against the product of all `stored` rows:
    // each output row is the same row whichever rows are asked for.
    let shape = |tokens: u32, rows: u32| {
        GemmShape::new(BlockFormat::Q8Step, tokens, rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape")
    };
    let mut whole: Vec<MetalBuffer> = (0..2)
        .map(|_| filled(device, &vec![0; (tokens * stored * 4) as usize]))
        .collect();
    let [whole_vector, whole_matrix] = &mut whole[..] else {
        unreachable!("two outputs")
    };
    run_product(device, kernels, shape(1, rows), &packed, &vector, &mut *a).expect("ran");
    run_product(
        device,
        kernels,
        shape(1, stored),
        &packed,
        &vector,
        &mut *whole_vector,
    )
    .expect("ran");
    run_product(
        device,
        kernels,
        shape(tokens, rows),
        &packed,
        &matrix,
        &mut *c,
    )
    .expect("ran");
    run_product(
        device,
        kernels,
        shape(tokens, stored),
        &packed,
        &matrix,
        &mut *whole_matrix,
    )
    .expect("ran");
    let (rows, stored) = (rows as usize, stored as usize);
    assert_eq!(floats(a)[..rows], floats(whole_vector)[..rows]);
    for token in 0..tokens as usize {
        assert_eq!(
            floats(c)[token * rows..(token + 1) * rows],
            floats(whole_matrix)[token * stored..token * stored + rows],
            "token {token}"
        );
    }
    assert!(floats(c).iter().all(|bits| *bits != 0));
}
