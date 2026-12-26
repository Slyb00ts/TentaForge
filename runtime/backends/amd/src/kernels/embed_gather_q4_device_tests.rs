// =============================================================================
// File: embed_gather_q4_device_tests.rs
// Description: The interleaved Q4_K embedding gather on the card: every row it expands, bit for bit, against the registry's decode of the same row of the row-major source table, after the ADR-0016 transcode to code 7.
// Example: cargo test -p tenta-backend-amd --features amd --lib embed_gather_q4 -- --ignored --nocapture
// =============================================================================

//! **What `EmbedGatherQ4` promises**: a token's row of the hidden state is the registry's
//! `gguf-q4-k` decode of that token's row of the file's table, whatever the interleaved layout did
//! to where its blocks sit. The table here is the file's row-major `Q4_K` bytes passed through the
//! one ADR-0016 transcode ([`write_resident_tensor`], source code 3 to destination code 7 at group
//! shift 5), so the layout the kernel addresses is the one a load writes, not one this test
//! re-derives; the golden is computed from the source rows, before the transcode. Nothing here is a
//! model.

use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, embed_arguments};
use crate::memory::MemoryBuffer;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{ResidentMetadataSource, write_resident_tensor};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
    ScalarByteOrder, decode_block, standard_alias,
};

const BLOCK_BYTES: usize = 144;
const BLOCK_ELEMENTS: usize = 256;
/// ADR-0016's row padding for code 7.
const ROW_PADDING_MULTIPLE: usize = 256;

/// A deterministic byte stream.
fn stream(length: usize, seed: u32) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x2545_f491) | 1;
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect()
}

/// A row-major `Q4_K` table of `rows` by `columns`: random blocks whose `d` and `dmin` are finite
/// halves of either sign, every seventh one subnormal.
fn source_table(rows: usize, columns: usize, seed: u32) -> Vec<u8> {
    let mut table = stream(rows * columns / BLOCK_ELEMENTS * BLOCK_BYTES, seed);
    for (index, block) in table
        .as_chunks_mut::<BLOCK_BYTES>()
        .0
        .iter_mut()
        .enumerate()
    {
        for field in [0_usize, 2] {
            // exponent below the all-ones one: never an infinity or a NaN
            block[field + 1] &= 0xbb;
            if (index + field) % 7 == 0 {
                block[field + 1] &= 0x83;
            }
        }
    }
    table
}

/// The record a load writes the table under: source code 3, destination code 7 at group shift 5,
/// rows padded to 256.
fn record(rows: usize, columns: usize) -> ResidentMetadataSource {
    let padded = rows.div_ceil(ROW_PADDING_MULTIPLE) * ROW_PADDING_MULTIPLE;
    let steps = columns / BLOCK_ELEMENTS;
    let hash = ContentHash::new(
        SchemaId::of_source("tentaforge-model-source").expect("schema"),
        [7; 32],
    );
    ResidentMetadataSource {
        name: "token_embd.weight".to_owned(),
        source_artifact_hash: hash.clone(),
        source_byte_offset: 0,
        source_byte_length: (rows * steps * BLOCK_BYTES) as u64,
        source_dimensions: vec![columns as u64, rows as u64],
        source_encoding: 3,
        source_content_hash: hash,
        destination_span: 0,
        destination_offset: 0,
        destination_length: (padded * steps * BLOCK_BYTES) as u64,
        destination_rows: padded as u32,
        destination_columns: columns as u32,
        destination_groups: (padded / 32) as u32,
        destination_encoding: 7,
        destination_group_shift: 5,
        destination_row_padding: (padded - rows) as u32,
        destination_block_bytes: BLOCK_BYTES as u32,
        destination_alignment: 256,
    }
}

/// The registry's decode of one row of the row-major table, as `f32` bits.
fn decoded_row(table: &[u8], row: usize, columns: usize) -> Vec<u32> {
    let registry = NumericRegistry::with_standard_formats().expect("the registry");
    let storage = RegisteredSemanticRef::of(
        registry
            .resolve(&standard_alias(&registry, "gguf-q4-k").expect("the Q4_K alias"))
            .expect("the Q4_K body"),
    )
    .expect("the Q4_K reference");
    let steps = columns / BLOCK_ELEMENTS;
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks: steps as u64,
        input_bytes: (steps * BLOCK_BYTES) as u64,
        output_elements: columns as u64,
    });
    let start = row * steps * BLOCK_BYTES;
    let mut values = vec![0_u32; columns];
    for (step, out) in values
        .as_chunks_mut::<BLOCK_ELEMENTS>()
        .0
        .iter_mut()
        .enumerate()
    {
        let at = start + step * BLOCK_BYTES;
        decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes: &table[at..at + BLOCK_BYTES],
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            out,
            &mut budget,
        )
        .expect("a Q4_K block");
    }
    values
}

/// A device buffer holding `bytes`.
fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len() as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

/// Gathers `ids` out of the table of `rows` by `columns` on the card and holds every element to the
/// registry's decode of the source row; answers how many elements were compared.
fn gather_matches_the_registry(
    runner: &mut DispatchRunner,
    rows: usize,
    columns: usize,
    ids: &[u32],
    seed: u32,
) -> usize {
    let source = source_table(rows, columns, seed);
    let record = record(rows, columns);
    let mut resident = vec![0_u8; record.destination_length as usize];
    write_resident_tensor(&record, &source, &mut resident).expect("the ADR-0016 transcode");
    let table = upload(runner, &resident);
    let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let tokens = upload(runner, &id_bytes);
    let output = upload(runner, &vec![0xff; ids.len() * columns * 4]);
    let row_bytes = columns / BLOCK_ELEMENTS * BLOCK_BYTES;
    runner
        .submit(&[Dispatch {
            program: Program::EmbedGatherQ4,
            barrier: true,
            workgroups: ids.len() as u32,
            arguments: embed_arguments(output.va(), table.va(), tokens.va(), columns, row_bytes),
        }])
        .expect("the gather runs");
    let got = output.read_f32(0, ids.len() * columns).expect("read");
    let mut wrong = 0_usize;
    for (index, id) in ids.iter().enumerate() {
        let expected = decoded_row(&source, *id as usize, columns);
        let row = &got[index * columns..(index + 1) * columns];
        for (column, (value, bits)) in row.iter().zip(&expected).enumerate() {
            if value.to_bits() != *bits {
                if wrong < 8 {
                    println!(
                        "embed-gather-q4 rows={rows} columns={columns} id={id} column={column}: \
                         {value} against {}",
                        f32::from_bits(*bits)
                    );
                }
                wrong += 1;
            }
        }
    }
    println!(
        "embed-gather-q4 rows={rows} columns={columns} ids={} differing={wrong}/{}",
        ids.len(),
        ids.len() * columns
    );
    assert_eq!(wrong, 0, "rows {rows}, columns {columns}");
    ids.len() * columns
}

/// **Every gathered row is the registry's decode of the file's row, bit for bit**: a table of 300
/// rows (nine whole groups of 32 and a short tenth of 12, padded to 512 by the transcode) at four
/// steps, read at both ends (0, 299), at the edges of a group (31, 32, 287, 288) and at sixty
/// random ids, repeats included; then a table at the Qwen 3.8 27B width (5,120, twenty steps) of
/// 257 rows, its last group holding one real row, read at 0, 255, 256 and random ids.
///
/// **Mutation caught:** `EmbedGather` (the row-major reading) in place of `EmbedGatherQ4`, a group
/// stride of one block, or a nibble read from the `Q5_K` offset: rows differ.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_interleaved_gather_expands_rows_as_the_registry_decodes_them() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let random = |count: usize, rows: usize, seed: u32| -> Vec<u32> {
        stream(count * 4, seed)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word) % rows as u32)
            .collect()
    };
    let mut ids = vec![0_u32, 299, 31, 32, 287, 288, 299, 0];
    ids.extend(random(60, 300, 11));
    let mut compared = gather_matches_the_registry(&mut runner, 300, 1_024, &ids, 5);
    let mut ids = vec![0_u32, 256, 255, 1, 256];
    ids.extend(random(27, 257, 13));
    compared += gather_matches_the_registry(&mut runner, 257, 5_120, &ids, 9);
    println!("embed-gather-q4 compared={compared}");
}
