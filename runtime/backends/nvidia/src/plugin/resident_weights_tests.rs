// =============================================================================
// File: resident_weights_tests.rs
// Description: The resident weight reader against the host's own producer: a synthetic tensor laid
//              by `write_resident_tensor` reads back as exactly the GGUF form the engine uploads.
// Example: cargo test -p tenta-backend-nvidia resident_weights
// =============================================================================

use super::{ResidentWeights, unrelay_bf16_step, unrelay_mxfp4_step};
use crate::engine::WeightSource;
use crate::loader::split_mxfp4;
use tenta_core_types::encoding_code::{BF16_RESIDENT, MXFP4_RESIDENT, MXFP4_SOURCE};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    BF16_STEP_BYTES, GGML_MXFP4_BLOCK_BYTES, MXFP4_EXACT_SCALES, MXFP4_STEP_BYTES,
    ResidentMetadataSource, relay_bf16_step, relay_mxfp4_step, write_resident_tensor,
};

/// A small deterministic byte generator (xorshift), so every test sees varied codes.
pub(crate) struct Bytes(u64);

impl Bytes {
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub(crate) fn next(&mut self) -> u8 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 24) as u8
    }

    pub(crate) fn fill(&mut self, length: usize) -> Vec<u8> {
        (0..length).map(|_| self.next()).collect()
    }
}

fn a_hash(schema: &str, value: u8) -> ContentHash {
    ContentHash::new(SchemaId::of_source(schema).expect("a schema"), [value; 32])
}

/// ggml MXFP4 blocks for `rows` rows of `columns` elements: varied codes, every scale inside the
/// exact range, and the range's two edges (104 and 128) on the first and last block.
pub(crate) fn mxfp4_blocks(rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    let blocks = rows * columns / 32;
    let mut random = Bytes::new(seed);
    let span = MXFP4_EXACT_SCALES.end() - MXFP4_EXACT_SCALES.start() + 1;
    let mut bytes = Vec::with_capacity(blocks * GGML_MXFP4_BLOCK_BYTES);
    for block in 0..blocks {
        let scale = match block {
            0 => *MXFP4_EXACT_SCALES.start(),
            last if last + 1 == blocks => *MXFP4_EXACT_SCALES.end(),
            _ => MXFP4_EXACT_SCALES.start() + random.next() % span,
        };
        bytes.push(scale);
        bytes.extend(random.fill(16));
    }
    bytes
}

/// The metadata record of an interleaved tensor of `real_rows` rows of `columns` elements, padded
/// to 128 rows as the MXFP4 profile pads, at `offset` of `span`.
pub(crate) fn interleaved_record(
    name: &str,
    source_encoding: u32,
    destination_encoding: u32,
    block: usize,
    (columns, real_rows): (usize, usize),
    (span, offset): (u32, u64),
) -> ResidentMetadataSource {
    let rows = real_rows.div_ceil(128) * 128;
    let steps = columns / 256;
    ResidentMetadataSource {
        name: name.to_owned(),
        source_artifact_hash: a_hash("gguf-artifact", 1),
        source_byte_offset: 0,
        source_byte_length: (real_rows * steps * block) as u64,
        source_dimensions: vec![columns as u64, real_rows as u64],
        source_encoding,
        source_content_hash: a_hash("tentaforge-model-source", 2),
        destination_span: span,
        destination_offset: offset,
        destination_length: (rows * steps * block) as u64,
        destination_rows: rows as u32,
        destination_columns: columns as u32,
        destination_groups: real_rows.div_ceil(32) as u32,
        destination_encoding,
        destination_group_shift: 5,
        destination_row_padding: (rows - real_rows) as u32,
        destination_block_bytes: block as u32,
        destination_alignment: 256,
    }
}

/// The record of an F32 constant of `count` values at `offset` of the constants span.
pub(crate) fn f32_record(name: &str, count: usize, offset: u64) -> ResidentMetadataSource {
    ResidentMetadataSource {
        name: name.to_owned(),
        source_artifact_hash: a_hash("gguf-artifact", 1),
        source_byte_offset: 0,
        source_byte_length: (4 * count) as u64,
        source_dimensions: vec![count as u64],
        source_encoding: 0,
        source_content_hash: a_hash("tentaforge-model-source", 3),
        destination_span: 1,
        destination_offset: offset,
        destination_length: (4 * count) as u64,
        destination_rows: count as u32,
        destination_columns: 1,
        destination_groups: 0,
        destination_encoding: 0,
        destination_group_shift: 0,
        destination_row_padding: 0,
        destination_block_bytes: 4,
        destination_alignment: 4,
    }
}

/// The resident bytes the host's producer lays `bytes` into.
pub(crate) fn resident(record: &ResidentMetadataSource, bytes: &[u8]) -> Vec<u8> {
    let mut destination = vec![0xa5_u8; record.destination_length as usize];
    let written = write_resident_tensor(record, bytes, &mut destination).expect("the producer");
    assert_eq!(written, destination.len());
    destination
}

/// An arena, its records (sorted by name), the original sources (MXFP4, BF16, F32) and the
/// weights and constants spans.
type AnArena = (
    Vec<u8>,
    Vec<ResidentMetadataSource>,
    [Vec<u8>; 3],
    (u64, u64),
    (u64, u64),
);

/// One arena with an MXFP4 matrix, a BF16 matrix and an F32 constant.
fn an_arena((columns, rows): (usize, usize)) -> AnArena {
    let mxfp4 = interleaved_record(
        "blk.0.ffn_up.weight",
        MXFP4_SOURCE,
        MXFP4_RESIDENT,
        MXFP4_STEP_BYTES,
        (columns, rows),
        (0, 0),
    );
    let bf16 = interleaved_record(
        "token_embd.weight",
        1,
        BF16_RESIDENT,
        BF16_STEP_BYTES,
        (columns, rows + 3),
        (0, mxfp4.destination_length.div_ceil(256) * 256),
    );
    let weights_span = (0, bf16.destination_offset + bf16.destination_length);
    let norm = f32_record("blk.0.attn_norm.weight", columns, 0);
    let constants_span = (weights_span.1.div_ceil(256) * 256, norm.destination_length);
    let originals = [
        mxfp4_blocks(rows, columns, 7),
        Bytes::new(9).fill(bf16.source_byte_length as usize),
        Bytes::new(11).fill(norm.source_byte_length as usize),
    ];
    let mut arena = vec![0_u8; (constants_span.0 + constants_span.1) as usize];
    for (record, original, base) in [
        (&mxfp4, &originals[0], weights_span.0),
        (&bf16, &originals[1], weights_span.0),
        (&norm, &originals[2], constants_span.0),
    ] {
        let at = (base + record.destination_offset) as usize;
        let laid = resident(record, original);
        arena[at..at + laid.len()].copy_from_slice(&laid);
    }
    // Sorted by name, as the metadata codec keeps them.
    let records = vec![norm, mxfp4, bf16];
    (arena, records, originals, weights_span, constants_span)
}

/// **Each resident step un-relays to exactly the step it was relayed from**, for MXFP4 and BF16,
/// over many random steps.
///
/// **Mutation.** Swap a nibble, a half or a group in `unrelay_mxfp4_step`, or the lane order in
/// `unrelay_bf16_step`: the round trip fails.
#[test]
fn every_step_unrelays_to_its_source() {
    let mut random = Bytes::new(3);
    let span = MXFP4_EXACT_SCALES.end() - MXFP4_EXACT_SCALES.start() + 1;
    for _ in 0..64 {
        let mut step = random.fill(8 * GGML_MXFP4_BLOCK_BYTES);
        for block in 0..8 {
            step[block * GGML_MXFP4_BLOCK_BYTES] =
                MXFP4_EXACT_SCALES.start() + random.next() % span;
        }
        let mut laid = vec![0_u8; MXFP4_STEP_BYTES];
        relay_mxfp4_step(&step, &mut laid).expect("a relayed step");
        let mut back = vec![0_u8; step.len()];
        unrelay_mxfp4_step(&laid, &mut back);
        assert_eq!(back, step);

        let values = random.fill(BF16_STEP_BYTES);
        let mut laid = vec![0_u8; BF16_STEP_BYTES];
        relay_bf16_step(&values, &mut laid).expect("a relayed step");
        let mut back = vec![0_u8; BF16_STEP_BYTES];
        unrelay_bf16_step(&laid, &mut back);
        assert_eq!(back, values);
    }
}

/// **The arena reads back as the GGUF form the engine uploads**: an MXFP4 matrix as
/// `split_mxfp4` of its ggml blocks with `k` and `n` from its dimensions, a BF16 matrix as its
/// row-major bytes, an F32 constant as its bytes — with row counts that are not multiples of 32
/// (40 and 43 rows, padded to 128) so the padding rows must be dropped, and with scales at both
/// edges of the exact range.
///
/// **Mutation.** Keep the padding rows, read a group at another stride, or skip the un-relay: the
/// bytes differ.
#[test]
fn resident_tensors_read_back_as_their_sources() {
    let (columns, rows) = (512, 40);
    let (arena, records, originals, weights_span, constants_span) = an_arena((columns, rows));
    let mut weights = ResidentWeights::over(&arena, &records, weights_span, constants_span);
    let matrix = weights
        .mxfp4("blk.0.ffn_up.weight")
        .expect("the MXFP4 matrix");
    let (data, scale) = split_mxfp4(&originals[0]);
    assert_eq!(matrix.data, data);
    assert_eq!(matrix.scale, scale);
    assert_eq!((matrix.k, matrix.n), (columns as u32, rows as u32));
    assert_eq!(matrix.scale.first(), Some(&104));
    assert_eq!(matrix.scale.last(), Some(&128));
    assert_eq!(
        weights.bf16("token_embd.weight").expect("the BF16 matrix"),
        originals[1]
    );
    assert_eq!(
        weights.f32s("blk.0.attn_norm.weight").expect("the norm"),
        originals[2]
    );
}

/// **A tensor of more than one group and more than one step reads back too** (300 rows: ten
/// groups, the last of twelve real rows; 1,024 columns: four steps).
#[test]
fn a_tensor_of_many_groups_and_steps_reads_back() {
    let (columns, rows) = (1024, 300);
    let (arena, records, originals, weights_span, constants_span) = an_arena((columns, rows));
    let mut weights = ResidentWeights::over(&arena, &records, weights_span, constants_span);
    let matrix = weights
        .mxfp4("blk.0.ffn_up.weight")
        .expect("the MXFP4 matrix");
    assert_eq!((matrix.data, matrix.scale), split_mxfp4(&originals[0]));
    assert_eq!(
        weights.bf16("token_embd.weight").expect("the BF16 matrix"),
        originals[1]
    );
}

/// **A name is read only as what its record is**: a missing name, an MXFP4 matrix asked for as
/// BF16 or F32, and a record whose length disagrees with its rows are refused, never guessed.
#[test]
fn a_tensor_is_read_only_as_its_record_declares() {
    let (arena, mut records, _, weights_span, constants_span) = an_arena((256, 33));
    let mut weights = ResidentWeights::over(&arena, &records, weights_span, constants_span);
    assert!(weights.mxfp4("blk.0.ffn_gate.weight").is_err());
    assert!(weights.bf16("blk.0.ffn_up.weight").is_err());
    assert!(weights.f32s("blk.0.ffn_up.weight").is_err());
    assert!(weights.mxfp4("token_embd.weight").is_err());
    records[1].destination_length -= 1;
    let mut weights = ResidentWeights::over(&arena, &records, weights_span, constants_span);
    assert!(weights.mxfp4("blk.0.ffn_up.weight").is_err());
    records[1].destination_length += 1;
    records[1].destination_offset = weights_span.1;
    let mut weights = ResidentWeights::over(&arena, &records, weights_span, constants_span);
    assert!(
        weights.mxfp4("blk.0.ffn_up.weight").is_err(),
        "a record past its span"
    );
}

/// **An FP8 channel matrix reads back as its row-major E4M3 codes and one `f32` scale a real row**: laid by hand
/// as the resident record documents (32-row groups, step-major, 256 codes a step, rows padded to 128, the scales
/// after the stored rows' steps), with 40 rows (the padding rows must be dropped) and two steps.
///
/// **Mutation.** Read the groups at another stride, take the scales from the wrong offset or keep the padding rows:
/// the codes or the scales differ.
#[test]
fn an_fp8_channel_matrix_reads_back_as_its_codes_and_row_scales() {
    use tenta_core_types::encoding_code::{FP8_CHANNEL_RESIDENT, FP8_CHANNEL_SOURCE};
    let (columns, rows) = (512_usize, 40_usize);
    let mut record = interleaved_record(
        "blk.0.attn_qkv.weight",
        FP8_CHANNEL_SOURCE,
        FP8_CHANNEL_RESIDENT,
        256,
        (columns, rows),
        (0, 0),
    );
    let stored = record.destination_rows as usize;
    record.destination_length += (stored * 4) as u64;
    let steps = columns / 256;
    let mut random = Bytes::new(5);
    let codes: Vec<u8> = (0..rows * columns).map(|_| random.next() & 0x7e).collect();
    let scales: Vec<f32> = (0..rows).map(|row| 0.001 * (row + 1) as f32).collect();
    let mut arena = vec![0_u8; record.destination_length as usize];
    for row in 0..rows {
        for column in 0..columns {
            let at = (row / 32) * steps * 32 * 256
                + (column / 256) * 32 * 256
                + (row % 32) * 256
                + column % 256;
            arena[at] = codes[row * columns + column];
        }
        let at = stored * columns + 4 * row;
        arena[at..at + 4].copy_from_slice(&scales[row].to_le_bytes());
    }
    let records = vec![record];
    let span = (0, arena.len() as u64);
    let mut weights = ResidentWeights::over(&arena, &records, span, span);
    let matrix = weights
        .fp8("blk.0.attn_qkv.weight")
        .expect("the FP8 matrix");
    assert_eq!((matrix.k, matrix.n), (columns as u32, rows as u32));
    assert_eq!(matrix.codes, codes);
    assert_eq!(matrix.scales, scales);
    assert_eq!(
        weights.kind("blk.0.attn_qkv.weight").expect("a kind"),
        crate::engine::WeightKind::Fp8
    );
}
