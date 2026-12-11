// =============================================================================
// File: affine.rs
// Description: This backend's side of the MLX affine resident layout (ADR-0016 amendment of 2026-10-07): the dispatch geometry and arguments of the mlx-affine products and gather, and the tests that hold the layout's reading to the independent reference and to the registry.
// Example: cargo test -p tenta-backend-amd --lib kernels::affine
// =============================================================================

//! **One layout, two sources, both exact.** An MLX affine weight at any width, group and scale
//! dtype, and a GGUF `Q4_1` or `Q5_1` tensor, are written into the same resident steps by
//! `tenta_execution_artifact::write_affine_resident` and `write_q4_1_resident` /
//! `write_q5_1_resident`. What a step holds is read back by `read_affine_resident_row`, which is
//! the arithmetic the `mlx-affine` products and gather run on the card: `fma(s, q, b)` in `f32`.
//! The tests below hold that reading to `tenta_reference::mlx::dequantize` — written independently
//! from MLX's published algorithm (ADR-0002) — and to the `NumericRegistry`'s own `gguf-q4-1` and
//! `gguf-q5-1` decode, bit for bit.

use super::program::Program;
use super::qwen::RESIDENT_ROW_SHIFT;
use tenta_execution_artifact::{AFFINE_STEP_COLUMNS, AffineResident};

const _: () = assert!(
    tenta_execution_artifact::INTERLEAVE_ROWS == super::resident::INTERLEAVE,
    "the affine layout interleaves rows in the backend's own groups"
);

/// **Rows one workgroup of the wide, thirty-two- and sixteen-token products answers**: eight waves
/// of sixteen rows. A plane is padded to this (`AFFINE_ROW_PADDING`), so a dispatch's row groups
/// are its padded rows over this. Bound to the generator's emitted operand by `kernel-forge
/// --check`; the single-token product answers `RESIDENT_ROW_GROUP` rows, as every other's does.
pub const GEMM_AFFINE_ROWS_PER_GROUP: usize = 128;
/// **Rows a workgroup of the narrow and micro products answers** (lever 3 of the MLX series): one resident row group,
/// two waves, as `Q4_0`'s sixteen-token tile, so a decode batch's plane spreads over four times the workgroups of the
/// wide tile's. Held to the generator's `FLAT_WAVES` by `kernel-forge --check`.
pub const GEMM_AFFINE_NARROW_ROWS_PER_GROUP: usize = 32;
/// **Tokens one workgroup of the wide product carries**: eight tiles of sixteen. The narrow and
/// micro products carry `GEMM_NARROW_TOKENS_PER_TILE` and `GEMM_MICRO_TOKENS_PER_TILE`.
pub const GEMM_AFFINE_TOKENS_PER_TILE: usize = 128;
/// Threads a gather workgroup holds: one a column of a 128-column step.
pub const AFFINE_GATHER_THREADS: u16 = 128;
/// **The largest table the gather addresses**: its row offsets are 32-bit byte counts.
pub const AFFINE_GATHER_MAX_TABLE_BYTES: u64 = 1 << 32;
/// **Where the products read the group's shift**, `log2(group / 32)`, among their arguments: the
/// word after the row interleave's, so one load takes both.
pub const AFFINE_GROUP_SHIFT_ARGUMENT: usize = 124;

const _: () = assert!(
    GEMM_AFFINE_ROWS_PER_GROUP == tenta_execution_artifact::AFFINE_ROW_PADDING,
    "a padded plane is a whole number of the wide products' row groups"
);

/// The four tiles an affine product has: the wide one (128 tokens), the narrow (32), the micro
/// (16) and the single token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineTile {
    Wide,
    Narrow,
    Micro,
    Single,
}

/// **The `mlx-affine` product that reads a plane of `layout` at `tile`**: one program per width
/// and tile; the group is an argument ([`AFFINE_GROUP_SHIFT_ARGUMENT`]), not a program.
#[must_use]
pub const fn affine_program(layout: AffineResident, tile: AffineTile) -> Program {
    use AffineTile::{Micro, Narrow, Single, Wide};
    use Program as P;
    match (layout.bits(), tile) {
        (2, Wide) => P::MlxAffineQ2GemmF16,
        (2, Narrow) => P::MlxAffineQ2GemmF16T32,
        (2, Micro) => P::MlxAffineQ2GemmF16T16,
        (2, Single) => P::MlxAffineQ2GemmF16T1,
        (3, Wide) => P::MlxAffineQ3GemmF16,
        (3, Narrow) => P::MlxAffineQ3GemmF16T32,
        (3, Micro) => P::MlxAffineQ3GemmF16T16,
        (3, Single) => P::MlxAffineQ3GemmF16T1,
        (4, Wide) => P::MlxAffineQ4GemmF16,
        (4, Narrow) => P::MlxAffineQ4GemmF16T32,
        (4, Micro) => P::MlxAffineQ4GemmF16T16,
        (4, Single) => P::MlxAffineQ4GemmF16T1,
        (5, Wide) => P::MlxAffineQ5GemmF16,
        (5, Narrow) => P::MlxAffineQ5GemmF16T32,
        (5, Micro) => P::MlxAffineQ5GemmF16T16,
        (5, Single) => P::MlxAffineQ5GemmF16T1,
        (6, Wide) => P::MlxAffineQ6GemmF16,
        (6, Narrow) => P::MlxAffineQ6GemmF16T32,
        (6, Micro) => P::MlxAffineQ6GemmF16T16,
        (6, Single) => P::MlxAffineQ6GemmF16T1,
        // `AffineResident` admits no width but these six, so the rest is eight bits.
        (_, Wide) => P::MlxAffineQ8GemmF16,
        (_, Narrow) => P::MlxAffineQ8GemmF16T32,
        (_, Micro) => P::MlxAffineQ8GemmF16T16,
        (_, Single) => P::MlxAffineQ8GemmF16T1,
    }
}

/// **A one-row pass's affine product** (lever 2 of the MLX series): the sixteen-token tile's program read as its column
/// zero (`mlx-affine-q4-t1c`, `-q8-t1c`), so the row answers the bits the micro tile and every wider tile answer for it,
/// in thirty-two-row workgroups ([`RESIDENT_ROW_GROUP`](super::qwen::RESIDENT_ROW_GROUP)) and without fifteen columns
/// of activation loads. The widths the MLX releases of Gemma 4 carry have one; any other answers `None`.
#[must_use]
pub const fn affine_tile_column(layout: AffineResident) -> Option<Program> {
    match layout.bits() {
        4 => Some(Program::MlxAffineQ4GemmF16T1c),
        8 => Some(Program::MlxAffineQ8GemmF16T1c),
        _ => None,
    }
}

/// **An MLX affine product's arguments** (the `MlxAffineQ*GemmF16*` programs): where the answer
/// goes, token major, `rows` to a token; the resident plane; the activation tile, or the single
/// token for the `T1` form; the steps a row holds; the token groups the dispatch covers, a power
/// of two, which the workgroup identifier carries in its low bits; the resident row interleave;
/// and the group.
///
/// **What the programs take on trust is asserted here** (TF-P02-079 review L-8): the token-group
/// count is a power of two (the program cuts the workgroup identifier with its logarithm and a
/// mask), the row count is the padded plane's (whole 128-row groups, so no wave reads past the
/// plane), and the columns are whole 128-column steps. A violation panics before any dispatch
/// exists, because each would read or write past a buffer on the card.
///
/// # Panics
///
/// On a token-group count that is not a power of two, rows that are not a whole number of
/// [`GEMM_AFFINE_ROWS_PER_GROUP`], or columns that are not a whole, nonzero number of steps.
pub fn affine_gemm_arguments(
    output: u64,
    weights: u64,
    activation: u64,
    rows: usize,
    columns: usize,
    token_groups: usize,
    layout: AffineResident,
) -> Vec<(usize, u64)> {
    assert!(
        token_groups.is_power_of_two(),
        "an mlx-affine product's token groups are a power of two, not {token_groups}"
    );
    assert!(
        rows != 0 && rows.is_multiple_of(GEMM_AFFINE_ROWS_PER_GROUP),
        "an mlx-affine product runs over a padded plane of whole 128-row groups, not {rows} rows"
    );
    assert!(
        columns != 0 && columns.is_multiple_of(AFFINE_STEP_COLUMNS),
        "an mlx-affine product's contraction is whole 128-column steps, not {columns} columns"
    );
    vec![
        (0, output),
        (8, weights),
        (16, activation),
        (24, (columns / AFFINE_STEP_COLUMNS) as u64),
        (28, rows as u64),
        (32, u64::from(token_groups.trailing_zeros())),
        (36, (token_groups - 1) as u64),
        (120, u64::from(RESIDENT_ROW_SHIFT)),
        (AFFINE_GROUP_SHIFT_ARGUMENT, u64::from(layout.group_shift())),
    ]
}

/// **The affine gather's arguments** (`MlxAffineGather`): where the hidden state goes, the
/// resident table, the token ids (one `u32` each, one workgroup a token), the steps a row holds,
/// the bits a code and the group.
///
/// **Two bounds stay with the caller** (TF-P02-079 review L-8), as for `EmbedGatherQ8`: every token
/// id must be a row of the table — the program reads the id from the card and indexes the table by
/// it — and the table must be at most 4 GiB, because the program computes a row's byte offset in 32
/// bits (`v_mul_lo_u32`). `plan::mixed_plan` holds the table's bytes to
/// [`AFFINE_GATHER_MAX_TABLE_BYTES`] before building an engine. Each request holds its ids to the
/// vocabulary through `admit_base` before `run_chunk_ending` uploads or dispatches them.
///
/// # Panics
///
/// On columns that are not a whole, nonzero number of 128-column steps.
pub fn affine_gather_arguments(
    hidden: u64,
    table: u64,
    tokens: u64,
    columns: usize,
    layout: AffineResident,
) -> Vec<(usize, u64)> {
    assert!(
        columns != 0 && columns.is_multiple_of(AFFINE_STEP_COLUMNS),
        "an mlx-affine gather reads whole 128-column steps, not {columns} columns"
    );
    vec![
        (0, hidden),
        (8, table),
        (16, tokens),
        (24, (columns / AFFINE_STEP_COLUMNS) as u64),
        (28, u64::from(layout.bits())),
        (32, u64::from(layout.group_shift())),
    ]
}

#[cfg(test)]
mod tests {
    use tenta_execution_artifact::{
        AffineResident, AffineScaleEncoding, AffineSource, read_affine_resident_row,
        write_affine_resident, write_q4_1_resident, write_q5_1_resident,
    };
    use tenta_quant::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
        ScalarByteOrder, decode_block, standard_alias,
    };
    use tenta_reference::mlx::{Affine, dequantize};
    use tenta_reference::safetensors::{StoredType, widen};

    /// **The argument builders refuse what the programs would read past a buffer with**
    /// (TF-P02-079 review L-8): a token-group count that is not a power of two, rows that are not
    /// the padded plane's, and columns that are not whole steps.
    #[test]
    fn the_product_arguments_assert_the_programs_contract() {
        use super::affine_gemm_arguments;
        let layout = AffineResident::new(4, 64).expect("a setting");
        let call = |rows: usize, columns: usize, groups: usize| {
            std::panic::catch_unwind(|| {
                affine_gemm_arguments(0, 0, 0, rows, columns, groups, layout)
            })
            .is_ok()
        };
        assert!(call(256, 1024, 4));
        assert!(!call(256, 1024, 3), "three token groups");
        assert!(!call(200, 1024, 4), "rows not a whole 128-row group");
        assert!(!call(0, 1024, 4), "no rows");
        assert!(!call(256, 1000, 4), "columns not whole steps");
        assert!(!call(256, 0, 4), "no columns");
        let gather = |columns: usize| {
            std::panic::catch_unwind(|| super::affine_gather_arguments(0, 0, 0, columns, layout))
                .is_ok()
        };
        assert!(gather(896));
        assert!(!gather(900));
    }

    /// A deterministic byte stream.
    fn bytes(length: usize, seed: u32) -> Vec<u8> {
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

    /// Scales or biases in `encoding`, finite, with an F16 subnormal and both zeros among them.
    fn pairs(count: usize, encoding: AffineScaleEncoding, seed: u32) -> Vec<u8> {
        let width = if encoding == AffineScaleEncoding::F32 {
            4
        } else {
            2
        };
        let mut stored = bytes(count * width, seed);
        let stored_type = stored_type(encoding);
        for value in stored.chunks_mut(width) {
            if !widen(stored_type, value)[0].is_finite() {
                value[width - 1] &= 0xbf;
            }
        }
        stored[..width].fill(0);
        stored[width..2 * width].fill(0);
        stored[2 * width - 1] = 0x80;
        if encoding == AffineScaleEncoding::F16 {
            stored[2 * width..3 * width].copy_from_slice(&0x8005_u16.to_le_bytes());
        }
        stored
    }

    fn stored_type(encoding: AffineScaleEncoding) -> StoredType {
        match encoding {
            AffineScaleEncoding::F16 => StoredType::F16,
            AffineScaleEncoding::Bf16 => StoredType::Bf16,
            AffineScaleEncoding::F32 => StoredType::F32,
        }
    }

    /// **Every MLX setting at every scale dtype reads back as the reference dequantizes it**, bit
    /// for bit: two to eight bits, groups 32, 64 and 128, F16, BF16 and F32 scales, over three
    /// steps of a row (384 columns, a width that is not a multiple of 256) and forty rows (a short
    /// second group of the interleave). Codes walk every value their width has, including codes
    /// that straddle a byte or a word at 3, 5 and 6 bits.
    ///
    /// Mutation caught: a code read from its neighbour's bits, a chunk copied from the wrong run of
    /// the stream, a pair placed one group early, a BF16 widened as an F16, an F16 subnormal widened
    /// as a normal, or a sum rounded twice. The order of the chunks inside a step is the layout's
    /// own convention, which no reference knows: the transcode's tests pin it, and kernel-forge's
    /// hold the kernels' reading of it to these bytes.
    #[test]
    fn every_mlx_setting_reads_back_as_the_reference_dequantizes_it() {
        let (rows, columns) = (40_usize, 384_usize);
        for bits in [2_u32, 3, 4, 5, 6, 8] {
            for group in [32_usize, 64, 128] {
                for encoding in [
                    AffineScaleEncoding::F16,
                    AffineScaleEncoding::Bf16,
                    AffineScaleEncoding::F32,
                ] {
                    let layout = AffineResident::new(bits, group).expect("an MLX setting");
                    let words = bytes(rows * columns * bits as usize / 8, bits * 131 + 7);
                    let groups = rows * columns / group;
                    let scales = pairs(groups, encoding, bits + 17 * group as u32);
                    let biases = pairs(groups, encoding, bits + 29 * group as u32);
                    let mut resident = vec![0_u8; layout.tensor_bytes(rows, columns).unwrap()];
                    write_affine_resident(
                        &AffineSource {
                            layout,
                            rows,
                            columns,
                            words: &words,
                            scales: &scales,
                            biases: &biases,
                            encoding,
                        },
                        &mut resident,
                    )
                    .expect("an MLX weight");
                    let packed: Vec<u32> = words
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                        .collect();
                    let expected = dequantize(
                        &packed,
                        &widen(stored_type(encoding), &scales),
                        &widen(stored_type(encoding), &biases),
                        Affine::new(bits, group).expect("the reference's setting"),
                        rows,
                        columns,
                    )
                    .expect("the reference's values");
                    for row in 0..rows {
                        let values =
                            read_affine_resident_row(layout, &resident, row, columns).unwrap();
                        for (column, value) in values.iter().enumerate() {
                            assert_eq!(
                                value.to_bits(),
                                expected[row * columns + column].to_bits(),
                                "{bits} bits, group {group}, {encoding:?}: row {row}, column \
                                 {column}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The registry's decode of every block of `stored`, one block of 32 at a time.
    fn registry_decode(alias: &str, stored: &[u8], block_bytes: usize) -> Vec<f32> {
        let registry = NumericRegistry::with_standard_formats().expect("the registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, alias).expect("the alias"))
                .expect("the body"),
        )
        .expect("the reference");
        let mut values = Vec::with_capacity(stored.len() / block_bytes * 32);
        for block in stored.chunks_exact(block_bytes) {
            let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                blocks: 1,
                input_bytes: block_bytes as u64,
                output_elements: 32,
            });
            let mut out = [0_u32; 32];
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut out,
                &mut budget,
            )
            .expect("a block");
            values.extend(out.iter().map(|bits| f32::from_bits(*bits)));
        }
        values
    }

    /// **GGUF `Q4_1` and `Q5_1` read back as the registry decodes them**, bit for bit: the route of
    /// the amendment's section 6. Random blocks — every nibble and every fifth bit, `d` and `m`
    /// either sign, subnormal halves among them — over 33 rows of 256 columns.
    ///
    /// Mutation caught: taking a value's high nibble for its low one, reading `qh` from the wrong
    /// byte or bit, or swapping `d` and `m`.
    #[test]
    fn q4_1_and_q5_1_read_back_as_the_registry_decodes_them() {
        let (rows, columns) = (33_usize, 256_usize);
        for (alias, bits, block_bytes) in [("gguf-q4-1", 4_u32, 20_usize), ("gguf-q5-1", 5, 24)] {
            let blocks = rows * columns / 32;
            let mut stored = bytes(blocks * block_bytes, bits * 977);
            for (index, block) in stored.chunks_exact_mut(block_bytes).enumerate() {
                for half in [0_usize, 2] {
                    // a finite half, every eighth one subnormal
                    block[half + 1] &= 0xbb;
                    if index % 8 == half {
                        block[half + 1] &= 0x83;
                    }
                }
            }
            let layout = AffineResident::new(bits, 32).expect("the legacy setting");
            let mut resident = vec![0_u8; layout.tensor_bytes(rows, columns).unwrap()];
            let write = if bits == 4 {
                write_q4_1_resident
            } else {
                write_q5_1_resident
            };
            write(rows, columns, &stored, &mut resident).expect("legacy blocks");
            let expected = registry_decode(alias, &stored, block_bytes);
            for row in 0..rows {
                let values = read_affine_resident_row(layout, &resident, row, columns).unwrap();
                for (column, value) in values.iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        expected[row * columns + column].to_bits(),
                        "{alias}: row {row}, column {column}"
                    );
                }
            }
        }
    }
}
