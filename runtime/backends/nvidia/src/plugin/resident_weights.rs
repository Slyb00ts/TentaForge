// =============================================================================
// File: resident_weights.rs
// Description: The engine's weights read out of a sealed resident arena: every tensor found by
//              its GGUF name in the metadata records and its interleaved resident steps laid back
//              into the row-major form the engine uploads (MXFP4 codes and scales, BF16, F32).
// Example: let engine = Engine::from_source(&card, &sealed.shape, &mut ResidentWeights::of(&sealed), limits, None)?;
// =============================================================================

//! **The exact inverse of the host's producer.** `tenta_execution_artifact::write_resident_tensor`
//! lays a source tensor into ADR-0016's interleaved resident form: rows in groups of 32, padded to
//! the profile's multiple, each 256-element step at
//! `group * steps * 32 * block + step * 32 * block + row_in_group * block`, and each step re-laid
//! by `relay_mxfp4_step` (MXFP4, 136 bytes) or `relay_bf16_step` (BF16, 512 bytes). This module
//! reads that layout back: the padding rows are dropped, each step is un-relayed, and an MXFP4
//! matrix becomes ggml's 17-byte blocks again, split by [`split_mxfp4`] into the code and scale
//! arrays the engine's kernels read — so a model loaded through the arena gets the bytes it gets
//! from the GGUF file, bit for bit. Every relay copies bytes and changes none, so the inverse is
//! exact. F32 constants are row-major and read as they are.

// The executor builds the engine from a sealed model in the next slice; until then only the tests
// read these weights.
#![allow(dead_code)]

use crate::engine::{
    AffineWeight, Bf16Weight, EngineError, Fp8Weight, KQuantWeight, Mxfp4Weight, Nvfp4Weight,
    Q8Weight, WeightKind, WeightSource,
};
use crate::loader::{split_mxfp4, split_nvfp4, split_q8_0};
use crate::plugin::model_load::{
    CONSTANTS_SPAN_ORDINAL, NvidiaArena, NvidiaSealedModel, WEIGHTS_SPAN_ORDINAL, source_named,
};
use tenta_core_types::encoding_code::{BF16_RESIDENT, MLX_AFFINE_RESIDENT, MXFP4_RESIDENT};
use tenta_execution_artifact::{
    BF16_STEP_BYTES, BLOCK_ELEMENTS, GGML_MXFP4_BLOCK_BYTES, INTERLEAVE_ROWS, MXFP4_STEP_BYTES,
    ResidentMetadataSource, bf16_resident_offset,
};

type R<T> = Result<T, EngineError>;

/// The engine's weights over one sealed arena.
pub(crate) struct ResidentWeights<'a, A: NvidiaArena> {
    arena: &'a A,
    /// The metadata records, sorted by name.
    sources: &'a [ResidentMetadataSource],
    /// `(arena offset, length)` of the weights span and of the constants span.
    weights_span: (u64, u64),
    constants_span: (u64, u64),
}

impl<'a, A: NvidiaArena> ResidentWeights<'a, A> {
    /// The weights of a sealed model.
    pub(crate) fn of(sealed: &'a NvidiaSealedModel<A>) -> Self {
        Self::over(
            &sealed.arena,
            &sealed.metadata.sources,
            sealed.weights_span,
            sealed.constants_span,
        )
    }

    /// The weights of `sources` (sorted by name, as the metadata codec keeps them) in `arena`.
    pub(crate) const fn over(
        arena: &'a A,
        sources: &'a [ResidentMetadataSource],
        weights_span: (u64, u64),
        constants_span: (u64, u64),
    ) -> Self {
        Self {
            arena,
            sources,
            weights_span,
            constants_span,
        }
    }

    /// **The bytes of the record `name` as its span stores them** (Gemma 4's program reads its records as they lie).
    ///
    /// # Errors
    /// A record the metadata does not name, one past its span, or the arena's refusal.
    pub(crate) fn record_bytes(&self, name: &str) -> R<Vec<u8>> {
        let source = source_named(self.sources, name)
            .ok_or_else(|| EngineError(format!("no resident tensor {name}")))?;
        let at = self.placed(source)?;
        let mut bytes = vec![
            0_u8;
            usize::try_from(source.destination_length).map_err(|_| EngineError(
                format!("{name}: a length past the address space")
            ))?
        ];
        self.arena
            .read_at(at, &mut bytes)
            .map_err(|refusal| EngineError(refusal.to_string()))?;
        Ok(bytes)
    }

    /// **A tensor group rank's piece of record `name`** ([`crate::stream::group::RankPiece::cut`]): only the runs the piece
    /// holds are read, at their offsets inside the record; its rows and planes are the record's GGUF dimensions.
    ///
    /// # Errors
    /// As [`Self::record_bytes`], or a record that is not whole rows, blocks or planes of the piece.
    pub(crate) fn record_piece(
        &self,
        name: &str,
        piece: &crate::stream::group::RankPiece,
    ) -> R<Vec<u8>> {
        let source = source_named(self.sources, name)
            .ok_or_else(|| EngineError(format!("no resident tensor {name}")))?;
        let at = self.placed(source)?;
        let length = usize::try_from(source.destination_length)
            .map_err(|_| EngineError(format!("{name}: a length past the address space")))?;
        let d = &source.source_dimensions;
        let dim = |i: usize| {
            d.get(i)
                .copied()
                .map_or(Ok(1), usize::try_from)
                .map_err(|_| EngineError(format!("{name}: a dimension past the address space")))
        };
        piece
            .cut((length, dim(1)?, dim(2)?), &|offset, into| {
                self.arena
                    .read_at(at + offset as u64, into)
                    .map_err(|refusal| EngineError(refusal.to_string()))
            })
            .map_err(|error| EngineError(format!("{name}: {}", error.0)))
    }

    /// **The vector `name`'s values as `f32` bytes**: an `F32` record as it lies, a `BF16` record (encoding 1, a
    /// release's) widened exactly.
    ///
    /// # Errors
    /// As [`Self::record_bytes`], or a record of another encoding.
    pub(crate) fn vector_f32_bytes(&self, name: &str) -> R<Vec<u8>> {
        let source = source_named(self.sources, name)
            .ok_or_else(|| EngineError(format!("no resident tensor {name}")))?;
        let bytes = self.record_bytes(name)?;
        match source.destination_encoding {
            0 => Ok(bytes),
            1 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|half| (u32::from(u16::from_le_bytes(*half)) << 16).to_le_bytes())
                .collect()),
            other => Err(EngineError(format!(
                "resident tensor {name} is encoding {other}, not an F32 or BF16 vector"
            ))),
        }
    }

    /// The record of `name`, held to destination encoding `encoding`.
    fn record(&self, name: &str, encoding: u32) -> R<&'a ResidentMetadataSource> {
        let source = source_named(self.sources, name)
            .ok_or_else(|| EngineError(format!("no resident tensor {name}")))?;
        if source.destination_encoding != encoding {
            return Err(EngineError(format!(
                "resident tensor {name} is destination encoding {}, not {encoding}",
                source.destination_encoding
            )));
        }
        Ok(source)
    }

    /// The absolute arena range of a record's destination bytes, inside its span.
    fn placed(&self, source: &ResidentMetadataSource) -> R<u64> {
        let (base, length) = match source.destination_span {
            WEIGHTS_SPAN_ORDINAL => self.weights_span,
            CONSTANTS_SPAN_ORDINAL => self.constants_span,
            other => {
                return Err(EngineError(format!(
                    "resident tensor {} lies in span {other}",
                    source.name
                )));
            }
        };
        source
            .destination_offset
            .checked_add(source.destination_length)
            .filter(|end| *end <= length)
            .ok_or_else(|| {
                EngineError(format!(
                    "resident tensor {} ends past its span's {length} bytes",
                    source.name
                ))
            })?;
        base.checked_add(source.destination_offset)
            .ok_or_else(|| EngineError(format!("resident tensor {} past u64", source.name)))
    }

    /// **The row-major bytes of an interleaved record**: [`interleaved_rows`] read from the arena.
    fn rows(
        &self,
        source: &ResidentMetadataSource,
        block: usize,
        source_step: usize,
        unrelay: fn(&[u8], &mut [u8]),
    ) -> R<Vec<u8>> {
        let at = self.placed(source)?;
        interleaved_rows(source, block, source_step, unrelay, &mut |offset, group| {
            self.arena
                .read_at(at + offset, group)
                .map_err(|refusal| EngineError(refusal.to_string()))
        })
    }
}

/// **The row-major bytes of an interleaved record**: `steps` steps of `source_step` bytes a real row, each un-relayed
/// from its `block`-byte resident step by `unrelay`, the record's groups of 32 rows read by `read` (an offset in the
/// record, the group's bytes): a load's arena, or a test's image of the record.
pub(crate) fn interleaved_rows(
    source: &ResidentMetadataSource,
    block: usize,
    source_step: usize,
    unrelay: fn(&[u8], &mut [u8]),
    read: &mut dyn FnMut(u64, &mut [u8]) -> R<()>,
) -> R<Vec<u8>> {
    let geometry = Geometry::of(source, block)?;
    let group_bytes = INTERLEAVE_ROWS * geometry.steps * block;
    let row_bytes = geometry.steps * source_step;
    let mut out = vec![0_u8; geometry.real_rows * row_bytes];
    let mut group = vec![0_u8; group_bytes];
    for (index, start) in (0..geometry.real_rows).step_by(INTERLEAVE_ROWS).enumerate() {
        read((index * group_bytes) as u64, &mut group)?;
        let rows = (geometry.real_rows - start).min(INTERLEAVE_ROWS);
        for row in 0..rows {
            let destination = &mut out[(start + row) * row_bytes..][..row_bytes];
            for (step, chunk) in destination.chunks_exact_mut(source_step).enumerate() {
                let resident = &group[(step * INTERLEAVE_ROWS + row) * block..][..block];
                unrelay(resident, chunk);
            }
        }
    }
    Ok(out)
}

/// The resident code of a `Q8_0` matrix kept as the file stores it.
pub(crate) const NANO_Q8_0: u32 = 9;

/// **How a record's bytes arrive in a load's weights writes**, as this source reads them back: an interleaved record
/// (group shift 5) in ADR-0016's groups of 32 rows, each step relayed as its encoding relays it (an MLX affine record
/// in its own groups of 128-column steps); a plane (codes 0, 1 and 2: `f32`, `bfloat16` and half precision) row-major
/// in its own elements; ggml's rows (codes 3 and 4, and the `Q8_0` of Nano's tower, 9) as they lie.
///
/// # Errors
/// A record of a layout this source does not read.
pub(crate) fn layout_of(source: &ResidentMetadataSource) -> R<crate::weight_fill::RowLayout> {
    use crate::weight_fill::{PlaneStorage, RowLayout, Unrelay};
    use tenta_core_types::encoding_code::{FP8_CHANNEL_RESIDENT, Q5_K_RESIDENT};
    let bad = |why: String| EngineError(format!("resident tensor {}: {why}", source.name));
    let encoding = source.destination_encoding;
    match source.destination_group_shift {
        0 => match encoding {
            0 => Ok(RowLayout::Plane(PlaneStorage::F32)),
            1 => Ok(RowLayout::Plane(PlaneStorage::Bf16)),
            2 => Ok(RowLayout::Plane(PlaneStorage::F16)),
            3 | 4 | NANO_Q8_0 => Ok(RowLayout::Rows),
            other => Err(bad(format!("encoding {other} row-major"))),
        },
        5 => {
            let real_rows = u64::from(
                source
                    .destination_rows
                    .checked_sub(source.destination_row_padding)
                    .ok_or_else(|| bad("more padding than rows".to_owned()))?,
            );
            let unrelay = match encoding {
                MLX_AFFINE_RESIDENT => {
                    return Ok(RowLayout::AffineGroups {
                        real_rows,
                        step_bytes: source.destination_block_bytes,
                    });
                }
                7 | 8 | Q5_K_RESIDENT | FP8_CHANNEL_RESIDENT => Unrelay::Same,
                5 => Unrelay::Nvfp4,
                6 => Unrelay::Q8,
                BF16_RESIDENT => Unrelay::Bf16,
                MXFP4_RESIDENT => Unrelay::Mxfp4,
                other => return Err(bad(format!("encoding {other} interleaved"))),
            };
            Ok(RowLayout::Interleaved {
                real_rows,
                stored_rows: u64::from(source.destination_rows),
                unrelay,
            })
        }
        other => Err(bad(format!("group shift {other}"))),
    }
}

/// The widths of a resident affine step of 128 columns: `H + 16 * bits` bytes with `H = 8 * (128 / group)`.
/// Several settings share a step size; the deployed ones (Jina v5 small, group 64) are tried first, so a size is
/// read as group 64, then 128, then 32.
pub(crate) fn affine_setting(step_bytes: usize) -> Option<(u32, u32)> {
    for group in [64_u32, 128, 32] {
        let header = 8 * (128 / group) as usize;
        for bits in [2_u32, 3, 4, 5, 6, 8] {
            if header + 16 * bits as usize == step_bytes {
                return Some((bits, group));
            }
        }
    }
    None
}

/// **One resident affine group of 32 interleaved rows laid back into its first `rows` rows**: `columns` codes a row,
/// and the scales and biases of its `group`-column groups, each step of 128 columns a header of `(scale, bias)` `f32`
/// pairs and the 16 chunks of 8 codes in half-split order (even chunks, then odd), `step_bytes` a step.
pub(crate) fn affine_group(
    block: &[u8],
    (rows, columns, step_bytes): (usize, usize, usize),
    (bits, group): (u32, u32),
    (codes, scales, biases): (&mut [u8], &mut [f32], &mut [f32]),
) {
    let steps = columns / 128;
    let groups_per_step = 128 / group as usize;
    let header = 8 * groups_per_step;
    let bits_usize = bits as usize;
    for row in 0..rows {
        for step in 0..steps {
            let resident = &block[(step * INTERLEAVE_ROWS + row) * step_bytes..][..step_bytes];
            for g in 0..groups_per_step {
                let at = g * 8;
                let slot = row * (columns / group as usize) + step * groups_per_step + g;
                scales[slot] = f32::from_le_bytes(resident[at..at + 4].try_into().expect("four"));
                biases[slot] =
                    f32::from_le_bytes(resident[at + 4..at + 8].try_into().expect("four"));
            }
            for stored in 0..16 {
                // chunk `c` covers columns 8c..8c+7; the stored order is the even chunks then the odd ones
                let chunk = if stored < 8 {
                    2 * stored
                } else {
                    2 * (stored - 8) + 1
                };
                let bytes = &resident[header + stored * bits_usize..][..bits_usize];
                let mut word = 0_u64;
                for (i, byte) in bytes.iter().enumerate() {
                    word |= u64::from(*byte) << (8 * i);
                }
                for i in 0..8 {
                    let code = (word >> (i * bits_usize)) & ((1 << bits) - 1);
                    codes[row * columns + step * 128 + chunk * 8 + i] = code as u8;
                }
            }
        }
    }
}

impl<A: NvidiaArena> ResidentWeights<'_, A> {
    /// **A resident affine record laid back into row-major codes, scales and biases** (ADR-0016's MLX affine
    /// amendment): rows interleaved in groups of 32, each row's steps of 128 columns a header of `(scale, bias)`
    /// `f32` pairs and the 16 chunks of 8 codes in half-split order (even chunks, then odd).
    fn affine_rows(&self, source: &ResidentMetadataSource) -> R<AffineWeight> {
        let bad = |why: &str| EngineError(format!("resident tensor {}: {why}", source.name));
        let step_bytes = source.destination_block_bytes as usize;
        let (bits, group) =
            affine_setting(step_bytes).ok_or_else(|| bad("a step of no affine setting"))?;
        let columns = source.destination_columns as usize;
        let rows = source.destination_rows as usize;
        let padding = source.destination_row_padding as usize;
        if source.destination_group_shift != 5 {
            return Err(bad("not interleaved by 32"));
        }
        if columns == 0 || !columns.is_multiple_of(128) {
            return Err(bad("columns are not whole steps of 128"));
        }
        if !rows.is_multiple_of(INTERLEAVE_ROWS) || padding > rows {
            return Err(bad("rows are not whole groups"));
        }
        let steps = columns / 128;
        let real_rows = rows - padding;
        if (rows as u64)
            .checked_mul(steps as u64)
            .and_then(|value| value.checked_mul(step_bytes as u64))
            != Some(source.destination_length)
        {
            return Err(bad("its length is not its rows of steps"));
        }
        let bits64 = u64::from(bits);
        // the codes tensor's dimensions are its packed `u32` words a row (columns * bits / 32) and its rows
        let words = (columns as u64) * bits64 / 32;
        if source.source_dimensions.as_slice() != [words, real_rows as u64]
            && source.source_dimensions.as_slice() != [columns as u64, real_rows as u64]
        {
            return Err(bad(&format!(
                "its dimensions {:?} are not its words or columns ({words}, {columns}) and real rows ({real_rows})",
                source.source_dimensions
            )));
        }
        let at = self.placed(source)?;
        let group_bytes = INTERLEAVE_ROWS * steps * step_bytes;
        let mut codes = vec![0_u8; real_rows * columns];
        let mut scales = vec![0_f32; real_rows * columns / group as usize];
        let mut biases = vec![0_f32; real_rows * columns / group as usize];
        let mut block = vec![0_u8; group_bytes];
        for (index, start) in (0..real_rows).step_by(INTERLEAVE_ROWS).enumerate() {
            self.arena
                .read_at(at + (index * group_bytes) as u64, &mut block)
                .map_err(|refusal| EngineError(refusal.to_string()))?;
            let real = (real_rows - start).min(INTERLEAVE_ROWS);
            let per_row = columns / group as usize;
            affine_group(
                &block,
                (real, columns, step_bytes),
                (bits, group),
                (
                    &mut codes[start * columns..(start + real) * columns],
                    &mut scales[start * per_row..(start + real) * per_row],
                    &mut biases[start * per_row..(start + real) * per_row],
                ),
            );
        }
        let narrow = |value: usize| u32::try_from(value).map_err(|_| bad("a width past 32 bits"));
        Ok(AffineWeight {
            codes,
            scales,
            biases,
            k: narrow(columns)?,
            n: narrow(real_rows)?,
            bits,
            group,
        })
    }
}

/// The checked geometry of one interleaved record.
struct Geometry {
    steps: usize,
    real_rows: usize,
}

impl Geometry {
    fn of(source: &ResidentMetadataSource, block: usize) -> R<Self> {
        let bad = |why: &str| EngineError(format!("resident tensor {}: {why}", source.name));
        let columns = source.destination_columns as usize;
        let rows = source.destination_rows as usize;
        let padding = source.destination_row_padding as usize;
        if source.destination_group_shift != 5 {
            return Err(bad("not interleaved by 32"));
        }
        if source.destination_block_bytes as usize != block {
            return Err(bad("a step of another width"));
        }
        if columns == 0 || !columns.is_multiple_of(BLOCK_ELEMENTS) {
            return Err(bad("columns are not whole steps"));
        }
        if !rows.is_multiple_of(INTERLEAVE_ROWS) || padding > rows {
            return Err(bad("rows are not whole groups"));
        }
        let steps = columns / BLOCK_ELEMENTS;
        let real_rows = rows - padding;
        // the resident FP8 step ends in an `f32` scale a stored row
        let tail = if source.destination_encoding
            == tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT
        {
            rows as u64 * 4
        } else {
            0
        };
        if (rows as u64)
            .checked_mul(steps as u64)
            .and_then(|value| value.checked_mul(block as u64))
            .and_then(|value| value.checked_add(tail))
            != Some(source.destination_length)
        {
            return Err(bad("its length is not its rows of steps"));
        }
        if source.source_dimensions.as_slice() != [columns as u64, real_rows as u64] {
            return Err(bad("its dimensions are not its columns and real rows"));
        }
        Ok(Self { steps, real_rows })
    }
}

/// **One resident MXFP4 step back to ggml's eight 17-byte blocks**, the inverse of
/// `relay_mxfp4_step`: block `b`'s scale is byte `b`; element `j` of block `b` is element
/// `j mod 16` of sixteen-element group `2b + j / 16`, whose element `e` sits at dword
/// `8 + 64 * (e / 8) + 4 * group`, byte `e mod 4`, low nibble for `e mod 8 < 4` and high nibble
/// otherwise; in the block, element `j < 16` is the low nibble of `qs[j]` and `j + 16` its high.
pub(crate) fn unrelay_mxfp4_step(resident: &[u8], blocks: &mut [u8]) {
    let code = |group: usize, element: usize| {
        let byte = resident[8 + 64 * (element / 8) + 4 * group + element % 4];
        if element % 8 < 4 {
            byte & 0x0f
        } else {
            byte >> 4
        }
    };
    for (block, out) in blocks
        .as_chunks_mut::<GGML_MXFP4_BLOCK_BYTES>()
        .0
        .iter_mut()
        .enumerate()
    {
        out[0] = resident[block];
        for (i, slot) in out[1..].iter_mut().enumerate() {
            *slot = code(2 * block, i) | (code(2 * block + 1, i) << 4);
        }
    }
}

/// **One resident NVFP4 step back to ggml's four 36-byte blocks**, the inverse of `relay_nvfp4_step`: sixteen-element
/// group `g` has its scale at byte `g` and element `e` at dword `16 + 64 * (e / 8) + 4 * g`, byte `e mod 4`, low
/// nibble for `e mod 8 < 4` and high otherwise; in block `g / 4` the group `g mod 4` has its scale at byte `g mod 4`
/// and its eight code bytes at `4 + 8 * (g mod 4)`, element `j < 8` in the low nibble of byte `j`, element `j + 8` in
/// the high.
pub(crate) fn unrelay_nvfp4_step(resident: &[u8], blocks: &mut [u8]) {
    let code = |group: usize, element: usize| {
        let byte = resident[16 + 64 * (element / 8) + 4 * group + element % 4];
        if element % 8 < 4 {
            byte & 0x0f
        } else {
            byte >> 4
        }
    };
    for (group, scale) in resident[..16].iter().enumerate() {
        let (block, sub) = (group / 4, group % 4);
        let out = &mut blocks[36 * block..36 * (block + 1)];
        out[sub] = *scale;
        for j in 0..8 {
            out[4 + 8 * sub + j] = code(group, j) | (code(group, j + 8) << 4);
        }
    }
}

/// **One resident Q8_0 step back to ggml's eight 34-byte blocks**: the eight `f16` scales are bytes 0 to 15 and block
/// `b`'s 32 codes bytes `16 + 32 b ..`, each biased by `0x80`.
pub(crate) fn unrelay_q8_step(resident: &[u8], blocks: &mut [u8]) {
    for block in 0..8 {
        let out = &mut blocks[34 * block..34 * (block + 1)];
        out[..2].copy_from_slice(&resident[2 * block..2 * block + 2]);
        for (i, slot) in out[2..].iter_mut().enumerate() {
            *slot = resident[16 + 32 * block + i] ^ 0x80;
        }
    }
}

/// **One resident BF16 step back to 256 row-major values**, the inverse of `relay_bf16_step`.
pub(crate) fn unrelay_bf16_step(resident: &[u8], values: &mut [u8]) {
    for (element, value) in values.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let at = bf16_resident_offset(element);
        value.copy_from_slice(&resident[at..at + 2]);
    }
}

impl<A: NvidiaArena> ResidentWeights<'_, A> {
    /// **A Whisper half-precision plane's record**, rows, columns and length, checked as its matrix is read.
    fn half_plane(&self, name: &str) -> R<(&ResidentMetadataSource, usize, usize, usize)> {
        let source = self.record(name, 2)?;
        let dims = &source.source_dimensions;
        let narrow = |value: u64| {
            usize::try_from(value)
                .map_err(|_| EngineError(format!("{name}: a width past the host's")))
        };
        let rows = narrow(
            *dims
                .last()
                .ok_or_else(|| EngineError(format!("{name}: no dimensions")))?,
        )?;
        let columns = dims[..dims.len() - 1]
            .iter()
            .try_fold(1_usize, |product, d| product.checked_mul(narrow(*d).ok()?))
            .ok_or_else(|| EngineError(format!("{name}: dimensions past the host's")))?;
        if source.destination_group_shift != 0 || source.destination_block_bytes != 2 {
            return Err(EngineError(format!(
                "resident tensor {name} is not a plain half-precision plane"
            )));
        }
        let length = usize::try_from(source.destination_length)
            .map_err(|_| EngineError(format!("resident tensor {name} past host memory")))?;
        if length
            != rows
                .checked_mul(columns)
                .and_then(|n| n.checked_mul(2))
                .unwrap_or(usize::MAX)
        {
            return Err(EngineError(format!(
                "resident tensor {name}: its length is not its rows of columns"
            )));
        }
        Ok((source, rows, columns, length))
    }
}

/// **The Whisper tensors of a sealed arena** (ADR-0016's Whisper amendment): a half-precision plane is code 2, row-major
/// as the GGML file stores it, `rows` its last dimension and `columns` the product of the others, at the offset of its
/// record; the F32 constants are code 0.
impl<A: NvidiaArena> crate::whisper::WhisperTensors for ResidentWeights<'_, A> {
    fn matrix_shape(&mut self, name: &str) -> R<(usize, usize)> {
        let (_, rows, columns, _) = self.half_plane(name)?;
        Ok((rows, columns))
    }

    fn matrix(&mut self, name: &str) -> R<crate::whisper::WhisperMatrix> {
        let (source, rows, columns, length) = self.half_plane(name)?;
        let at = self.placed(source)?;
        let mut bytes = vec![0_u8; length];
        self.arena
            .read_at(at, &mut bytes)
            .map_err(|refusal| EngineError(refusal.to_string()))?;
        Ok(crate::whisper::WhisperMatrix {
            rows,
            columns,
            bytes,
        })
    }

    fn vector(&mut self, name: &str) -> R<Vec<u8>> {
        WeightSource::f32s(self, name)
    }
}

/// How a vision tensor is stored in the arena (its destination encoding).
#[derive(Clone, Copy)]
enum VisionStorage {
    Bf16,
    F16,
    F32,
}

/// **The vision tower's tensors of a sealed arena** (ADR-0016's vision amendment): a matrix is code 1, `BF16` row-major as
/// the file stores it, `rows` its last dimension and `columns` the product of the others; the patch projection and the
/// position table are `F32` constants of the same shape; every vector is an `F32` constant. Version 2 of the profile also keeps a
/// matrix as `F16` row-major (code 2), which is also what the host makes of a raw `Q8_0` matrix of the file (the host widens it as
/// it writes it: `vision_widen_q8_to_f16`). Everything is widened exactly, by the bits.
impl<A: NvidiaArena> crate::vision::VisionTensors for ResidentWeights<'_, A> {
    fn matrix(&mut self, name: &str) -> R<crate::vision::VisionMatrix> {
        let source = source_named(self.sources, name)
            .ok_or_else(|| EngineError(format!("no resident tensor {name}")))?;
        let stored = match source.destination_encoding {
            1 => VisionStorage::Bf16,
            2 => VisionStorage::F16,
            0 => VisionStorage::F32,
            other => {
                return Err(EngineError(format!(
                    "resident tensor {name} is destination encoding {other}, not a plane or a constant"
                )));
            }
        };
        let dims = &source.source_dimensions;
        let narrow = |value: u64| {
            usize::try_from(value)
                .map_err(|_| EngineError(format!("{name}: a width past the host's")))
        };
        let rows = narrow(
            *dims
                .last()
                .ok_or_else(|| EngineError(format!("{name}: no dimensions")))?,
        )?;
        let columns = dims[..dims.len() - 1]
            .iter()
            .try_fold(1_usize, |product, d| product.checked_mul(narrow(*d).ok()?))
            .ok_or_else(|| EngineError(format!("{name}: dimensions past the host's")))?;
        let count = rows
            .checked_mul(columns)
            .ok_or_else(|| EngineError(format!("{name}: dimensions past the host's")))?;
        let length = match stored {
            VisionStorage::Bf16 | VisionStorage::F16 => count.checked_mul(2),
            VisionStorage::F32 => count.checked_mul(4),
        };
        if source.destination_group_shift != 0
            || usize::try_from(source.destination_length).ok() != length
        {
            return Err(EngineError(format!(
                "resident tensor {name}: its length is not its rows of columns"
            )));
        }
        let at = self.placed(source)?;
        let mut bytes = vec![0_u8; length.unwrap_or(0)];
        self.arena
            .read_at(at, &mut bytes)
            .map_err(|refusal| EngineError(refusal.to_string()))?;
        let values = match stored {
            VisionStorage::Bf16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                .collect(),
            VisionStorage::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| {
                    crate::emitter::kernels::attention::f16_bits_to_f32(u16::from_le_bytes(*c))
                })
                .collect(),
            VisionStorage::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        };
        Ok(crate::vision::VisionMatrix {
            rows,
            columns,
            values,
        })
    }

    fn vector(&mut self, name: &str) -> R<Vec<f32>> {
        let bytes = WeightSource::f32s(self, name)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }
}

impl<A: NvidiaArena> WeightSource for ResidentWeights<'_, A> {
    fn mxfp4(&mut self, name: &str) -> R<Mxfp4Weight> {
        let source = self.record(name, MXFP4_RESIDENT)?;
        let blocks = self.rows(
            source,
            MXFP4_STEP_BYTES,
            8 * GGML_MXFP4_BLOCK_BYTES,
            unrelay_mxfp4_step,
        )?;
        let (data, scale) = split_mxfp4(&blocks);
        let [k, n] = [0, 1].map(|axis| source.source_dimensions[axis]);
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| EngineError(format!("{name}: a width past 32 bits")))
        };
        Ok(Mxfp4Weight {
            data,
            scale,
            k: narrow(k)?,
            n: narrow(n)?,
        })
    }

    fn is_affine(&mut self, name: &str) -> R<bool> {
        let source = source_named(self.sources, name)
            .ok_or_else(|| EngineError(format!("no resident tensor {name}")))?;
        Ok(source.destination_encoding == MLX_AFFINE_RESIDENT)
    }

    fn affine_shape(&mut self, name: &str) -> R<(u32, u32, u32)> {
        let source = self.record(name, MLX_AFFINE_RESIDENT)?;
        let (_, group) =
            affine_setting(source.destination_block_bytes as usize).ok_or_else(|| {
                EngineError(format!(
                    "resident tensor {name}: a step of no affine setting"
                ))
            })?;
        let rows = source
            .destination_rows
            .checked_sub(source.destination_row_padding)
            .ok_or_else(|| EngineError(format!("resident tensor {name}: padding past its rows")))?;
        Ok((source.destination_columns, rows, group))
    }

    fn affine(&mut self, name: &str) -> R<AffineWeight> {
        let source = self.record(name, MLX_AFFINE_RESIDENT)?;
        self.affine_rows(source)
    }

    fn kind(&mut self, name: &str) -> R<WeightKind> {
        let source = source_named(self.sources, name)
            .ok_or_else(|| EngineError(format!("no resident tensor {name}")))?;
        Ok(match source.destination_encoding {
            5 => WeightKind::Nvfp4,
            6 => WeightKind::Q8,
            3 | 7 => WeightKind::Q4K,
            4 | 8 => WeightKind::Q6K,
            tenta_core_types::encoding_code::Q5_K_RESIDENT => WeightKind::Q5K,
            tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT => WeightKind::Fp8,
            BF16_RESIDENT => WeightKind::Bf16,
            _ => WeightKind::Mxfp4,
        })
    }

    fn nvfp4_scale2(&mut self, name: &str) -> R<f32> {
        self.record(name, 5)?;
        let scale_name = name.replace(".weight", ".scale");
        let scale2 = match source_named(self.sources, &scale_name) {
            Some(_) => {
                let bytes = self.f32s(&scale_name)?;
                match bytes.as_slice() {
                    [a, b, c, d] => f32::from_le_bytes([*a, *b, *c, *d]),
                    _ => return Err(EngineError(format!("{scale_name} is not one value"))),
                }
            }
            None => 1.0,
        };
        Ok(scale2)
    }

    fn nvfp4(&mut self, name: &str) -> R<Nvfp4Weight> {
        let source = self.record(name, 5)?;
        let blocks = self.rows(source, 144, 144, unrelay_nvfp4_step)?;
        let (data, scale) = split_nvfp4(&blocks);
        let [k, n] = [0, 1].map(|axis| source.source_dimensions[axis]);
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| EngineError(format!("{name}: a width past 32 bits")))
        };
        // the tensor scale is a constant record named like the matrix with `.scale` for `.weight`; a matrix with
        // none is unscaled
        let scale2 = self.nvfp4_scale2(name)?;
        Ok(Nvfp4Weight {
            data,
            scale,
            scale2,
            k: narrow(k)?,
            n: narrow(n)?,
        })
    }

    fn dims(&mut self, name: &str) -> R<(u32, u32)> {
        let source = source_named(self.sources, name)
            .ok_or_else(|| EngineError(format!("no resident tensor {name}")))?;
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| EngineError(format!("{name}: a width past 32 bits")))
        };
        match source.source_dimensions.as_slice() {
            [k] => Ok((narrow(*k)?, 1)),
            [k, n] => Ok((narrow(*k)?, narrow(*n)?)),
            other => Err(EngineError(format!(
                "resident tensor {name} has dimensions {other:?}, not a matrix's"
            ))),
        }
    }

    fn kquant(&mut self, name: &str) -> R<KQuantWeight> {
        let source = source_named(self.sources, name)
            .ok_or_else(|| EngineError(format!("no resident tensor {name}")))?;
        // the embedding and the head are stored as ggml's rows (codes 3 and 4): their bytes as they lie
        if matches!(source.destination_encoding, 3 | 4) {
            let [k, n] = [0, 1].map(|axis| source.source_dimensions[axis]);
            if source.destination_group_shift != 0 {
                return Err(EngineError(format!(
                    "resident tensor {name} is interleaved"
                )));
            }
            let at = self.placed(source)?;
            let length = usize::try_from(source.destination_length)
                .map_err(|_| EngineError(format!("resident tensor {name} past host memory")))?;
            let mut raw = vec![0_u8; length];
            self.arena
                .read_at(at, &mut raw)
                .map_err(|refusal| EngineError(refusal.to_string()))?;
            let narrow = |value: u64| {
                u32::try_from(value)
                    .map_err(|_| EngineError(format!("{name}: a width past 32 bits")))
            };
            return Ok(KQuantWeight {
                raw,
                k: narrow(k)?,
                n: narrow(n)?,
            });
        }
        type Unrelay = fn(&[u8], &mut [u8]);
        let (code, block, unrelay): (u32, usize, Unrelay) = match source.destination_encoding {
            7 => (7, 144, |resident, out| out.copy_from_slice(resident)),
            8 => (8, 210, |resident, out| out.copy_from_slice(resident)),
            tenta_core_types::encoding_code::Q5_K_RESIDENT => (
                tenta_core_types::encoding_code::Q5_K_RESIDENT,
                176,
                |resident, out| out.copy_from_slice(resident),
            ),
            other => {
                return Err(EngineError(format!(
                    "resident tensor {name} is destination encoding {other}, not a K-quant"
                )));
            }
        };
        let source = self.record(name, code)?;
        let raw = self.rows(source, block, block, unrelay)?;
        let [k, n] = [0, 1].map(|axis| source.source_dimensions[axis]);
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| EngineError(format!("{name}: a width past 32 bits")))
        };
        Ok(KQuantWeight {
            raw,
            k: narrow(k)?,
            n: narrow(n)?,
        })
    }

    fn q8(&mut self, name: &str) -> R<Q8Weight> {
        let source = self.record(name, 6)?;
        let blocks = self.rows(source, 272, 8 * 34, unrelay_q8_step)?;
        let (codes, scales) = split_q8_0(&blocks);
        let [k, n] = [0, 1].map(|axis| source.source_dimensions[axis]);
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| EngineError(format!("{name}: a width past 32 bits")))
        };
        Ok(Q8Weight {
            codes,
            scales,
            k: narrow(k)?,
            n: narrow(n)?,
        })
    }

    fn fp8(&mut self, name: &str) -> R<Fp8Weight> {
        let source = self.record(name, tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT)?;
        let step = tenta_execution_artifact::FP8_CHANNEL_STEP_BYTES;
        let codes = self.rows(source, step, step, |resident, out| {
            out.copy_from_slice(resident)
        })?;
        let geometry = Geometry::of(source, step)?;
        // the row scales follow the stored rows' steps, one `f32` a stored row
        let stored_rows = source.destination_rows as usize;
        let tail_at = self.placed(source)? + (stored_rows * geometry.steps * step) as u64;
        let mut tail = vec![0_u8; geometry.real_rows * 4];
        self.arena
            .read_at(tail_at, &mut tail)
            .map_err(|refusal| EngineError(refusal.to_string()))?;
        let scales = tail
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| EngineError(format!("{name}: a width past 32 bits")))
        };
        let [k, n] = [0, 1].map(|axis| source.source_dimensions[axis]);
        Ok(Fp8Weight {
            codes,
            scales,
            k: narrow(k)?,
            n: narrow(n)?,
        })
    }

    fn bf16_matrix(&mut self, name: &str) -> R<Bf16Weight> {
        let bytes = self.bf16(name)?;
        let source = self.record(name, BF16_RESIDENT)?;
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| EngineError(format!("{name}: a width past 32 bits")))
        };
        let [k, n] = [0, 1].map(|axis| source.source_dimensions[axis]);
        Ok(Bf16Weight {
            bytes,
            k: narrow(k)?,
            n: narrow(n)?,
        })
    }

    fn bf16(&mut self, name: &str) -> R<Vec<u8>> {
        let source = self.record(name, BF16_RESIDENT)?;
        self.rows(source, BF16_STEP_BYTES, BF16_STEP_BYTES, unrelay_bf16_step)
    }

    fn f32s(&mut self, name: &str) -> R<Vec<u8>> {
        let source = self.record(name, 0)?;
        if source.destination_group_shift != 0 {
            return Err(EngineError(format!(
                "resident tensor {name} is interleaved"
            )));
        }
        let at = self.placed(source)?;
        let length = usize::try_from(source.destination_length)
            .map_err(|_| EngineError(format!("resident tensor {name} past host memory")))?;
        let mut bytes = vec![0_u8; length];
        self.arena
            .read_at(at, &mut bytes)
            .map_err(|refusal| EngineError(refusal.to_string()))?;
        Ok(bytes)
    }

    fn scalar(&mut self, name: &str) -> R<Option<f32>> {
        if source_named(self.sources, name).is_none() {
            return Ok(None);
        }
        // a record of the name is an `f32` record of one value, or refused by name
        let bytes = self.f32s(name)?;
        crate::engine::one_f32(name, &bytes).map(Some)
    }
}

#[cfg(test)]
#[path = "resident_weights_tests.rs"]
pub(crate) mod tests;
