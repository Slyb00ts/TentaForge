// =============================================================================
// File: weight_fill.rs
// Description: An engine's weights filled where they lie: each tensor a destination on the card (a buffer's range and
//              the transform its product reads), each arriving run of whole units transformed and written at its own
//              place, so no host copy of a whole tensor or of the model is ever made.
// Example: fill.place("blk.0.attn_q.weight", at, units)?;
// =============================================================================

//! **EngineCut, then fill.** An engine cut at a load's first weights write allocates every weight it will hold, not yet
//! written, and names each tensor's [`Destination`] in a [`WeightFill`]: a range of one of its buffers (several tensors
//! joined into one product share a buffer, each at its own offset) and the [`UnitTransform`] its kernels read. The
//! load's writes arrive in whole units of each tensor (`plugin::placing`); [`WeightFill::place`] transforms a run of
//! them and writes the result at the run's own offset in the destination. Every transform here keeps a row's bytes in
//! the row's place (a 16-row tile of a tile-major repack is the bytes of its sixteen rows), so a run of whole units is
//! transformed alone and lands where the whole tensor's transform puts it, bit for bit.
//!
//! A source read whole (a GGUF file, a test's tensors) fills the same destinations, each tensor as one run.

use crate::driver::DeviceBuffer;
use crate::emitter::kernels::{
    bf16_gemm, f16_gemm, gemma4_head, kquant_gemm, mxfp4_gemm, mxfp4_gemm_s8, pair_product,
    q4_0_gemm, q4k_token_gemm, q8_gemm,
};
use crate::encoder_kquant;
use crate::engine::{EngineError, WeightSource};
use crate::loader::{split_mxfp4, split_nvfp4, split_q8_0};
use crate::plugin::resident_weights::{
    unrelay_bf16_step, unrelay_mxfp4_step, unrelay_nvfp4_step, unrelay_q8_step,
};

type R<T> = Result<T, EngineError>;
/// A transform's codes, scales and biases (the last two where they go apart).
type Outputs<'a> = (Cow<'a, [u8]>, Option<Vec<u8>>, Option<Vec<u8>>);
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

/// **How a resident step is laid back to the source's step** (ADR-0016's relays, undone by `plugin::resident_weights`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unrelay {
    /// The step as it lies (K-quants, FP8 codes).
    Same,
    Mxfp4,
    Nvfp4,
    Q8,
    Bf16,
}

impl Unrelay {
    fn apply(self, resident: &[u8], out: &mut [u8]) {
        match self {
            Self::Same => out.copy_from_slice(resident),
            Self::Mxfp4 => unrelay_mxfp4_step(resident, out),
            Self::Nvfp4 => unrelay_nvfp4_step(resident, out),
            Self::Q8 => unrelay_q8_step(resident, out),
            Self::Bf16 => unrelay_bf16_step(resident, out),
        }
    }
}

/// **How a tensor's rows lie as they arrive.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowLayout {
    /// One row after another, in the source's own blocks.
    Rows,
    /// ADR-0016's interleave: groups of 32 stored rows, each 256-element step of every row of a group together
    /// (`step * 32 * block + row * block`), each step relayed, padded past the matrix's `real_rows` to its
    /// `stored_rows` (the producer pads to 128 rows, 256 for some encodings: whole groups of padding can follow the
    /// last real row).
    Interleaved {
        real_rows: u64,
        stored_rows: u64,
        unrelay: Unrelay,
    },
    /// A plane's rows of elements stored as `PlaneStorage` names (a record of destination encoding 2, 1 or 0), which a
    /// half-precision or `f32` form widens as they arrive; under [`RowLayout::Rows`] such a form's rows arrive in its own
    /// precision.
    Plane(PlaneStorage),
    /// ADR-0016's MLX affine interleave: groups of 32 stored rows of `step_bytes`-byte steps of 128 columns, each a
    /// header of `(scale, bias)` pairs and its codes (`plugin::resident_weights::affine_group`), the last group padded
    /// past the matrix's `real_rows`.
    AffineGroups { real_rows: u64, step_bytes: u32 },
}

/// **How a plane's elements arrive**: a record's half-precision, `bfloat16` or `f32` values, row-major.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlaneStorage {
    F16,
    Bf16,
    F32,
}

impl PlaneStorage {
    /// The bytes of one element.
    const fn bytes(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }

    /// The elements widened to `f32`, as the resident source widens a tower's plane.
    fn widened(self, bytes: &[u8]) -> Vec<f32> {
        match self {
            Self::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| {
                    crate::emitter::kernels::attention::f16_bits_to_f32(u16::from_le_bytes(*c))
                })
                .collect(),
            Self::Bf16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                .collect(),
            Self::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        }
    }

    /// The elements as half precision: as they came where they are half precision, else widened and rounded to
    /// nearest-even; a value a half cannot hold, or one that is not finite, refused.
    fn to_half(self, bytes: &[u8]) -> R<Cow<'_, [u8]>> {
        if self == Self::F16 {
            finite_halves(bytes)?;
            return Ok(Cow::Borrowed(bytes));
        }
        half_of(&self.widened(bytes)).map(Cow::Owned)
    }
}

/// **Every half of `bytes` finite**: a weight that is an infinity or not a number is refused, as a half rounded from
/// `f32` refuses one.
fn finite_halves(bytes: &[u8]) -> R<()> {
    if bytes
        .as_chunks::<2>()
        .0
        .iter()
        .any(|half| u16::from_le_bytes(*half) & 0x7c00 == 0x7c00)
    {
        return Err(EngineError(
            "a half-precision weight that is not finite".to_owned(),
        ));
    }
    Ok(())
}

/// **`Q8_0` blocks split into their codes and their scales' own `f16` bytes**, as the file stores them.
fn split_q8_0_halves(blocks: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (mut codes, mut scales) = (
        Vec::with_capacity(blocks.len() / 34 * 32),
        Vec::with_capacity(blocks.len() / 34 * 2),
    );
    for block in blocks.as_chunks::<34>().0 {
        scales.extend_from_slice(&block[..2]);
        codes.extend_from_slice(&block[2..]);
    }
    (codes, scales)
}

/// **`f32` scales (little-endian bytes) narrowed back to the `f16` they were widened from**: a value no `f16` holds
/// exactly refused (a `Q8_0` scale read whole was the file's `f16`, widened by the source).
fn narrowed_halves(scales: &[u8]) -> R<Vec<u8>> {
    let mut half = Vec::with_capacity(scales.len() / 2);
    for word in scales.as_chunks::<4>().0 {
        let value = f32::from_le_bytes(*word);
        let wide = value.to_bits();
        // a half's infinity or NaN widens to the same sign, an all-ones exponent and its payload thirteen bits up
        let narrowed = if value.is_finite() {
            crate::vision::f16_bits(value)
        } else {
            Some((((wide >> 16) & 0x8000) | 0x7c00 | ((wide & 0x007f_ffff) >> 13)) as u16)
        };
        let bits = narrowed
            .filter(|bits| {
                crate::emitter::kernels::attention::f16_bits_to_f32(*bits).to_bits()
                    == value.to_bits()
            })
            .ok_or_else(|| EngineError(format!("a Q8_0 scale {value:e} that no f16 holds")))?;
        half.extend_from_slice(&bits.to_le_bytes());
    }
    Ok(half)
}

/// `values` rounded to nearest-even half precision, a value a half cannot hold refused.
fn half_of(values: &[f32]) -> R<Vec<u8>> {
    let mut half = Vec::with_capacity(values.len() * 2);
    for value in values {
        let bits = crate::vision::f16_bits(*value)
            .ok_or_else(|| EngineError("a weight that half precision cannot hold".to_owned()))?;
        half.extend_from_slice(&bits.to_le_bytes());
    }
    Ok(half)
}

/// **`count` half-precision rows of `columns`, padded with zeros to `k` and repacked tile-major** (a last tile of
/// fewer rows padded): what a run of a matrix's rows gives, and the whole matrix's first tiles.
fn half_tiles(half: &[u8], count: usize, columns: usize, k: usize) -> Vec<u8> {
    if columns == k {
        return f16_gemm::f16_tile_major_repack(half, count, k);
    }
    let mut wide = vec![0_u8; count * k * 2];
    for (row, out) in half
        .chunks_exact(columns * 2)
        .zip(wide.chunks_exact_mut(k * 2))
    {
        out[..columns * 2].copy_from_slice(row);
    }
    f16_gemm::f16_tile_major_repack(&wide, count, k)
}

/// **The first row and the row count of a run of `length` bytes at `at`** of `row`-byte rows, in whole units of
/// `unit` rows but for the matrix's last rows (`rows` of them).
fn whole_rows(at: u64, length: usize, row: usize, unit: u64, rows: u64) -> R<(u64, usize)> {
    let row64 = row as u64;
    if row == 0 || !at.is_multiple_of(row64) || !length.is_multiple_of(row) {
        return Err(EngineError(format!(
            "a run of {length} bytes at {at} is not whole rows of {row} bytes"
        )));
    }
    let (first, count) = (at / row64, (length / row) as u64);
    if !first.is_multiple_of(unit)
        || first + count > rows
        || (!count.is_multiple_of(unit) && first + count != rows)
    {
        return Err(EngineError(format!(
            "rows {first} to {} of {rows} are not whole units of {unit} rows",
            first + count
        )));
    }
    Ok((first, count as usize))
}

/// **What a tensor's kernels read of its rows** (each row a whole number of 256-element steps of the source's blocks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WeightForm {
    /// The bytes as they arrive (a norm's values); rows only.
    Copy,
    /// The rows as they are, `step` bytes a 256-element step (an embedding table's ggml rows, BF16 rows).
    Plain { step: u32, k: u32 },
    /// **`BF16` rows tile-major** (`bf16_gemm::bf16_tile_major_repack`), the layout every BF16 product reads
    /// (`bf16_gemm_sliced*`, `bf16_gemm_tiled*`, `bf16_gemm_split`; a word table and a head stay [`Self::Plain`]): a run
    /// is whole 16-row tiles, a last run short of a tile padded with zero rows.
    Bf16Tiles { k: u32 },
    /// `Q4_K` rows repacked tile-major (`kquant_gemm::repack_q4k`).
    Q4kTiles { k: u32 },
    /// **`Q4_K` rows whose every super-block is one affine run of 256, repacked into the runs the per-token `INT8`
    /// product reads** (`q4k_token_gemm::repack_q4k_runs`, Muse Glimmer's matrices): 136 bytes a row a run where the row
    /// arrived in 144, so a tensor's rows land at `136 k / 256` bytes a row; a super-block that is not one run refused by
    /// row and block.
    Q4kRuns { k: u32 },
    /// `Q5_K` rows repacked tile-major (`kquant_gemm::repack_q5k`).
    Q5kTiles { k: u32 },
    /// `Q6_K` rows repacked tile-major (`kquant_gemm::repack_q6k`).
    Q6kTiles { k: u32 },
    /// MXFP4 blocks split, the codes tile-major (`mxfp4_gemm::tile_major_repack`), the scales as rows.
    Mxfp4Tiles { k: u32 },
    /// MXFP4 blocks split and repacked for the `s8` product (`mxfp4_gemm_s8::repack_weights`), codes and scales.
    Mxfp4S8 { k: u32 },
    /// NVFP4 blocks split, the codes tile-major (`mxfp4_gemm::tile_major_repack`), the scales as rows.
    Nvfp4Tiles { k: u32 },
    /// `Q8_0` blocks split, the codes tile-major (`q8_gemm::q8_tile_major_repack`), the scales as `f32` rows.
    Q8Tiles { k: u32 },
    /// `Q8_0` blocks split, the codes tile-major (`q8_gemm::q8_tile_major_repack`), the scales as the file's `f16` rows,
    /// the same row-major layout as [`Self::Q8Tiles`]' at half the width (the Stream engine's products, whose kernels
    /// widen each scale exactly: `q8_gemm`'s `_f16_scales` builders).
    Q8HalfTiles { k: u32 },
    /// `Q8_0` blocks split, the codes as rows, the scales as `f32` rows (an embedding table).
    Q8Rows { k: u32 },
    /// FP8 codes tile-major (`q8_gemm::q8_tile_major_repack`); the row scales, one `f32` a row, arrive after the
    /// stored rows.
    Fp8Tiles { k: u32 },
    /// **The load-time `Q8_0` copy of `BF16` rows** (plan role 26 `weight-copy`, ADR-0050 amendment of 2026-12-12):
    /// each arriving `BF16` row's blocks of 32 made ggml's `block_q8_0` by `tenta_quant::encode_q8_0_block`, then laid
    /// as [`Self::Q8HalfTiles`]' are (the codes tile-major, the scales the blocks' `f16` rows); a value that is not
    /// finite refused.
    Q8CopyTiles { k: u32 },
    /// A `Q4_K` (`bits` 4), `Q5_K` (5) or `Q6_K` (6) matrix unpacked to the encoder's affine form
    /// (`encoder_kquant`): codes tile-major (`tiles`, a product's) or as rows (an embedding table's), an `f32` scale and
    /// bias a 32-element block. A `Q6_K` matrix is two such halves, `second` the odd one.
    EncoderKquant {
        k: u32,
        bits: u8,
        second: bool,
        tiles: bool,
    },
    /// An MLX affine matrix in the encoder's affine form: codes tile-major (`tiles`) or as rows, its groups' scales and
    /// biases repeated a 32-element block.
    Affine { k: u32, tiles: bool },
    /// **An MLX affine matrix as the release packs it** (Gemma 4's products, `gemma4_affine`): each row's codes of
    /// `bits` (4 or 8) in the release's `u32` words in column order, element `j` at bit `bits * j` of the row; and one
    /// word a 64-column group, its `bfloat16` scale then its `bfloat16` bias (the release's own values, which the
    /// producer widened to `f32` exactly and the fill narrows back, refusing any it cannot).
    AffinePacked { k: u32, bits: u32 },
    /// A half-precision matrix of `rows` rows of `columns`, padded with zeros to `padded_rows` rows of `k`, repacked
    /// tile-major (`f16_gemm::f16_tile_major_repack`); from a half-precision matrix (Whisper's products) or an `f32` one
    /// rounded to nearest-even half, a value a half cannot hold refused (the vision and audio towers); a half that is not
    /// finite refused.
    F16Tiles {
        rows: u32,
        padded_rows: u32,
        k: u32,
        columns: u32,
    },
    /// An `f32` matrix of `rows` rows of `columns`, kept as its values (the towers' tables and the post-norm encoder's
    /// products), its shape held to the plan.
    F32Rows { rows: u32, columns: u32 },
    /// `Q4_0` rows split row-major into their nibbles (`k / 2` bytes a row) and their `f16` scales (`k / 16`), as
    /// `q4_0_gemm::q4_0_split` gives them; Gemma 4's products.
    Q4_0Rows { k: u32 },
    /// `Q6_K` rows interleaved by groups of 32 rows (`gemma4_head::q6_k_interleave`), a block whose `d` is not finite
    /// refused; Gemma 4's word table.
    Q6kInterleave { k: u32 },
}

impl WeightForm {
    /// The bytes of one 256-element step of a source row; `None` for a copy.
    const fn step_bytes(self) -> Option<u64> {
        match self {
            Self::Copy => None,
            Self::Plain { step, .. } => Some(step as u64),
            Self::Bf16Tiles { .. } => Some(512),
            Self::Q8CopyTiles { .. } => Some(512),
            Self::Q4kTiles { .. }
            | Self::Q4kRuns { .. }
            | Self::Nvfp4Tiles { .. }
            | Self::Q4_0Rows { .. } => Some(144),
            Self::Q5kTiles { .. } => Some(176),
            Self::Q6kTiles { .. } | Self::Q6kInterleave { .. } => Some(210),
            Self::Mxfp4Tiles { .. } | Self::Mxfp4S8 { .. } => Some(136),
            Self::Q8Tiles { .. } | Self::Q8HalfTiles { .. } | Self::Q8Rows { .. } => Some(272),
            Self::Fp8Tiles { .. } => Some(256),
            Self::EncoderKquant { bits: 4, .. } => Some(144),
            Self::EncoderKquant { bits: 5, .. } => Some(176),
            Self::EncoderKquant { .. } => Some(210),
            Self::Affine { .. }
            | Self::AffinePacked { .. }
            | Self::F16Tiles { .. }
            | Self::F32Rows { .. } => None,
        }
    }

    const fn k(self) -> u32 {
        match self {
            Self::Copy => 0,
            Self::Plain { k, .. }
            | Self::Bf16Tiles { k }
            | Self::Q4kTiles { k }
            | Self::Q4kRuns { k }
            | Self::Q5kTiles { k }
            | Self::Q6kTiles { k }
            | Self::Mxfp4Tiles { k }
            | Self::Mxfp4S8 { k }
            | Self::Nvfp4Tiles { k }
            | Self::Q8Tiles { k }
            | Self::Q8HalfTiles { k }
            | Self::Q8Rows { k }
            | Self::Fp8Tiles { k }
            | Self::Q8CopyTiles { k }
            | Self::EncoderKquant { k, .. }
            | Self::Affine { k, .. }
            | Self::AffinePacked { k, .. }
            | Self::F16Tiles { k, .. }
            | Self::Q4_0Rows { k }
            | Self::Q6kInterleave { k } => k,
            Self::F32Rows { columns, .. } => columns,
        }
    }

    /// Whether a run must be whole 16-row tiles (every repack; plain rows and `Q8_0` rows are any whole rows).
    const fn tiled(self) -> bool {
        !matches!(
            self,
            Self::Copy
                | Self::Plain { .. }
                | Self::Q8Rows { .. }
                | Self::Q4_0Rows { .. }
                | Self::F32Rows { .. }
                | Self::EncoderKquant { tiles: false, .. }
                | Self::Affine { tiles: false, .. }
                | Self::AffinePacked { .. }
        )
    }

    /// The bytes a row gives its codes and its scales, where they go apart; `None` where the row is one output.
    fn split_row_bytes(self) -> Option<(u64, u64)> {
        let k = u64::from(self.k());
        match self {
            Self::Mxfp4Tiles { .. } | Self::Mxfp4S8 { .. } => Some((k / 2, k / 32)),
            Self::Nvfp4Tiles { .. } | Self::Q4_0Rows { .. } => Some((k / 2, k / 16)),
            Self::Q8Tiles { .. } | Self::Q8Rows { .. } => Some((k, k / 32 * 4)),
            Self::Q8HalfTiles { .. } | Self::Q8CopyTiles { .. } => Some((k, k / 32 * 2)),
            Self::Fp8Tiles { .. } => Some((k, 4)),
            Self::EncoderKquant { .. } | Self::Affine { .. } => Some((k, k / 32 * 4)),
            Self::AffinePacked { bits, .. } => Some((k * u64::from(bits) / 8, k / 64 * 4)),
            _ => None,
        }
    }

    /// **The bytes a row lands in where they are not the bytes it arrived in and no scales go apart**: a one-run
    /// repack's 136 a run ([`Self::Q4kRuns`]); `None` where a row lands at its arriving size.
    const fn landed_row_bytes(self) -> Option<u64> {
        match self {
            Self::Q4kRuns { k } => {
                Some(k as u64 / 256 * (q4k_token_gemm::RUN_TILE_BYTES as u64 / 16))
            }
            _ => None,
        }
    }

    /// **`rows`, `count` whole source rows, in the form the kernels read**: the codes, and the scales where they go
    /// apart.
    ///
    /// # Errors
    /// A copied row with a value that is not finite.
    fn of_rows(self, rows: Cow<'_, [u8]>, count: usize) -> R<Outputs<'_>> {
        let k = self.k() as usize;
        let f32_bytes =
            |values: Vec<f32>| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let tiles = |codes: &[u8]| Cow::Owned(q8_gemm::q8_tile_major_repack(codes, count, k));
        Ok(match self {
            Self::Bf16Tiles { .. } => (
                Cow::Owned(bf16_gemm::bf16_tile_major_repack(&rows, count, k)),
                None,
                None,
            ),
            Self::Q4kTiles { .. } => (
                Cow::Owned(kquant_gemm::repack_q4k(&rows, count, k)),
                None,
                None,
            ),
            Self::Q4kRuns { .. } => (
                Cow::Owned(q4k_token_gemm::repack_q4k_runs(&rows, count, k).map_err(
                    |refusal| {
                        EngineError(format!(
                            "a Q4_K plane of no one-run super-blocks: {refusal:?}"
                        ))
                    },
                )?),
                None,
                None,
            ),
            Self::Q5kTiles { .. } => (
                Cow::Owned(kquant_gemm::repack_q5k(&rows, count, k)),
                None,
                None,
            ),
            Self::Q6kTiles { .. } => (
                Cow::Owned(kquant_gemm::repack_q6k(&rows, count, k)),
                None,
                None,
            ),
            Self::Mxfp4Tiles { .. } => {
                let (data, scale) = split_mxfp4(&rows);
                (
                    Cow::Owned(mxfp4_gemm::tile_major_repack(&data, count, k)),
                    Some(scale),
                    None,
                )
            }
            Self::Mxfp4S8 { .. } => {
                let (data, scale) = split_mxfp4(&rows);
                let (data, scale) = mxfp4_gemm_s8::repack_weights(&data, &scale, count, k);
                (Cow::Owned(data), Some(scale), None)
            }
            Self::Nvfp4Tiles { .. } => {
                let (data, scale) = split_nvfp4(&rows);
                (
                    Cow::Owned(mxfp4_gemm::tile_major_repack(&data, count, k)),
                    Some(mxfp4_gemm::nvfp4_scale_tile_major_repack(&scale, count, k)),
                    None,
                )
            }
            Self::Q8Tiles { .. } => {
                let (codes, scales) = split_q8_0(&rows);
                (tiles(&codes), Some(f32_bytes(scales)), None)
            }
            Self::Q8HalfTiles { .. } => {
                let (codes, scales) = split_q8_0_halves(&rows);
                (tiles(&codes), Some(scales), None)
            }
            Self::Q8Rows { .. } => {
                let (codes, scales) = split_q8_0(&rows);
                (Cow::Owned(codes), Some(f32_bytes(scales)), None)
            }
            // an FP8 form's rows give no scales: its row scales arrive in its tail
            Self::Fp8Tiles { .. } => (tiles(&rows), None, None),
            Self::Q8CopyTiles { .. } => {
                let (codes, scales) = split_q8_0_halves(&q8_copy_rows(&rows, count, k)?);
                (tiles(&codes), Some(scales), None)
            }
            Self::EncoderKquant {
                bits,
                second,
                tiles: tiled,
                ..
            } => {
                let unpacked = if bits == 6 {
                    encoder_kquant::unpack_q6k_half(&rows, count, k, second)
                } else {
                    encoder_kquant::unpack_q4_q5(&rows, count, k, bits == 5)
                };
                (
                    if tiled {
                        tiles(&unpacked.codes)
                    } else {
                        Cow::Owned(unpacked.codes)
                    },
                    Some(f32_bytes(unpacked.scales)),
                    Some(f32_bytes(unpacked.biases)),
                )
            }
            Self::Q4_0Rows { .. } => {
                let (nibbles, scales) = q4_0_gemm::q4_0_split(&rows, count, k)
                    .expect("whole Q4_0 rows of whole 256-column steps");
                (Cow::Owned(nibbles), Some(scales), None)
            }
            // a copy and plain rows are the rows themselves; the plane, affine and word-table forms never come here:
            // `of_units` gives their runs their own roads and `place_whole` its own arms
            Self::Copy
            | Self::Plain { .. }
            | Self::Affine { .. }
            | Self::AffinePacked { .. }
            | Self::F16Tiles { .. }
            | Self::F32Rows { .. }
            | Self::Q6kInterleave { .. } => (rows, None, None),
        })
    }
}

/// **`count` `BF16` rows of `k` values as their load-time `Q8_0` copy** (plan role 26 `weight-copy`): every block of
/// 32 values of a row ggml's `block_q8_0` by the one encoder, `tenta_quant::encode_q8_0_block`, the rows' blocks in
/// order. The rows are cut among the host's threads (a block is a function of itself alone, so the cut moves no bit):
/// a 31B release's attention and head are 9.9 billion values.
///
/// # Errors
/// Rows that are not `count` rows of `k` values (`k` a multiple of 32), or a value that is not finite.
pub(crate) fn q8_copy_rows(rows: &[u8], count: usize, k: usize) -> R<Vec<u8>> {
    use tenta_quant::{Q8_0_BLOCK_BYTES, Q8_0_ELEMENTS};
    if k == 0 || !k.is_multiple_of(Q8_0_ELEMENTS) || rows.len() != count * k * 2 {
        return Err(EngineError(format!(
            "{} bytes are not {count} BF16 rows of {k}",
            rows.len()
        )));
    }
    let row_blocks = k / Q8_0_ELEMENTS * Q8_0_BLOCK_BYTES;
    let mut blocks = vec![0_u8; count * row_blocks];
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let per = count.div_ceil(threads).max(1);
    let finite = std::thread::scope(|scope| {
        let parts: Vec<_> = rows
            .chunks(per * k * 2)
            .zip(blocks.chunks_mut(per * row_blocks))
            .map(|(rows, blocks)| {
                scope.spawn(move || {
                    let mut values = [0_f32; Q8_0_ELEMENTS];
                    for (group, out) in rows
                        .as_chunks::<{ Q8_0_ELEMENTS * 2 }>()
                        .0
                        .iter()
                        .zip(blocks.as_chunks_mut::<Q8_0_BLOCK_BYTES>().0)
                    {
                        for (value, pair) in values.iter_mut().zip(group.as_chunks::<2>().0) {
                            *value = f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16);
                        }
                        let Some(block) = tenta_quant::encode_q8_0_block(&values) else {
                            return false;
                        };
                        *out = block;
                    }
                    true
                })
            })
            .collect();
        parts.into_iter().all(|part| part.join().unwrap_or(false))
    });
    if !finite {
        return Err(EngineError(
            "a BF16 weight that is not finite has no Q8_0 copy".to_owned(),
        ));
    }
    Ok(blocks)
}

/// **A run's bytes in the form the kernels read, and where each lies** in the whole tensor's transform: the codes, and
/// the scales where they go apart (an FP8 tail run is scales only).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Placed<'a> {
    pub(crate) data: Option<(u64, Cow<'a, [u8]>)>,
    pub(crate) scale: Option<(u64, Cow<'a, [u8]>)>,
    pub(crate) bias: Option<(u64, Cow<'a, [u8]>)>,
}

/// **A tensor's transform**: how its rows arrive and what its kernels read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnitTransform {
    pub(crate) layout: RowLayout,
    pub(crate) product: WeightForm,
}

impl UnitTransform {
    /// The bytes as they arrive, one row after another.
    pub(crate) const COPY: Self = Self {
        layout: RowLayout::Rows,
        product: WeightForm::Copy,
    };

    /// The bytes of one source row; `None` for a copy.
    pub(crate) fn row_bytes(self) -> Option<u64> {
        self.product
            .step_bytes()
            .map(|step| u64::from(self.product.k()) / 256 * step)
    }

    /// Where an FP8 record's row scales begin among its arriving bytes: past its stored rows (its real rows, padded
    /// to whole groups where they are interleaved); `rows` the matrix's real rows. `None` for every other form.
    pub(crate) fn tail_at(self, rows: u64) -> Option<u64> {
        let WeightForm::Fp8Tiles { k } = self.product else {
            return None;
        };
        let stored = match self.layout {
            RowLayout::Rows | RowLayout::Plane(_) => rows,
            RowLayout::AffineGroups { real_rows, .. } => real_rows.div_ceil(32) * 32,
            RowLayout::Interleaved { stored_rows, .. } => stored_rows,
        };
        Some(stored * u64::from(k))
    }

    /// **`units`, whole units arriving at byte `at` of the tensor, in the form its kernels read, and where that lies**:
    /// rows as they lie from a tile (or a row, for plain rows), or interleaved groups laid back to their real rows (a
    /// padded last group gives fewer bytes than it took); then the form's split and repack. An FP8 run at or past
    /// `tail_at` is row scales, as they come.
    ///
    /// # Errors
    /// A run that is not whole tiles, rows or groups, a copy of interleaved rows, a run across an FP8 tail's start.
    pub(crate) fn of_units<'a>(
        self,
        at: u64,
        units: &'a [u8],
        tail_at: Option<u64>,
    ) -> R<Placed<'a>> {
        let length = units.len() as u64;
        match self.product {
            WeightForm::Affine { .. } | WeightForm::AffinePacked { .. } => {
                return self.of_affine_groups(at, units);
            }
            WeightForm::F16Tiles { .. }
            | WeightForm::F32Rows { .. }
            | WeightForm::Q6kInterleave { .. } => {
                return self.of_plane_units(at, units);
            }
            _ => {}
        }
        if matches!(
            self.layout,
            RowLayout::Plane(_) | RowLayout::AffineGroups { .. }
        ) {
            return Err(EngineError(format!(
                "{:?} rows do not arrive as {:?}",
                self.product, self.layout
            )));
        }
        if let Some(tail) = tail_at {
            if at >= tail {
                if !(at - tail).is_multiple_of(4) || !length.is_multiple_of(4) {
                    return Err(EngineError(format!(
                        "a tail run of {length} bytes at {at} is not whole row scales"
                    )));
                }
                // the producer writes a scale for every stored row; the padding rows' scales land nowhere
                let real = match self.layout {
                    RowLayout::Interleaved { real_rows, .. }
                    | RowLayout::AffineGroups { real_rows, .. } => real_rows * 4,
                    RowLayout::Rows | RowLayout::Plane(_) => u64::MAX,
                };
                let from = at - tail;
                let kept = real.saturating_sub(from).min(length) as usize;
                return Ok(Placed {
                    data: None,
                    scale: (kept > 0).then(|| (from, Cow::Borrowed(&units[..kept]))),
                    bias: None,
                });
            }
            if at + length > tail {
                return Err(EngineError(format!(
                    "a run of {length} bytes at {at} crosses the row scales at {tail}"
                )));
            }
        }
        if self.product != WeightForm::Copy && !self.product.k().is_multiple_of(256) {
            return Err(EngineError(format!(
                "rows of {} elements are not whole 256-element steps as they arrive",
                self.product.k()
            )));
        }
        let Some(row) = self.row_bytes().filter(|row| *row > 0) else {
            return match self.layout {
                // a copy writes the bytes as they came, never a copy of them on the host
                RowLayout::Rows => Ok(Placed {
                    data: Some((at, Cow::Borrowed(units))),
                    scale: None,
                    bias: None,
                }),
                RowLayout::Interleaved { .. }
                | RowLayout::Plane(_)
                | RowLayout::AffineGroups { .. } => {
                    Err(EngineError("a copy of interleaved rows".to_owned()))
                }
            };
        };
        let unit = if self.product.tiled() { 16 * row } else { row };
        let (first, rows) = match self.layout {
            RowLayout::Rows => {
                // a run begins on a tile and is whole tiles, but a `Q8_0` tile form's run that ends short of a tile,
                // which is padded with zero rows to the tile (a matrix whose rows are not whole tiles, the gated
                // residual's 260-row `down_inject`: its last run, since the padded rows' place is where a next run
                // would begin, which the destination then refuses as out of order)
                let pads = matches!(
                    self.product,
                    WeightForm::Q8Tiles { .. }
                        | WeightForm::Q8HalfTiles { .. }
                        | WeightForm::Bf16Tiles { .. }
                );
                if !at.is_multiple_of(unit) || !length.is_multiple_of(if pads { row } else { unit })
                {
                    return Err(EngineError(format!(
                        "a run of {length} bytes at {at} is not whole units of {unit} bytes"
                    )));
                }
                if length.is_multiple_of(unit) {
                    (at / row, Cow::Borrowed(units))
                } else {
                    let mut padded = units.to_vec();
                    padded.resize(length.next_multiple_of(unit) as usize, 0);
                    (at / row, Cow::Owned(padded))
                }
            }
            RowLayout::Interleaved {
                real_rows, unrelay, ..
            } => {
                let group = 32 * row;
                if !at.is_multiple_of(group) || !length.is_multiple_of(group) {
                    return Err(EngineError(format!(
                        "a run of {length} bytes at {at} is not whole 32-row groups of {row}-byte rows"
                    )));
                }
                if at / group * 32 >= real_rows {
                    // groups of padding alone: nothing of the matrix
                    return Ok(Placed {
                        data: None,
                        scale: None,
                        bias: None,
                    });
                }
                let step = self.product.step_bytes().unwrap_or(0) as usize;
                let steps = row as usize / step;
                let first = at / group * 32;
                let mut out = Vec::with_capacity(units.len());
                for (index, block) in units.chunks_exact(group as usize).enumerate() {
                    let start = first + index as u64 * 32;
                    let real = real_rows.saturating_sub(start).min(32) as usize;
                    for r in 0..real {
                        for s in 0..steps {
                            let from = out.len();
                            out.resize(from + step, 0);
                            unrelay.apply(&block[(s * 32 + r) * step..][..step], &mut out[from..]);
                        }
                    }
                }
                (first, Cow::Owned(out))
            }
            RowLayout::Plane(_) | RowLayout::AffineGroups { .. } => unreachable!("refused above"),
        };
        let count = rows.len() / row as usize;
        if self.product.tiled() && !count.is_multiple_of(16) {
            return Err(EngineError(format!(
                "{count} rows are not whole 16-row tiles"
            )));
        }
        let (data_row, scale_row) = self
            .product
            .split_row_bytes()
            .unwrap_or((self.product.landed_row_bytes().unwrap_or(row), 0));
        // an FP8 form's rows give no scales: its row scales arrive in its tail
        let (data, scale, bias) = self.product.of_rows(rows, count)?;
        Ok(Placed {
            data: Some((first * data_row, data)),
            scale: scale.map(|scale| (first * scale_row, Cow::Owned(scale))),
            bias: bias.map(|bias| (first * scale_row, Cow::Owned(bias))),
        })
    }

    /// **A run of an affine record's whole 32-row groups in its affine form**: each group laid back into its real rows'
    /// codes, scales and biases; in the encoder's form the codes tile-major where the form says so and the scales and
    /// biases repeated a 32-element block, in the packed form the release's words and `bfloat16` pairs; the bytes land
    /// at the run's first row.
    fn of_affine_groups<'a>(self, at: u64, units: &'a [u8]) -> R<Placed<'a>> {
        let (k, tiles, packed) = match self.product {
            WeightForm::Affine { k, tiles } => (k, tiles, None),
            WeightForm::AffinePacked { k, bits } => (k, false, Some(bits)),
            _ => (0, false, None),
        };
        let (
            WeightForm::Affine { .. } | WeightForm::AffinePacked { .. },
            RowLayout::AffineGroups {
                real_rows,
                step_bytes,
            },
        ) = (self.product, self.layout)
        else {
            return Err(EngineError(format!(
                "{:?} rows arrive as affine groups only, not {:?}",
                self.product, self.layout
            )));
        };
        let (columns, step_bytes) = (k as usize, step_bytes as usize);
        let (bits, group) = crate::plugin::resident_weights::affine_setting(step_bytes)
            .filter(|_| columns > 0 && columns.is_multiple_of(128))
            .ok_or_else(|| {
                EngineError(format!(
                    "an affine step of {step_bytes} bytes over {columns} columns"
                ))
            })?;
        let group_bytes = (32 * (columns / 128) * step_bytes) as u64;
        let length = units.len() as u64;
        if !at.is_multiple_of(group_bytes) || !length.is_multiple_of(group_bytes) {
            return Err(EngineError(format!(
                "an affine run of {length} bytes at {at} is not whole groups of {group_bytes} bytes"
            )));
        }
        let first = at / group_bytes * 32;
        let real = real_rows
            .saturating_sub(first)
            .min(length / group_bytes * 32) as usize;
        if real == 0 {
            // groups of padding rows only (the writer pads an affine matrix to 128 rows): nothing of the matrix
            return Ok(Placed {
                data: None,
                scale: None,
                bias: None,
            });
        }
        let per_row = columns / group as usize;
        let (mut codes, mut scales, mut biases) = (
            vec![0_u8; real * columns],
            vec![0_f32; real * per_row],
            vec![0_f32; real * per_row],
        );
        for (index, block) in units.chunks_exact(group_bytes as usize).enumerate() {
            let start = index * 32;
            let rows = real.saturating_sub(start).min(32);
            if rows == 0 {
                // a group of padding rows only: nothing of it is the matrix's
                break;
            }
            crate::plugin::resident_weights::affine_group(
                block,
                (rows, columns, step_bytes),
                (bits, group),
                (
                    &mut codes[start * columns..(start + rows) * columns],
                    &mut scales[start * per_row..(start + rows) * per_row],
                    &mut biases[start * per_row..(start + rows) * per_row],
                ),
            );
        }
        if let Some(packed) = packed {
            if packed != bits || group != 64 {
                return Err(EngineError(format!(
                    "a packed affine form of {packed} bits takes groups of 64, not {bits} bits in groups of {group}"
                )));
            }
            let (data, pairs) = packed_affine(&codes, (&scales, &biases), (real, columns), bits)?;
            return Ok(Placed {
                data: Some((
                    first * (columns as u64 * u64::from(bits) / 8),
                    Cow::Owned(data),
                )),
                scale: Some((first * (columns as u64 / 64 * 4), Cow::Owned(pairs))),
                bias: None,
            });
        }
        if tiles && !real.is_multiple_of(16) {
            return Err(EngineError(format!(
                "{real} affine rows are not whole 16-row tiles"
            )));
        }
        let codes = if tiles {
            q8_gemm::q8_tile_major_repack(&codes, real, columns)
        } else {
            codes
        };
        let block_row = (columns / 32 * 4) as u64;
        Ok(Placed {
            data: Some((first * columns as u64, Cow::Owned(codes))),
            scale: Some((first * block_row, Cow::Owned(per_block(&scales, group)))),
            bias: Some((first * block_row, Cow::Owned(per_block(&biases, group)))),
        })
    }

    /// **A run of a plane's or a word table's whole rows in its form**: half-precision tiles a 16-row tile at a time,
    /// `f32` values a row at a time, `Q6_K` groups 32 rows at a time; only the matrix's last rows make a shorter unit.
    fn of_plane_units<'a>(self, at: u64, units: &'a [u8]) -> R<Placed<'a>> {
        let stored = match self.layout {
            RowLayout::Rows => None,
            RowLayout::Plane(stored) => Some(stored),
            RowLayout::Interleaved { .. } | RowLayout::AffineGroups { .. } => {
                return Err(EngineError(format!(
                    "{:?} of interleaved rows",
                    self.product
                )));
            }
        };
        let data = match self.product {
            WeightForm::F16Tiles {
                rows,
                padded_rows,
                k,
                columns,
            } => {
                let stored = stored.unwrap_or(PlaneStorage::F16);
                let (columns, k) = (columns as usize, k as usize);
                // the shape the whole road checks, before any run is converted
                if columns == 0 || k < columns || !k.is_multiple_of(16) || padded_rows < rows {
                    return Err(EngineError(format!(
                        "{:?} is no plane of whole 16-column steps",
                        self.product
                    )));
                }
                let (first, count) = whole_rows(
                    at,
                    units.len(),
                    columns * stored.bytes(),
                    16,
                    u64::from(rows),
                )?;
                let half = stored.to_half(units)?;
                let mut tiles = half_tiles(&half, count, columns, k);
                if first + count as u64 == u64::from(rows) {
                    // the run that ends the matrix carries the padded rows' whole tiles of zeros, as the whole road does
                    tiles.resize(
                        f16_gemm::f16_tile_major_bytes(padded_rows as usize, k)
                            - first as usize * k * 2,
                        0,
                    );
                }
                (first * k as u64 * 2, Cow::Owned(tiles))
            }
            WeightForm::F32Rows { rows, columns } => {
                let stored = stored.unwrap_or(PlaneStorage::F32);
                let (first, _) = whole_rows(
                    at,
                    units.len(),
                    columns as usize * stored.bytes(),
                    1,
                    u64::from(rows),
                )?;
                let values = if stored == PlaneStorage::F32 {
                    Cow::Borrowed(units)
                } else {
                    Cow::Owned(
                        stored
                            .widened(units)
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                    )
                };
                (first * u64::from(columns) * 4, values)
            }
            WeightForm::Q6kInterleave { k } => {
                if stored.is_some() || !k.is_multiple_of(256) {
                    return Err(EngineError(format!(
                        "Q6_K rows of {k} columns as they arrive"
                    )));
                }
                let row = (k as usize / 256) * 210;
                // the form names no row count: a run of fewer than whole groups is the table's end, and a run after it
                // begins inside a group, refused
                let end = at / row as u64 + (units.len() / row) as u64;
                let (first, count) = whole_rows(at, units.len(), row, 32, end)?;
                let groups =
                    gemma4_head::q6_k_interleave(units, count, k as usize).ok_or_else(|| {
                        EngineError("a Q6_K block whose scale is not finite".to_owned())
                    })?;
                (
                    first / 32 * gemma4_head::interleaved_bytes(32, k as usize) as u64,
                    Cow::Owned(groups),
                )
            }
            _ => unreachable!("the forms of a plane"),
        };
        Ok(Placed {
            data: Some(data),
            scale: None,
            bias: None,
        })
    }
}

/// **How a source read whole answers a tensor** ([`WeightFill::fill_from`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pull {
    /// A K-quant's ggml rows (`WeightSource::kquant`).
    KQuantRows,
    /// `f32` values (`WeightSource::f32s`).
    F32s,
    /// BF16 rows (`WeightSource::bf16`).
    Bf16,
    /// MXFP4 codes and scales (`WeightSource::mxfp4`).
    Mxfp4,
    /// NVFP4 codes and scales (`WeightSource::nvfp4`).
    Nvfp4,
    /// `Q8_0` codes and `f32` scales (`WeightSource::q8`).
    Q8,
    /// FP8 codes and `f32` row scales (`WeightSource::fp8`).
    Fp8,
    /// MLX affine codes, group scales and biases (`WeightSource::affine`).
    Affine,
    /// A half-precision matrix as its file stores it (`whisper::WhisperTensors::matrix`).
    F16Matrix,
    /// A matrix widened to `f32` (`vision::VisionTensors::matrix`).
    F32Matrix,
    /// A record's bytes as its image stores them (Gemma 4's planes and vectors).
    Record,
}

/// What a source read whole answered for a tensor.
pub(crate) enum Pulled {
    Bytes(Vec<u8>),
    Split {
        data: Vec<u8>,
        scale: Vec<u8>,
        k: u32,
        n: u32,
    },
    Affine(crate::engine::AffineWeight),
    /// A half-precision matrix: `rows` rows of `columns`.
    F16 {
        bytes: Vec<u8>,
        rows: usize,
        columns: usize,
    },
    /// An `f32` matrix: `rows` rows of `columns`.
    Floats {
        values: Vec<f32>,
        rows: usize,
        columns: usize,
    },
}

/// **`rows` rows of `columns` affine codes, one a byte, packed for Gemma 4's affine products**
/// (`q4_0_gemm::affine_gemv`'s weights: codes of `bits`, 4 or 8: a byte a code, or two nibbles a byte in `Q4_0`'s block order, byte `i` of a 32-column block its column `i` low and its column `16 + i` high), and their 64-column groups' scales and biases as `bfloat16` pairs
/// (scale in the low half of a word). A value no `bfloat16` holds exactly (a release's are all `bfloat16`) is refused.
///
/// # Errors
/// A width of other than 4 or 8 bits, a code past its width, or a scale or bias with bits below a `bfloat16`'s.
pub(crate) fn packed_affine(
    codes: &[u8],
    (scales, biases): (&[f32], &[f32]),
    (rows, columns): (usize, usize),
    bits: u32,
) -> R<(Vec<u8>, Vec<u8>)> {
    if !matches!(bits, 4 | 8)
        || !columns.is_multiple_of(64)
        || codes.len() != rows * columns
        || scales.len() != rows * columns / 64
        || biases.len() != scales.len()
    {
        return Err(EngineError(format!(
            "{rows} affine rows of {columns} columns of {bits} bits are not whole 64-column groups"
        )));
    }
    let data = if bits == 8 {
        codes.to_vec()
    } else {
        // `Q4_0`'s block order: byte `i` of a 32-column block holds column `i` low and column `16 + i` high
        if codes.iter().any(|code| *code > 15) {
            return Err(EngineError("a 4-bit affine code past 15".to_owned()));
        }
        codes
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(|block| (0..16).map(|i| block[i] | (block[16 + i] << 4)))
            .collect()
    };
    let narrow = |value: f32| -> R<[u8; 2]> {
        let word = value.to_bits();
        if word & 0xffff != 0 {
            return Err(EngineError(format!(
                "an affine scale or bias {value} is no bfloat16 value"
            )));
        }
        Ok(((word >> 16) as u16).to_le_bytes())
    };
    let mut pairs = Vec::with_capacity(scales.len() * 4);
    for (scale, bias) in scales.iter().zip(biases) {
        pairs.extend_from_slice(&narrow(*scale)?);
        pairs.extend_from_slice(&narrow(*bias)?);
    }
    Ok((data, pairs))
}

/// **Per-32-block values from per-group ones**: each group's value repeated for the blocks it covers, as `f32` bytes.
pub(crate) fn per_block(values: &[f32], group: u32) -> Vec<u8> {
    let repeat = (group / 32) as usize;
    values
        .iter()
        .flat_map(|v| std::iter::repeat_n(v.to_le_bytes(), repeat).flatten())
        .collect()
}

/// Where a destination's codes go.
enum Landing {
    /// A range of an engine's card buffer (an alias, which frees nothing).
    Card(DeviceBuffer),
    /// Host memory the engine takes after the fill (an embedding the host keeps).
    Host(Vec<u8>),
    /// **Chunks of a card buffer at a stride** ([`Strided`]): the destination's bytes, `chunk` at a time, each chunk
    /// `stride` bytes past the one before it (an expert's gate rows beside its up rows).
    Strided(Strided),
    /// **One half of a SwiGLU's gate|up plane** ([`GateUpPair`]): the gate's rows (half 0) or the up's (half 1), laid
    /// with the other half's as their tiles become whole.
    GateUp(Arc<Mutex<GateUpPair>>, usize),
    /// `Q8_0` rows laid in panels ([`Panels`]) as each becomes whole.
    Panels(Panels),
}

/// **A `Q8_0` matrix landing in panels of 128 rows** ([`pair_product::matrix_panels`]): the rows of a panel that has not
/// come whole are held on the host.
struct Panels {
    into: DeviceBuffer,
    rows: usize,
    k: usize,
    pending: Vec<u8>,
    /// The bytes of the rows laid.
    laid: usize,
}

impl Panels {
    const fn row_bytes(&self) -> usize {
        self.k / 32 * 34
    }

    fn write(&mut self, at: usize, bytes: &[u8], name: &str) -> R<()> {
        let arrived = self.laid + self.pending.len();
        if at != arrived || arrived + bytes.len() > self.rows * self.row_bytes() {
            return Err(EngineError(format!(
                "{name} at {at}: not where its {arrived} bytes end inside its {} rows",
                self.rows
            )));
        }
        let panel = pair_product::PANEL_ROWS as usize * self.row_bytes();
        self.pending.extend_from_slice(bytes);
        let whole = self.pending.len() / panel * panel;
        if whole > 0 {
            let laid = pair_product::matrix_panels(&self.pending[..whole], self.k)
                .ok_or_else(|| EngineError(format!("{name}: a scale that is not finite")))?;
            self.into
                .alias(
                    self.laid / panel * (laid.len() / (whole / panel)),
                    laid.len(),
                )
                .and_then(|window| window.write(&laid))
                .map_err(|error| EngineError(format!("{name} at {at}: {error}")))?;
            self.pending.drain(..whole);
            self.laid += whole;
        }
        if self.pending.is_empty() {
            // a drain keeps its capacity
            self.pending = Vec::new();
        }
        Ok(())
    }
}

/// **A SwiGLU's gate and up `Q4_K` matrices landing as one plane of one-run tiles** in the layout
/// `q4k_token_gemm::interleave_gate_up` gives (a 16-row tile the gate's eight rows over the up's same eight): each
/// half's rows held on the host as they arrive, and every eight rows both halves hold interleaved, repacked
/// (`q4k_token_gemm::repack_q4k_runs`) and written to `into` at their tiles' place, so the plane is the whole repack of
/// the whole interleave, bit for bit, whatever runs the halves arrive in; a half's rows the other has not reached yet
/// are all it holds (a file storing each layer's gate beside its up holds one matrix at most), each half grown by
/// exactly what arrives and its buffer freed once it is drained empty, so a completed pair holds nothing. What the
/// halves hold across a load is priced before it begins (`dense::muse_glimmer::muse_glimmer_gate_up_staging`).
pub(crate) struct GateUpPair {
    into: Landing,
    /// The rows of each half and their columns.
    rows: usize,
    k: usize,
    /// Each half's arrived bytes not laid yet.
    pending: [Vec<u8>; 2],
    /// The rows of each half laid.
    laid: usize,
}

/// The rows of each half [`GateUpPair`] lays in one repack: the host memory of a lay bounded.
const GATE_UP_LAY_ROWS: usize = 512;

impl GateUpPair {
    /// The bytes a row of a half arrives in.
    const fn row_bytes(&self) -> usize {
        self.k / 256 * Q4_K_ROW_RUN
    }

    /// **Half `half`'s bytes at `at`, held, then every whole eight rows both halves hold laid.**
    fn write(&mut self, half: usize, at: usize, bytes: &[u8], name: &str) -> R<()> {
        let row = self.row_bytes();
        let arrived = self.laid * row + self.pending[half].len();
        if at != arrived || arrived + bytes.len() > self.rows * row {
            return Err(EngineError(format!(
                "{name} at {at}: not where its {arrived} bytes end inside its {} rows",
                self.rows
            )));
        }
        // grown by exactly what arrives: a half held whole is its matrix's bytes, never a doubling's
        self.pending[half].reserve_exact(bytes.len());
        self.pending[half].extend_from_slice(bytes);
        let ready = self.pending[0].len().min(self.pending[1].len()) / row / 8 * 8;
        let landed = self.k / 256 * (q4k_token_gemm::RUN_TILE_BYTES as usize / 16);
        let mut done = 0;
        while done < ready {
            let n = GATE_UP_LAY_ROWS.min(ready - done);
            let refused = |refusal| EngineError(format!("{name}: a gate|up plane {refusal:?}"));
            let interleaved = q4k_token_gemm::interleave_gate_up(
                &self.pending[0][done * row..(done + n) * row],
                &self.pending[1][done * row..(done + n) * row],
                n,
                self.k,
            )
            .map_err(refused)?;
            let runs =
                q4k_token_gemm::repack_q4k_runs(&interleaved, 2 * n, self.k).map_err(refused)?;
            self.into
                .write((2 * (self.laid + done) * landed) as u64, &runs, name)?;
            done += n;
        }
        for pending in &mut self.pending {
            pending.drain(..ready * row);
            // a drain keeps its capacity: a half drained empty gives its buffer back
            if pending.is_empty() {
                *pending = Vec::new();
            }
        }
        self.laid += ready;
        Ok(())
    }
}

/// The bytes one 256-column run of a `Q4_K` row arrives in.
const Q4_K_ROW_RUN: usize = 144;

/// **A destination laid in chunks at a stride**: its logical byte `at` lies at `at / chunk * stride + at % chunk` of
/// `buffer` (an alias from the first chunk's place), `count` chunks.
struct Strided {
    buffer: DeviceBuffer,
    chunk: usize,
    stride: usize,
    count: usize,
}

/// **The pieces of a write of `length` bytes at logical byte `at` of `count` chunks of `chunk` bytes at `stride`**:
/// `(physical offset, offset in the bytes, length)`, each inside one chunk, in order; `None` past the last chunk.
fn strided_pieces(
    (chunk, stride, count): (usize, usize, usize),
    at: usize,
    length: usize,
) -> Option<Vec<(usize, usize, usize)>> {
    if chunk == 0 || at.checked_add(length)? > chunk.checked_mul(count)? {
        return None;
    }
    let mut pieces = Vec::with_capacity(length / chunk + 2);
    let mut done = 0;
    while done < length {
        let logical = at + done;
        let within = logical % chunk;
        let take = (chunk - within).min(length - done);
        pieces.push((logical / chunk * stride + within, done, take));
        done += take;
    }
    Some(pieces)
}

impl Landing {
    fn len(&self) -> usize {
        match self {
            Self::Card(buffer) => buffer.len(),
            Self::Host(bytes) => bytes.len(),
            Self::Strided(strided) => strided.chunk * strided.count,
            Self::GateUp(pair, _) => {
                let pair = pair.lock().unwrap_or_else(PoisonError::into_inner);
                pair.rows * pair.row_bytes()
            }
            Self::Panels(panels) => panels.rows * panels.row_bytes(),
        }
    }

    fn write(&mut self, at: u64, bytes: &[u8], name: &str) -> R<()> {
        let at = usize::try_from(at).map_err(|_| EngineError(format!("{name}: past usize")))?;
        match self {
            Self::Strided(strided) => {
                let pieces = strided_pieces(
                    (strided.chunk, strided.stride, strided.count),
                    at,
                    bytes.len(),
                )
                .ok_or_else(|| {
                    EngineError(format!(
                        "{name} at {at}: {} bytes past its {} chunks of {}",
                        bytes.len(),
                        strided.count,
                        strided.chunk
                    ))
                })?;
                for (physical, from, length) in pieces {
                    strided
                        .buffer
                        .alias(physical, length)
                        .and_then(|window| window.write(&bytes[from..from + length]))
                        .map_err(|error| EngineError(format!("{name} at {at}: {error}")))?;
                }
                Ok(())
            }
            Self::Card(buffer) => buffer
                .alias(at, bytes.len())
                .and_then(|window| window.write(bytes))
                .map_err(|error| EngineError(format!("{name} at {at}: {error}"))),
            Self::Host(host) => {
                let held = host.len();
                host.get_mut(at..at + bytes.len())
                    .ok_or_else(|| EngineError(format!("{name} at {at}: past its {held} bytes")))?
                    .copy_from_slice(bytes);
                Ok(())
            }
            Self::GateUp(pair, half) => pair
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .write(*half, at, bytes, name),
            Self::Panels(panels) => panels.write(at, bytes, name),
        }
    }
}

/// **Where a tensor's bytes go**: its codes' place, its scales' place where they go apart, its transform, and how a
/// source read whole answers it.
struct Destination {
    into: Landing,
    scale: Option<DeviceBuffer>,
    /// The block biases' place, for an affine form.
    bias: Option<DeviceBuffer>,
    /// Bytes of the biases written.
    bias_placed: u64,
    transform: UnitTransform,
    pull: Pull,
    /// Bytes of the codes and of the scales written.
    placed: (u64, u64),
}

impl Destination {
    fn scale_len(&self) -> u64 {
        self.scale.as_ref().map_or(0, |scale| scale.len() as u64)
    }

    fn bias_len(&self) -> u64 {
        self.bias.as_ref().map_or(0, |bias| bias.len() as u64)
    }

    /// Nothing of the destination written yet.
    fn untouched(&self) -> bool {
        self.placed == (0, 0) && self.bias_placed == 0
    }

    /// The matrix's real rows, as its codes' destination holds them (an FP8 tail's place among the arriving bytes).
    fn rows(&self) -> u64 {
        match self.transform.product.split_row_bytes() {
            Some((data_row, _)) if data_row > 0 => self.into.len() as u64 / data_row,
            _ => 0,
        }
    }

    /// **One run admitted in order**, each output where its last run ended, in the form the kernels read; nothing
    /// written.
    fn admit<'a>(&self, name: &str, at: u64, units: &'a [u8]) -> R<Placed<'a>> {
        let tail_at = self.transform.tail_at(self.rows());
        let placed = self.transform.of_units(at, units, tail_at)?;
        // a word table's plan holds no row count: a run of a short group is its last, so it ends the table
        if let WeightForm::Q6kInterleave { k } = self.transform.product {
            let group = 32 * u64::from(k) / 256 * 210;
            let ends = placed.data.as_ref().is_some_and(|(out_at, bytes)| {
                out_at + bytes.len() as u64 == self.into.len() as u64
            });
            if !(units.len() as u64).is_multiple_of(group) && !ends {
                return Err(EngineError(format!(
                    "{name}: a run of a short group at {at} does not end its table"
                )));
            }
        }
        // a destination's runs come in order, each beginning where the last ended: a run given twice, or ahead of a
        // gap, is refused before it is written, so the bytes placed are the destination's from its start
        let fits = |part: &Option<(u64, Cow<'_, [u8]>)>, done: u64, length: u64| {
            part.as_ref().is_none_or(|(out_at, bytes)| {
                *out_at == done && out_at + bytes.len() as u64 <= length
            })
        };
        if !fits(&placed.data, self.placed.0, self.into.len() as u64)
            || !fits(&placed.scale, self.placed.1, self.scale_len())
            || !fits(&placed.bias, self.bias_placed, self.bias_len())
            || (placed.scale.is_some() && self.scale.is_none())
            || (placed.data.is_some() && placed.bias.is_some() != self.bias.is_some())
        {
            return Err(EngineError(format!(
                "{name}: a run at {at} does not land where {} and {} bytes are placed, inside its destination",
                self.placed.0, self.placed.1
            )));
        }
        Ok(placed)
    }

    /// **A run [`Self::admit`] took, written** and counted.
    fn write(&mut self, name: &str, placed: &Placed<'_>) -> R<()> {
        if let Some((out_at, bytes)) = &placed.data {
            self.into.write(*out_at, bytes, name)?;
            self.placed.0 += bytes.len() as u64;
        }
        if let (Some((out_at, bytes)), Some(scale)) = (&placed.scale, &self.scale) {
            let at = *out_at as usize;
            scale
                .alias(at, bytes.len())
                .and_then(|window| window.write(bytes))
                .map_err(|error| EngineError(format!("{name}'s scales at {at}: {error}")))?;
            self.placed.1 += bytes.len() as u64;
        }
        if let (Some((out_at, bytes)), Some(bias)) = (&placed.bias, &self.bias) {
            let at = *out_at as usize;
            bias.alias(at, bytes.len())
                .and_then(|window| window.write(bytes))
                .map_err(|error| EngineError(format!("{name}'s biases at {at}: {error}")))?;
            self.bias_placed += bytes.len() as u64;
        }
        Ok(())
    }

    /// **The bytes of a tensor read whole, kept as they came, taken into a host destination** without a copy; the
    /// length checked first.
    fn take_whole(&mut self, name: &str, bytes: Vec<u8>) -> R<()> {
        if !self.untouched() {
            return Err(EngineError(format!("{name} is placed twice")));
        }
        if bytes.len() != self.into.len() {
            return Err(EngineError(format!(
                "{name} is {} bytes, not its planned {}",
                bytes.len(),
                self.into.len()
            )));
        }
        self.placed = (bytes.len() as u64, 0);
        self.into = Landing::Host(bytes);
        Ok(())
    }

    /// **The tensor read whole, in its form, written whole**: the whole transform the runs are held to, the lengths
    /// checked before anything is written.
    fn place_whole(&mut self, name: &str, pulled: &Pulled) -> R<()> {
        if !self.untouched() {
            return Err(EngineError(format!("{name} is placed twice")));
        }
        let form = self.transform.product;
        let k = form.k() as usize;
        fn borrowed(bytes: &[u8]) -> Option<Cow<'_, [u8]>> {
            Some(Cow::Borrowed(bytes))
        }
        type Whole<'a> = (Cow<'a, [u8]>, Option<Cow<'a, [u8]>>, Option<Cow<'a, [u8]>>);
        let (data, scale, bias): Whole<'_> = match (pulled, form) {
            (Pulled::Bytes(bytes), WeightForm::Copy | WeightForm::Plain { .. }) => {
                (Cow::Borrowed(bytes.as_slice()), None, None)
            }
            (
                Pulled::Bytes(bytes),
                WeightForm::Q4kTiles { .. }
                | WeightForm::Q4kRuns { .. }
                | WeightForm::Bf16Tiles { .. }
                | WeightForm::Q5kTiles { .. }
                | WeightForm::Q6kTiles { .. }
                | WeightForm::Q4_0Rows { .. }
                | WeightForm::Q8CopyTiles { .. }
                | WeightForm::Q8HalfTiles { .. }
                | WeightForm::EncoderKquant { .. },
            ) => {
                let row = self.transform.row_bytes().unwrap_or(1) as usize;
                // a `Q8_0` row is whole 32-column blocks, a K-quant row whole 256-column steps
                let step = if matches!(form, WeightForm::Q8HalfTiles { .. }) {
                    32
                } else {
                    256
                };
                if row == 0 || !bytes.len().is_multiple_of(row) || !k.is_multiple_of(step) {
                    return Err(EngineError(format!(
                        "{name} is not whole rows of whole {step}-column steps"
                    )));
                }
                // a `Q8_0` tile form's rows padded with zero rows to whole tiles of 16 (the gated residual's 260-row
                // `down_inject`), as the placing's last run is
                let count = bytes.len() / row;
                let pads = step == 32 || matches!(form, WeightForm::Bf16Tiles { .. });
                let rows: Cow<'_, [u8]> = if pads && !count.is_multiple_of(16) {
                    let mut padded = bytes.clone();
                    padded.resize(count.next_multiple_of(16) * row, 0);
                    Cow::Owned(padded)
                } else {
                    Cow::Borrowed(bytes.as_slice())
                };
                let count = rows.len() / row;
                let (data, scale, bias) = form.of_rows(rows, count)?;
                (data, scale.map(Cow::Owned), bias.map(Cow::Owned))
            }
            (Pulled::F16 { bytes, .. }, WeightForm::Copy) => {
                (Cow::Borrowed(bytes.as_slice()), None, None)
            }
            (
                Pulled::Floats {
                    values,
                    rows,
                    columns,
                },
                WeightForm::F32Rows {
                    rows: planned_rows,
                    columns: planned,
                },
            ) => {
                if (*rows, *columns) != (planned_rows as usize, planned as usize)
                    || values.len() != rows * columns
                {
                    return Err(EngineError(format!(
                        "{name} is {rows} rows of {columns} ({} values), not {planned_rows} rows of {planned}",
                        values.len()
                    )));
                }
                (
                    Cow::Owned(values.iter().flat_map(|v| v.to_le_bytes()).collect()),
                    None,
                    None,
                )
            }
            (Pulled::Bytes(bytes), WeightForm::Q6kInterleave { .. }) => {
                let row = self.transform.row_bytes().unwrap_or(0) as usize;
                if row == 0 || !bytes.len().is_multiple_of(row) || !k.is_multiple_of(256) {
                    return Err(EngineError(format!(
                        "{name} is not whole Q6_K rows of whole 256-column steps"
                    )));
                }
                let interleaved = gemma4_head::q6_k_interleave(bytes, bytes.len() / row, k)
                    .ok_or_else(|| {
                        EngineError(format!(
                            "{name} holds a Q6_K block whose scale is not finite"
                        ))
                    })?;
                (Cow::Owned(interleaved), None, None)
            }
            (
                Pulled::F16 { rows, columns, .. } | Pulled::Floats { rows, columns, .. },
                WeightForm::F16Tiles {
                    rows: planned_rows,
                    padded_rows,
                    k: padded,
                    columns: planned,
                },
            ) => {
                let (rows, columns) = (*rows, *columns);
                let (padded_rows, padded) = (padded_rows as usize, padded as usize);
                let held = match pulled {
                    Pulled::F16 { bytes, .. } => bytes.len(),
                    Pulled::Floats { values, .. } => values.len() * 2,
                    _ => unreachable!("the arm's pattern"),
                };
                // the shape first: a matrix of another shape is refused as one before any value is converted
                if rows != planned_rows as usize
                    || columns != planned as usize
                    || columns == 0
                    || padded < columns
                    || !padded.is_multiple_of(16)
                    || padded_rows < rows
                    || held != rows * columns * 2
                {
                    return Err(EngineError(format!(
                        "{name} is {rows} rows of {columns} in {held} bytes, not {planned_rows} rows of {planned} \
                         padded to whole 16-column steps"
                    )));
                }
                let half: Cow<'_, [u8]> = match pulled {
                    Pulled::F16 { bytes, .. } => {
                        finite_halves(bytes)
                            .map_err(|error| EngineError(format!("{name}: {}", error.0)))?;
                        Cow::Borrowed(bytes.as_slice())
                    }
                    Pulled::Floats { values, .. } => Cow::Owned(
                        half_of(values)
                            .map_err(|error| EngineError(format!("{name}: {}", error.0)))?,
                    ),
                    _ => unreachable!("the arm's pattern"),
                };
                // the real rows' tiles, then the padded rows' whole tiles of zeros
                let mut tiles = half_tiles(&half, rows, columns, padded);
                tiles.resize(f16_gemm::f16_tile_major_bytes(padded_rows, padded), 0);
                (Cow::Owned(tiles), None, None)
            }
            (Pulled::Affine(w), WeightForm::AffinePacked { bits, .. }) => {
                if w.k as usize != k || w.bits != bits || w.group != 64 {
                    return Err(EngineError(format!(
                        "{name} is {} columns of {} bits in groups of {}, not {k} of {bits} in groups of 64",
                        w.k, w.bits, w.group
                    )));
                }
                let (data, pairs) =
                    packed_affine(&w.codes, (&w.scales, &w.biases), (w.n as usize, k), bits)?;
                (Cow::Owned(data), Some(Cow::Owned(pairs)), None)
            }
            (Pulled::Affine(w), WeightForm::Affine { tiles, .. }) => {
                if w.k as usize != k || !w.group.is_multiple_of(32) {
                    return Err(EngineError(format!(
                        "{name} is {} columns in groups of {}, not {k} in whole blocks",
                        w.k, w.group
                    )));
                }
                (
                    if tiles {
                        Cow::Owned(q8_gemm::q8_tile_major_repack(&w.codes, w.n as usize, k))
                    } else {
                        Cow::Borrowed(w.codes.as_slice())
                    },
                    Some(Cow::Owned(per_block(&w.scales, w.group))),
                    Some(Cow::Owned(per_block(&w.biases, w.group))),
                )
            }
            (
                Pulled::Split {
                    data,
                    scale,
                    k: kk,
                    n,
                },
                _,
            ) => {
                if *kk as usize != k {
                    return Err(EngineError(format!("{name} is {kk} columns, not {k}")));
                }
                let n = *n as usize;
                match form {
                    WeightForm::Mxfp4Tiles { .. } => (
                        Cow::Owned(mxfp4_gemm::tile_major_repack(data, n, k)),
                        borrowed(scale),
                        None,
                    ),
                    WeightForm::Nvfp4Tiles { .. } => (
                        Cow::Owned(mxfp4_gemm::tile_major_repack(data, n, k)),
                        Some(Cow::Owned(mxfp4_gemm::nvfp4_scale_tile_major_repack(
                            scale, n, k,
                        ))),
                        None,
                    ),
                    WeightForm::Mxfp4S8 { .. } => {
                        let (data, scale) = mxfp4_gemm_s8::repack_weights(data, scale, n, k);
                        (Cow::Owned(data), Some(Cow::Owned(scale)), None)
                    }
                    WeightForm::Q8Tiles { .. } | WeightForm::Fp8Tiles { .. } => (
                        Cow::Owned(q8_gemm::q8_tile_major_repack(data, n, k)),
                        borrowed(scale),
                        None,
                    ),
                    WeightForm::Q8HalfTiles { .. } => (
                        Cow::Owned(q8_gemm::q8_tile_major_repack(data, n, k)),
                        Some(Cow::Owned(narrowed_halves(scale).map_err(|error| {
                            EngineError(format!("{name}: {}", error.0))
                        })?)),
                        None,
                    ),
                    WeightForm::Q8Rows { .. } => {
                        (Cow::Borrowed(data.as_slice()), borrowed(scale), None)
                    }
                    _ => return Err(EngineError(format!("{name}: a split pull for {form:?}"))),
                }
            }
            _ => {
                return Err(EngineError(format!(
                    "{name}: its pull does not answer {form:?}"
                )));
            }
        };
        let length = |part: &Option<Cow<'_, [u8]>>| part.as_ref().map_or(0, |p| p.len() as u64);
        if data.len() != self.into.len()
            || length(&scale) != self.scale_len()
            || length(&bias) != self.bias_len()
        {
            return Err(EngineError(format!(
                "{name} is {}, {} and {} bytes, not its planned {}, {} and {}",
                data.len(),
                length(&scale),
                length(&bias),
                self.into.len(),
                self.scale_len(),
                self.bias_len()
            )));
        }
        self.into.write(0, &data, name)?;
        for (part, buffer, what) in [
            (&scale, &self.scale, "scales"),
            (&bias, &self.bias, "biases"),
        ] {
            if let (Some(bytes), Some(buffer)) = (part, buffer) {
                buffer
                    .write(bytes)
                    .map_err(|error| EngineError(format!("{name}'s {what}: {error}")))?;
            }
        }
        self.placed = (data.len() as u64, self.scale_len());
        self.bias_placed = self.bias_len();
        Ok(())
    }
}
/// **An engine's destinations, by the tensor's name, in the order the engine named them.** A tensor may fill several
/// (a head tied to its embedding's rows).
#[derive(Default)]
pub(crate) struct WeightFill {
    destinations: HashMap<String, Vec<Destination>>,
    order: Vec<String>,
}

impl WeightFill {
    fn add(&mut self, name: &str, destination: Destination) -> R<()> {
        let named = self.destinations.entry(name.to_owned()).or_default();
        if named.iter().any(|other| other.pull != destination.pull) {
            return Err(EngineError(format!("{name} is pulled two ways")));
        }
        if named.is_empty() {
            self.order.push(name.to_owned());
        }
        named.push(destination);
        Ok(())
    }

    /// **Names `length` bytes of `buffer` from `offset` as a destination of `name`**, one output.
    ///
    /// # Errors
    /// A range outside the buffer, a form that splits, a name pulled two ways.
    pub(crate) fn name(
        &mut self,
        name: &str,
        buffer: &DeviceBuffer,
        (offset, length): (usize, usize),
        (product, pull): (WeightForm, Pull),
    ) -> R<()> {
        if product.split_row_bytes().is_some() {
            return Err(EngineError(format!("{name}: {product:?} has scales apart")));
        }
        let into = buffer
            .alias(offset, length)
            .map_err(|error| EngineError(format!("the destination of {name}: {error}")))?;
        self.add(
            name,
            Destination::new(Landing::Card(into), None, product, pull),
        )
    }

    /// **Names `data` and `scale` (each a buffer's first bytes, `lengths`) as a destination of `name`**, codes and
    /// scales apart.
    ///
    /// # Errors
    /// A range outside a buffer, a form that does not split, a name pulled two ways.
    pub(crate) fn name_split(
        &mut self,
        name: &str,
        (data, scale): (&DeviceBuffer, &DeviceBuffer),
        lengths: (usize, usize),
        (product, pull): (WeightForm, Pull),
    ) -> R<()> {
        if product.split_row_bytes().is_none() {
            return Err(EngineError(format!(
                "{name}: {product:?} has no scales apart"
            )));
        }
        let alias = |buffer: &DeviceBuffer, length| {
            buffer
                .alias(0, length)
                .map_err(|error| EngineError(format!("the destination of {name}: {error}")))
        };
        self.add(
            name,
            Destination::new(
                Landing::Card(alias(data, lengths.0)?),
                Some(alias(scale, lengths.1)?),
                product,
                pull,
            ),
        )
    }

    /// **Names `data`, `scale` and `bias` (each a buffer's first bytes, `lengths`) as a destination of `name`** in an
    /// affine form: codes, block scales and block biases.
    ///
    /// # Errors
    /// A range outside a buffer, a form that is not affine, a name pulled two ways.
    pub(crate) fn name_affine(
        &mut self,
        name: &str,
        (data, scale, bias): (&DeviceBuffer, &DeviceBuffer, &DeviceBuffer),
        lengths: (usize, usize, usize),
        (product, pull): (WeightForm, Pull),
    ) -> R<()> {
        if !matches!(
            product,
            WeightForm::EncoderKquant { .. } | WeightForm::Affine { .. }
        ) {
            return Err(EngineError(format!("{name}: {product:?} has no biases")));
        }
        let alias = |buffer: &DeviceBuffer, length| {
            buffer
                .alias(0, length)
                .map_err(|error| EngineError(format!("the destination of {name}: {error}")))
        };
        let mut destination = Destination::new(
            Landing::Card(alias(data, lengths.0)?),
            Some(alias(scale, lengths.1)?),
            product,
            pull,
        );
        destination.bias = Some(alias(bias, lengths.2)?);
        self.add(name, destination)
    }

    /// **Names `count` chunks of `chunk` bytes of `buffer`, the first at `offset` and each `stride` bytes past the one
    /// before, as a destination of `name`**, one output: the tensor's bytes in its form, cut into chunks in order (the
    /// rows of one expert's gate, each beside that expert's up rows, which another destination names at the chunk's
    /// end).
    ///
    /// # Errors
    /// A range outside the buffer, a chunk past its stride, a form that splits, a name pulled two ways.
    pub(crate) fn name_strided(
        &mut self,
        name: &str,
        buffer: &DeviceBuffer,
        (offset, chunk, stride, count): (usize, usize, usize, usize),
        (product, pull): (WeightForm, Pull),
    ) -> R<()> {
        if product.split_row_bytes().is_some() {
            return Err(EngineError(format!("{name}: {product:?} has scales apart")));
        }
        if chunk == 0 || chunk > stride || count == 0 {
            return Err(EngineError(format!(
                "the destination of {name}: {count} chunks of {chunk} bytes at a stride of {stride}"
            )));
        }
        let span = (count - 1) * stride + chunk;
        let into = buffer
            .alias(offset, span)
            .map_err(|error| EngineError(format!("the destination of {name}: {error}")))?;
        self.add(
            name,
            Destination::new(
                Landing::Strided(Strided {
                    buffer: into,
                    chunk,
                    stride,
                    count,
                }),
                None,
                product,
                pull,
            ),
        )
    }

    /// **Names a SwiGLU's `gate` and `up` `Q4_K` matrices (`rows` rows of `k` columns each) as one plane of `buffer`
    /// from `offset`**, `2 rows` rows of one-run tiles in `q4k_token_gemm::interleave_gate_up`'s layout
    /// ([`GateUpPair`]); each matrix pulled as `pull`, its rows as stored.
    ///
    /// # Errors
    /// A range outside the buffer, rows of no whole eight, columns of no whole runs, a name pulled two ways.
    pub(crate) fn name_gate_up(
        &mut self,
        (gate, up): (&str, &str),
        buffer: &DeviceBuffer,
        (offset, rows, k): (usize, usize, usize),
        pull: Pull,
    ) -> R<()> {
        let landed = k / 256 * (q4k_token_gemm::RUN_TILE_BYTES as usize / 16);
        let into = buffer
            .alias(offset, 2 * rows * landed)
            .map_err(|error| EngineError(format!("the destination of {gate}|{up}: {error}")))?;
        self.name_gate_up_into((gate, up), Landing::Card(into), (rows, k), pull)
    }

    /// [`Self::name_gate_up`] into `into`.
    fn name_gate_up_into(
        &mut self,
        (gate, up): (&str, &str),
        into: Landing,
        (rows, k): (usize, usize),
        pull: Pull,
    ) -> R<()> {
        if rows == 0 || !rows.is_multiple_of(8) || k == 0 || !k.is_multiple_of(256) {
            return Err(EngineError(format!(
                "the destination of {gate}|{up}: {rows} rows of {k} columns, not whole eights of whole runs"
            )));
        }
        let pair = Arc::new(Mutex::new(GateUpPair {
            into,
            rows,
            k,
            pending: [Vec::new(), Vec::new()],
            laid: 0,
        }));
        let form = WeightForm::Plain {
            step: Q4_K_ROW_RUN as u32,
            k: u32::try_from(k).map_err(|_| EngineError(format!("{gate}: {k} columns")))?,
        };
        for (half, name) in [gate, up].into_iter().enumerate() {
            self.add(
                name,
                Destination::new(Landing::GateUp(Arc::clone(&pair), half), None, form, pull),
            )?;
        }
        Ok(())
    }

    /// **Names the `Q8_0` matrix `name`, `rows` rows of `k` columns, as panels of `buffer` from `offset`** ([`Panels`]), its
    /// record pulled as it is stored.
    ///
    /// # Errors
    /// A range outside the buffer, rows of no whole panels, columns of no whole 256, a name pulled two ways.
    pub(crate) fn name_panels(
        &mut self,
        name: &str,
        buffer: &DeviceBuffer,
        (offset, rows, k): (usize, usize, usize),
    ) -> R<()> {
        let (high, wide) = (
            pair_product::PANEL_ROWS as usize,
            pair_product::STAGE as usize,
        );
        if rows == 0 || !rows.is_multiple_of(high) || k == 0 || !k.is_multiple_of(256) {
            return Err(EngineError(format!(
                "the destination of {name}: {rows} rows of {k} columns, not whole panels"
            )));
        }
        let into = buffer
            .alias(
                offset,
                rows / high * (k / wide) * pair_product::MATRIX_STAGE as usize,
            )
            .map_err(|error| EngineError(format!("the destination of {name}: {error}")))?;
        let form = WeightForm::Plain {
            step: 272,
            k: u32::try_from(k).map_err(|_| EngineError(format!("{name}: {k} columns")))?,
        };
        let panels = Panels {
            into,
            rows,
            k,
            pending: Vec::new(),
            laid: 0,
        };
        self.add(
            name,
            Destination::new(Landing::Panels(panels), None, form, Pull::Record),
        )
    }

    /// **Names `length` bytes of host memory as a destination of `name`**, taken by [`Self::take_host`] once filled.
    ///
    /// # Errors
    /// A form that splits, a name pulled two ways.
    pub(crate) fn name_host(
        &mut self,
        name: &str,
        length: usize,
        (product, pull): (WeightForm, Pull),
    ) -> R<()> {
        if product.split_row_bytes().is_some() {
            return Err(EngineError(format!("{name}: {product:?} has scales apart")));
        }
        self.add(
            name,
            Destination::new(Landing::Host(vec![0; length]), None, product, pull),
        )
    }

    /// **The host memory `name` was filled into**, once; `None` where no host destination names it.
    pub(crate) fn take_host(&mut self, name: &str) -> Option<Vec<u8>> {
        self.destinations
            .get_mut(name)?
            .iter_mut()
            .find_map(|destination| match &mut destination.into {
                Landing::Host(bytes) => Some(std::mem::take(bytes)),
                Landing::Card(_)
                | Landing::Strided(_)
                | Landing::GateUp(..)
                | Landing::Panels(_) => None,
            })
    }

    /// The names of the destinations, in the order the engine named them.
    pub(crate) fn names(&self) -> &[String] {
        &self.order
    }

    /// **Every destination filled from `source` read whole**, a tensor at a time, and found whole.
    ///
    /// # Errors
    /// What the source refuses, a tensor of another length than planned (before it is written), what [`Self::finish`]
    /// refuses.
    pub(crate) fn fill_from(&mut self, source: &mut dyn WeightSource) -> R<()> {
        self.fill_with(&mut |name, pull| pull_from(source, name, pull))
    }

    /// **Every destination filled from what `pull` answers for each tensor read whole**, in order, and found whole:
    /// the road of an engine whose source is not a [`WeightSource`] (Whisper's tensors).
    ///
    /// # Errors
    /// What `pull` refuses, a tensor of another length than planned (before it is written), what [`Self::finish`]
    /// refuses.
    pub(crate) fn fill_with(&mut self, pull: &mut dyn FnMut(&str, Pull) -> R<Pulled>) -> R<()> {
        self.pull_whole(pull, &|_| true)?;
        self.finish()
    }

    /// **The destinations of the tensors `wanted` names, each pulled whole** (a load's constants, which arrive before its
    /// first weights write); the others are left for their runs.
    ///
    /// # Errors
    /// As [`Self::fill_with`], but for a destination left unfilled.
    pub(crate) fn fill_these(
        &mut self,
        pull: &mut dyn FnMut(&str, Pull) -> R<Pulled>,
        wanted: &dyn Fn(&str) -> bool,
    ) -> R<()> {
        self.pull_whole(pull, wanted)
    }

    fn pull_whole(
        &mut self,
        pull: &mut dyn FnMut(&str, Pull) -> R<Pulled>,
        wanted: &dyn Fn(&str) -> bool,
    ) -> R<()> {
        for name in self.order.clone().into_iter().filter(|name| wanted(name)) {
            let pulled = pull(&name, self.destinations[&name][0].pull)?;
            let named = self.destinations.get_mut(&name).into_iter().flatten();
            // the card's destinations first; a host destination last, which takes the pulled bytes themselves where it
            // keeps them as they came (an embedding the host keeps is never held twice)
            let (host, card): (Vec<_>, Vec<_>) =
                named.partition(|destination| matches!(destination.into, Landing::Host(_)));
            for destination in card {
                destination.place_whole(&name, &pulled)?;
            }
            let mut pulled = Some(pulled);
            let last = host.len();
            for (index, destination) in host.into_iter().enumerate() {
                match pulled.take() {
                    Some(Pulled::Bytes(bytes))
                        if index + 1 == last
                            && matches!(
                                destination.transform.product,
                                WeightForm::Copy | WeightForm::Plain { .. }
                            ) =>
                    {
                        destination.take_whole(&name, bytes)?;
                    }
                    Some(whole) => {
                        destination.place_whole(&name, &whole)?;
                        pulled = Some(whole);
                    }
                    None => return Err(EngineError(format!("{name} is pulled once"))),
                }
            }
        }
        Ok(())
    }

    /// Whether a destination names `name`.
    pub(crate) fn names_tensor(&self, name: &str) -> bool {
        self.destinations.contains_key(name)
    }

    /// **How `name`'s record of `dimensions` (ggml's order, the innermost first) arrives, laid on each of its
    /// destinations** (`plugin::resident_weights::layout_of`): a plane's storage is the plane forms' layout; a form that
    /// takes the bytes as they are takes a plane of the elements its pull reads (an `f32` vector, a half-precision
    /// table) as rows, and refuses any other before a byte arrives. A plane form's rows and columns are the record's own,
    /// as the whole road holds the matrix it reads: its columns the inner dimensions and its rows the outer ones.
    ///
    /// # Errors
    /// No destination names `name`, a destination that cannot take the record's bytes, or a plane form of another shape.
    pub(crate) fn lay_out(&mut self, name: &str, layout: RowLayout, dimensions: &[u64]) -> R<()> {
        for destination in self
            .destinations
            .get_mut(name)
            .ok_or_else(|| EngineError(format!("no destination names {name}")))?
        {
            let planned = match destination.transform.product {
                WeightForm::F16Tiles { rows, columns, .. }
                | WeightForm::F32Rows { rows, columns } => {
                    Some((u64::from(rows), u64::from(columns)))
                }
                _ => None,
            };
            if let Some((rows, columns)) = planned {
                let split = (0..=dimensions.len()).any(|at| {
                    dimensions[..at].iter().product::<u64>() == columns
                        && dimensions[at..].iter().product::<u64>() == rows
                });
                if !split {
                    return Err(EngineError(format!(
                        "{name} of dimensions {dimensions:?} is not {rows} rows of {columns}"
                    )));
                }
            }
            let plane_form = planned.is_some();
            destination.transform.layout = match layout {
                RowLayout::Plane(_) if plane_form => layout,
                RowLayout::Plane(stored) => match (stored, destination.pull) {
                    (PlaneStorage::F32, Pull::F32s | Pull::F32Matrix)
                    | (PlaneStorage::F16, Pull::F16Matrix) => RowLayout::Rows,
                    _ => {
                        return Err(EngineError(format!(
                            "{name} arrives as a {stored:?} plane; its destination pulls {:?} into {:?}",
                            destination.pull, destination.transform.product
                        )));
                    }
                },
                other => other,
            };
        }
        Ok(())
    }

    /// The length `name`'s first destination holds, codes and scales; `None` for a tensor no destination names.
    pub(crate) fn length_of(&self, name: &str) -> Option<(u64, u64)> {
        self.destinations
            .get(name)
            .and_then(|named| named.first())
            .map(|d| (d.into.len() as u64, d.scale_len()))
    }

    /// **`units` of `name`, beginning at its byte `at`, transformed and written in place** into each of its
    /// destinations, in order: a run lands where the destination's last run ended.
    ///
    /// # Errors
    /// A tensor no destination names, a run out of order or past its destination, a run its transform refuses, a
    /// driver refusal; all before the run is written.
    pub(crate) fn place(&mut self, name: &str, at: u64, units: &[u8]) -> R<()> {
        let named = self
            .destinations
            .get_mut(name)
            .ok_or_else(|| EngineError(format!("no destination names {name}")))?;
        // every destination admits the run before any is written: a tensor that fills several is never half-written
        let placed = named
            .iter()
            .map(|destination| destination.admit(name, at, units))
            .collect::<R<Vec<_>>>()?;
        for (destination, placed) in named.iter_mut().zip(&placed) {
            destination.write(name, placed)?;
        }
        Ok(())
    }

    /// **Every destination whole.**
    ///
    /// # Errors
    /// The first tensor whose bytes were not all placed.
    pub(crate) fn finish(&self) -> R<()> {
        for name in &self.order {
            for destination in &self.destinations[name] {
                let whole = (destination.into.len() as u64, destination.scale_len());
                if destination.placed != whole || destination.bias_placed != destination.bias_len()
                {
                    return Err(EngineError(format!(
                        "{name} holds {:?} and {} bias bytes of its {whole:?} and {}",
                        destination.placed,
                        destination.bias_placed,
                        destination.bias_len()
                    )));
                }
            }
        }
        Ok(())
    }
}

impl Destination {
    fn new(into: Landing, scale: Option<DeviceBuffer>, product: WeightForm, pull: Pull) -> Self {
        Self {
            into,
            scale,
            bias: None,
            bias_placed: 0,
            transform: UnitTransform {
                layout: RowLayout::Rows,
                product,
            },
            pull,
            placed: (0, 0),
        }
    }
}

/// **One tensor of `source` read whole as its destination pulls it** ([`WeightFill::fill_from`]'s read).
///
/// # Errors
/// What the source refuses, or a pull a weight source does not answer.
pub(crate) fn pull_from(source: &mut dyn WeightSource, name: &str, pull: Pull) -> R<Pulled> {
    let f32_bytes = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let name = name.to_owned();
    let pulled = match pull {
        Pull::KQuantRows => Pulled::Bytes(source.kquant(&name)?.raw),
        Pull::F32s => Pulled::Bytes(source.f32s(&name)?),
        Pull::Bf16 => Pulled::Bytes(source.bf16(&name)?),
        Pull::Mxfp4 => {
            let w = source.mxfp4(&name)?;
            Pulled::Split {
                data: w.data,
                scale: w.scale,
                k: w.k,
                n: w.n,
            }
        }
        Pull::Nvfp4 => {
            let w = source.nvfp4(&name)?;
            Pulled::Split {
                data: w.data,
                scale: w.scale,
                k: w.k,
                n: w.n,
            }
        }
        Pull::Q8 => {
            let w = source.q8(&name)?;
            Pulled::Split {
                data: w.codes,
                scale: f32_bytes(&w.scales),
                k: w.k,
                n: w.n,
            }
        }
        Pull::Affine => Pulled::Affine(source.affine(&name)?),
        Pull::F16Matrix | Pull::F32Matrix | Pull::Record => {
            return Err(EngineError(format!(
                "{name}: a weight source holds no {pull:?}"
            )));
        }
        Pull::Fp8 => {
            let w = source.fp8(&name)?;
            Pulled::Split {
                data: w.codes,
                scale: f32_bytes(&w.scales),
                k: w.k,
                n: w.n,
            }
        }
    };
    Ok(pulled)
}

/// What makes a cut's engine of its whole weights.
type Finish<E> = Box<dyn FnOnce(&mut WeightFill) -> R<E> + Send>;

/// **An engine cut and not yet filled**: every buffer allocated, its weights' destinations named in [`Self::fill`], and
/// what the engine does once they are whole (an embedding the host keeps taken, a tied head read back, a table computed
/// from a value that arrives with the weights). The direct road fills it from a source read whole
/// ([`Self::filled_from`]); a plugin load places its writes into `fill` as they arrive and ends it with
/// [`Self::finished`].
pub(crate) struct EngineCut<E> {
    pub(crate) fill: WeightFill,
    finish: Finish<E>,
}

impl<E: Send + 'static> EngineCut<E> {
    /// The cut `fill` and what makes the engine of it once it is whole.
    pub(crate) fn new(
        fill: WeightFill,
        finish: impl FnOnce(&mut WeightFill) -> R<E> + Send + 'static,
    ) -> Self {
        Self {
            fill,
            finish: Box::new(finish),
        }
    }

    /// The cut of an engine that needs nothing past its weights.
    pub(crate) fn of(engine: E, fill: WeightFill) -> Self {
        Self::new(fill, move |_| Ok(engine))
    }

    /// The same cut, its engine taken on by `then` once it is made.
    pub(crate) fn map<F: Send + 'static>(
        self,
        then: impl FnOnce(E) -> F + Send + 'static,
    ) -> EngineCut<F> {
        let finish = self.finish;
        EngineCut::new(self.fill, move |fill| finish(fill).map(then))
    }

    /// The same cut, its engine made into another by `then`, which may refuse.
    pub(crate) fn and_then<F: Send + 'static>(
        self,
        then: impl FnOnce(E) -> R<F> + Send + 'static,
    ) -> EngineCut<F> {
        let finish = self.finish;
        EngineCut::new(self.fill, move |fill| finish(fill).and_then(then))
    }

    /// **The engine, its weights pulled whole from `source`.**
    ///
    /// # Errors
    /// A tensor the source does not answer as its destination takes it, or the engine's own refusal.
    pub(crate) fn filled_from(mut self, source: &mut dyn WeightSource) -> R<E> {
        self.fill.fill_from(source)?;
        (self.finish)(&mut self.fill)
    }

    /// **The engine, its weights pulled whole by `pull`.**
    ///
    /// # Errors
    /// As [`Self::filled_from`].
    pub(crate) fn filled_with(mut self, pull: &mut dyn FnMut(&str, Pull) -> R<Pulled>) -> R<E> {
        self.fill.fill_with(pull)?;
        (self.finish)(&mut self.fill)
    }

    /// **The engine, every destination placed.**
    ///
    /// # Errors
    /// A destination not whole, or the engine's own refusal.
    pub(crate) fn finished(mut self) -> R<E> {
        self.fill.finish()?;
        (self.finish)(&mut self.fill)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(row: usize, n: usize) -> Vec<u8> {
        (0..row * n).map(|i| (i * 31 + 7) as u8).collect()
    }

    /// The codes a run placed, and where.
    fn data(placed: Placed<'_>) -> (u64, Vec<u8>) {
        let (at, bytes) = placed.data.expect("codes");
        (at, bytes.into_owned())
    }

    /// **A run of whole units transforms to the bytes the whole tensor's transform holds there**: a `Q4_K` and a
    /// `Q6_K` matrix of 80 rows, cut in 32-row units and their last 16 rows, repack to the slices of the whole repack;
    /// a run that does not begin on a tile or is not whole tiles is refused.
    ///
    /// **Mutation.** Repack a run as rows of the whole tensor's count: the lengths differ and the slices with them.
    #[test]
    fn a_run_of_units_is_the_whole_transform_there() {
        for product in [
            WeightForm::Q4kTiles { k: 512 },
            WeightForm::Q6kTiles { k: 512 },
        ] {
            let transform = UnitTransform {
                layout: RowLayout::Rows,
                product,
            };
            let row = transform.row_bytes().expect("a row") as usize;
            let tensor = rows(row, 80);
            let whole = data(transform.of_units(0, &tensor, None).expect("whole")).1;
            for (from, to) in [(0, 32), (32, 64), (64, 80), (16, 48)] {
                let (at, part) = data(
                    transform
                        .of_units((from * row) as u64, &tensor[from * row..to * row], None)
                        .expect("a run of tiles"),
                );
                assert_eq!(at, (from * row) as u64);
                assert_eq!(
                    *part,
                    whole[from * row..to * row],
                    "{product:?} rows {from}..{to}"
                );
            }
            assert!(
                transform
                    .of_units(row as u64, &tensor[row..17 * row], None)
                    .is_err(),
                "off a tile"
            );
            assert!(
                transform.of_units(0, &tensor[..8 * row], None).is_err(),
                "half a tile"
            );
        }
        assert_eq!(
            data(
                UnitTransform::COPY
                    .of_units(5, &[1, 2, 3], None)
                    .expect("a copy")
            ),
            (5, vec![1_u8, 2, 3])
        );
    }

    /// **A `Q8_0` matrix whose rows are not whole tiles is padded to the tile with zero rows at its last run**: a
    /// 20-row matrix cut as its first 16 rows and its last 4 places the 32 rows' repack of the 20 rows and 12 zero
    /// rows, and its scales the 20 rows' then zeros; a K-quant form's short run is still refused.
    ///
    /// **Mutation.** Refuse the short run as before: the last run is not placed.
    #[test]
    fn a_q8_matrix_short_of_a_tile_is_padded_at_its_last_run() {
        let k = 256;
        let product = WeightForm::Q8Tiles { k };
        let transform = UnitTransform {
            layout: RowLayout::Rows,
            product,
        };
        let row = transform.row_bytes().expect("a row") as usize;
        // Q8_0 blocks with a finite scale: the scale's two bytes, then 32 codes
        let mut tensor = rows(row, 20);
        for block in tensor.chunks_mut(34) {
            block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        }
        let mut padded = tensor.clone();
        padded.resize(32 * row, 0);
        let (codes, scales) = split_q8_0(&padded);
        let whole = q8_gemm::q8_tile_major_repack(&codes, 32, k as usize);
        let first = transform
            .of_units(0, &tensor[..16 * row], None)
            .expect("a tile");
        assert_eq!(data(first).1, whole[..16 * k as usize]);
        let last = transform
            .of_units((16 * row) as u64, &tensor[16 * row..], None)
            .expect("the last rows, padded");
        let (at, bytes) = last.scale.clone().expect("scales");
        assert_eq!(at, 16 * u64::from(k) / 32 * 4);
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(*bytes, scale_bytes[16 * k as usize / 32 * 4..]);
        assert_eq!(data(last).1, whole[16 * k as usize..]);
        let kquant = UnitTransform {
            layout: RowLayout::Rows,
            product: WeightForm::Q4kTiles { k },
        };
        let krow = kquant.row_bytes().expect("a row") as usize;
        assert!(kquant.of_units(0, &rows(krow, 4), None).is_err());
    }

    /// **A strided destination lays its chunks at the stride**: a write across a chunk's end lands its two pieces at
    /// their chunks' places, and a write past the last chunk is refused.
    ///
    /// **Mutation.** Lay the chunks end to end: the second piece lands at the first chunk's end.
    #[test]
    fn a_strided_destination_cuts_a_write_at_its_chunks() {
        let strided = |count| (4, 10, count);
        assert_eq!(
            strided_pieces(strided(3), 2, 7),
            Some(vec![(2, 0, 2), (10, 2, 4), (20, 6, 1)])
        );
        assert_eq!(
            strided_pieces(strided(3), 0, 12),
            Some(vec![(0, 0, 4), (10, 4, 4), (20, 8, 4)])
        );
        assert_eq!(strided_pieces(strided(2), 6, 3), None);
    }

    /// **A `Q8_0` source's widened scales narrow back to the file's own halves**: every finite half (normal, subnormal,
    /// both zeros) and the infinities come back bit for bit, and a scale no half holds is refused.
    ///
    /// **Mutation.** Round instead of refusing: `1 + 2^-12` narrows to `1`.
    #[test]
    fn a_q8_sources_widened_scales_narrow_back_to_the_files_halves() {
        let halves: Vec<u16> = (0..=u16::MAX)
            .filter(|bits| bits & 0x7c00 != 0x7c00 || bits & 0x03ff == 0)
            .collect();
        let widened: Vec<u8> = halves
            .iter()
            .flat_map(|bits| crate::loader::f16_value(*bits).to_le_bytes())
            .collect();
        let narrowed = narrowed_halves(&widened).expect("every half");
        let want: Vec<u8> = halves.iter().flat_map(|bits| bits.to_le_bytes()).collect();
        assert_eq!(narrowed, want);
        assert!(narrowed_halves(&(1.0_f32 + 2f32.powi(-12)).to_le_bytes()).is_err());
    }

    /// The whole tensor's codes and scales in `form`, as the engines' whole road writes them from a source read whole.
    fn whole_of(form: WeightForm, blocks: &[u8], n: usize) -> (Vec<u8>, Vec<u8>) {
        let k = form.k() as usize;
        let f32_bytes =
            |values: Vec<f32>| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        match form {
            WeightForm::Mxfp4Tiles { .. } => {
                let (data, scale) = split_mxfp4(blocks);
                (mxfp4_gemm::tile_major_repack(&data, n, k), scale)
            }
            WeightForm::Mxfp4S8 { .. } => {
                let (data, scale) = split_mxfp4(blocks);
                mxfp4_gemm_s8::repack_weights(&data, &scale, n, k)
            }
            WeightForm::Nvfp4Tiles { .. } => {
                let (data, scale) = split_nvfp4(blocks);
                (
                    mxfp4_gemm::tile_major_repack(&data, n, k),
                    mxfp4_gemm::nvfp4_scale_tile_major_repack(&scale, n, k),
                )
            }
            WeightForm::Q8Tiles { .. } => {
                let (codes, scales) = split_q8_0(blocks);
                (
                    q8_gemm::q8_tile_major_repack(&codes, n, k),
                    f32_bytes(scales),
                )
            }
            WeightForm::Q8HalfTiles { .. } => {
                // the file's own scale bytes
                let (codes, halves) = split_q8_0_halves(blocks);
                (q8_gemm::q8_tile_major_repack(&codes, n, k), halves)
            }
            WeightForm::Q8Rows { .. } => {
                let (codes, scales) = split_q8_0(blocks);
                (codes, f32_bytes(scales))
            }
            // the file's 18-byte blocks: the scale's two bytes, then the sixteen of nibbles
            WeightForm::Q4_0Rows { .. } => (
                blocks
                    .as_chunks::<18>()
                    .0
                    .iter()
                    .flat_map(|b| b[2..].to_vec())
                    .collect(),
                blocks
                    .as_chunks::<18>()
                    .0
                    .iter()
                    .flat_map(|b| b[..2].to_vec())
                    .collect(),
            ),
            WeightForm::Fp8Tiles { .. } => {
                (q8_gemm::q8_tile_major_repack(blocks, n, k), Vec::new())
            }
            WeightForm::Q5kTiles { .. } => (kquant_gemm::repack_q5k(blocks, n, k), Vec::new()),
            WeightForm::EncoderKquant { tiles, .. } => {
                let unpacked = encoder_unpacked(form, blocks, n);
                let codes = if tiles {
                    q8_gemm::q8_tile_major_repack(&unpacked.codes, n, k)
                } else {
                    unpacked.codes
                };
                (codes, f32_bytes(unpacked.scales))
            }
            _ => (blocks.to_vec(), Vec::new()),
        }
    }

    fn floats(values: Vec<f32>) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// An encoder K-quant form's whole unpack, as `encoder.rs` ran it before the fill.
    fn encoder_unpacked(form: WeightForm, blocks: &[u8], n: usize) -> encoder_kquant::Unpacked {
        let WeightForm::EncoderKquant {
            k, bits, second, ..
        } = form
        else {
            unreachable!("an encoder form")
        };
        if bits == 6 {
            encoder_kquant::unpack_q6k_half(blocks, n, k as usize, second)
        } else {
            encoder_kquant::unpack_q4_q5(blocks, n, k as usize, bits == 5)
        }
    }

    /// **Every form's run of whole tiles is the whole transform there, codes and scales**: MXFP4 (both products),
    /// NVFP4, `Q8_0` (tiles and rows), FP8, `Q5_K` and plain BF16 rows of a 64-row matrix, cut in runs of 16 and 32
    /// rows, give the slices of the whole tensor's codes and scales as the whole road computes them from the split
    /// source, each at its first row's place.
    ///
    /// **Mutation.** Place a run's scales at its codes' offset: the scale slices land elsewhere.
    #[test]
    fn every_forms_run_of_tiles_is_its_whole_transform_there() {
        let n = 64;
        for form in [
            WeightForm::Mxfp4Tiles { k: 512 },
            WeightForm::Mxfp4S8 { k: 512 },
            WeightForm::Nvfp4Tiles { k: 512 },
            WeightForm::Q8Tiles { k: 512 },
            WeightForm::Q8HalfTiles { k: 512 },
            WeightForm::Q8Rows { k: 512 },
            WeightForm::Q4_0Rows { k: 512 },
            WeightForm::Fp8Tiles { k: 512 },
            WeightForm::Q5kTiles { k: 512 },
            WeightForm::Plain { step: 512, k: 512 },
            WeightForm::EncoderKquant {
                k: 512,
                bits: 4,
                second: false,
                tiles: true,
            },
            WeightForm::EncoderKquant {
                k: 512,
                bits: 4,
                second: false,
                tiles: false,
            },
            WeightForm::EncoderKquant {
                k: 512,
                bits: 5,
                second: false,
                tiles: true,
            },
            WeightForm::EncoderKquant {
                k: 512,
                bits: 6,
                second: false,
                tiles: true,
            },
            WeightForm::EncoderKquant {
                k: 512,
                bits: 6,
                second: true,
                tiles: true,
            },
        ] {
            let transform = UnitTransform {
                layout: RowLayout::Rows,
                product: form,
            };
            let row = transform.row_bytes().expect("a row") as usize;
            let blocks = rows(row, n);
            let (whole_data, whole_scale) = whole_of(form, &blocks, n);
            let (data_row, scale_row) = form.split_row_bytes().unwrap_or((row as u64, 0));
            let (data_row, scale_row) = (data_row as usize, scale_row as usize);
            assert_eq!(whole_data.len(), n * data_row, "{form:?}");
            for (from, to) in [(0, 16), (16, 48), (48, 64), (0, 64)] {
                let placed = transform
                    .of_units((from * row) as u64, &blocks[from * row..to * row], None)
                    .expect("whole tiles");
                let (at, codes) = placed.data.expect("codes");
                assert_eq!(at as usize, from * data_row, "{form:?}");
                assert_eq!(
                    *codes,
                    whole_data[from * data_row..to * data_row],
                    "{form:?} rows {from}..{to}"
                );
                if let WeightForm::EncoderKquant { .. } = form {
                    let biases = floats(encoder_unpacked(form, &blocks, n).biases);
                    let (at, part) = placed.bias.as_ref().expect("biases");
                    assert_eq!(*at as usize, from * scale_row, "{form:?}");
                    assert_eq!(**part, biases[from * scale_row..to * scale_row], "{form:?}");
                }
                match placed.scale {
                    Some((at, scales)) => {
                        assert_eq!(at as usize, from * scale_row, "{form:?}");
                        assert_eq!(
                            *scales,
                            whole_scale[from * scale_row..to * scale_row],
                            "{form:?}"
                        );
                    }
                    None => assert!(
                        whole_scale.is_empty() || matches!(form, WeightForm::Fp8Tiles { .. }),
                        "{form:?} lost its scales"
                    ),
                }
            }
        }
    }

    /// **A one-run `Q4_K` plane's run of whole tiles lands as the whole repack there** ([`WeightForm::Q4kRuns`]): its
    /// rows arrive in 144 bytes a run and land in 136, so a run of rows `from..to` is the whole repack's bytes at `136
    /// from` a run; a super-block that is not one run is refused, not repacked.
    ///
    /// **Mutation.** Land a run at its arriving offset (`144 from`): every run but the first lands past its place.
    #[test]
    fn a_one_run_planes_tiles_land_as_its_whole_repack() {
        let (n, k) = (64_usize, 512_usize);
        let form = WeightForm::Q4kRuns { k: k as u32 };
        let transform = UnitTransform {
            layout: RowLayout::Rows,
            product: form,
        };
        let row = transform.row_bytes().expect("a row") as usize;
        assert_eq!(row, k / 256 * 144);
        // each super-block one run: d 1.0, dmin 0.5, every sub-scale 5 and every sub-min 3 (both under 16, so the 12
        // scale bytes are the low words and the packed high nibbles), its codes the bytes `rows` gives
        let mut blocks = rows(row, n);
        for block in blocks.as_chunks_mut::<144>().0 {
            block[..4].copy_from_slice(&[0x00, 0x3C, 0x00, 0x38]);
            block[4..8].fill(5);
            block[8..12].fill(3);
            block[12..16].fill(5 | (3 << 4));
        }
        let whole = q4k_token_gemm::repack_q4k_runs(&blocks, n, k).expect("one run a block");
        let landed = k / 256 * 136;
        assert_eq!(whole.len(), n * landed);
        for (from, to) in [(0, 16), (16, 48), (48, 64), (0, 64)] {
            let placed = transform
                .of_units((from * row) as u64, &blocks[from * row..to * row], None)
                .expect("whole tiles");
            let (at, codes) = placed.data.expect("codes");
            assert_eq!(at as usize, from * landed, "rows {from}..{to}");
            assert_eq!(
                *codes,
                whole[from * landed..to * landed],
                "rows {from}..{to}"
            );
            assert!(placed.scale.is_none() && placed.bias.is_none());
        }
        // a sub-scale of another value: not one run
        blocks[4 + 144] = 6;
        assert!(transform.of_units(0, &blocks[..16 * row], None).is_err());
    }

    /// **`n` rows of `k` columns of `Q4_K` blocks of one run each** (eight equal sub-scales and sub-mins), their codes
    /// a pattern of `seed`.
    fn one_run_rows(n: usize, k: usize, seed: usize) -> Vec<u8> {
        let mut blocks: Vec<u8> = (0..k / 256 * 144 * n)
            .map(|i| (i * 31 + seed) as u8)
            .collect();
        for block in blocks.as_chunks_mut::<144>().0 {
            block[..4].copy_from_slice(&[0x00, 0x3C, 0x00, 0x38]);
            block[4..8].fill(5);
            block[8..12].fill(3);
            block[12..16].fill(5 | (3 << 4));
        }
        blocks
    }

    /// **A completed gate|up pair holds nothing** ([`GateUpPair`]): a gate that arrives whole before its up is held at
    /// exactly its own bytes (no doubling's spare), and once the up's last rows are laid both halves' buffers are given
    /// back, their capacity zero, whatever runs the up arrives in.
    ///
    /// **Mutation.** Drain a half without giving its buffer back (`drain` keeps its capacity), or extend it without
    /// `reserve_exact`: the capacities differ.
    #[test]
    fn a_completed_gate_up_pair_holds_nothing() {
        let (n, k) = (48_usize, 512_usize);
        let row = k / 256 * 144;
        let (gate, up) = (one_run_rows(n, k, 7), one_run_rows(n, k, 11));
        let landed = 2 * n * (k / 256 * 136);
        let held = |fill: &WeightFill| match &fill.destinations["g"][0].into {
            Landing::GateUp(pair, _) => {
                let pair = pair.lock().expect("a pair");
                pair.pending.each_ref().map(Vec::capacity)
            }
            _ => [usize::MAX; 2],
        };
        let mut fill = WeightFill::default();
        fill.name_gate_up_into(
            ("g", "u"),
            Landing::Host(vec![0; landed]),
            (n, k),
            Pull::Record,
        )
        .expect("named");
        for (from, to) in [(0, 16), (16, 48)] {
            fill.place("g", (from * row) as u64, &gate[from * row..to * row])
                .expect("in order");
        }
        assert_eq!(held(&fill), [n * row, 0], "the gate held whole, exactly");
        for (from, to) in [(0, 13), (13, 40), (40, 48)] {
            fill.place("u", (from * row) as u64, &up[from * row..to * row])
                .expect("in order");
        }
        fill.finish().expect("whole");
        assert_eq!(held(&fill), [0, 0], "a completed pair holds nothing");
    }

    /// **A SwiGLU's gate and up land as the whole repack of their whole interleave**, whatever runs they arrive in
    /// ([`WeightFill::name_gate_up`]): runs of each half that end inside eight rows, one half far ahead of the other and
    /// a half read whole all give `repack_q4k_runs(interleave_gate_up(gate, up))`; a run out of order is refused.
    ///
    /// **Mutation.** Lay the halves one after the other (no interleave), or lay a tile before both halves hold its
    /// eight rows: the bytes differ from the whole repack.
    #[test]
    fn a_gate_and_up_land_as_their_whole_interleaved_repack() {
        let (n, k) = (48_usize, 512_usize);
        let row = k / 256 * 144;
        let (gate, up) = (one_run_rows(n, k, 7), one_run_rows(n, k, 11));
        let whole = q4k_token_gemm::repack_q4k_runs(
            &q4k_token_gemm::interleave_gate_up(&gate, &up, n, k).expect("interleaved"),
            2 * n,
            k,
        )
        .expect("one run a block");
        let landed = |fill: &mut WeightFill| match &fill.destinations["g"][0].into {
            Landing::GateUp(pair, _) => {
                let pair = pair.lock().expect("a pair");
                match &pair.into {
                    Landing::Host(bytes) => bytes.clone(),
                    _ => Vec::new(),
                }
            }
            _ => Vec::new(),
        };
        let runs: [&[(usize, usize, usize)]; 2] = [
            &[(0, 0, 5), (1, 0, 13), (0, 5, 24), (1, 13, 48), (0, 24, 48)],
            &[(0, 0, 48), (1, 0, 3), (1, 3, 48)],
        ];
        for order in runs {
            let mut fill = WeightFill::default();
            fill.name_gate_up_into(
                ("g", "u"),
                Landing::Host(vec![0; whole.len()]),
                (n, k),
                Pull::Record,
            )
            .expect("named");
            for &(half, from, to) in order {
                let (name, bytes) = if half == 0 { ("g", &gate) } else { ("u", &up) };
                fill.place(name, (from * row) as u64, &bytes[from * row..to * row])
                    .expect("in order");
            }
            fill.finish().expect("whole");
            assert_eq!(landed(&mut fill), whole, "{order:?}");
        }
        let mut fill = WeightFill::default();
        fill.name_gate_up_into(
            ("g", "u"),
            Landing::Host(vec![0; whole.len()]),
            (n, k),
            Pull::Record,
        )
        .expect("named");
        assert!(fill.place("g", row as u64, &gate[row..2 * row]).is_err());
        fill.fill_with(&mut |name, _| {
            Ok(Pulled::Bytes(if name == "g" {
                gate.clone()
            } else {
                up.clone()
            }))
        })
        .expect("read whole");
        assert_eq!(landed(&mut fill), whole);
    }

    /// **An FP8 record's row scales arrive after its stored rows and land as they come**: a run at the tail is scales
    /// at their own place, a run across the tail's start and a tail run of part of a scale are refused.
    #[test]
    fn an_fp8_tail_is_its_row_scales() {
        let transform = UnitTransform {
            layout: RowLayout::Interleaved {
                real_rows: 40,
                stored_rows: 128,
                unrelay: Unrelay::Same,
            },
            product: WeightForm::Fp8Tiles { k: 256 },
        };
        let tail = transform.tail_at(40).expect("an FP8 tail");
        assert_eq!(tail, 128 * 256, "the stored rows, padding groups included");
        let codes = rows(256, 128);
        for group in 2..4 {
            let padding = transform
                .of_units(
                    group * 32 * 256,
                    &codes[group as usize * 32 * 256..][..32 * 256],
                    Some(tail),
                )
                .expect("a group of padding");
            assert_eq!(
                (padding.data, padding.scale),
                (None, None),
                "group {group} places nothing"
            );
        }
        let stored: Vec<u8> = (0..128 * 4).map(|i| i as u8).collect();
        let past = transform
            .of_units(tail + 40 * 4, &stored[40 * 4..], Some(tail))
            .expect("the padding rows' scales");
        assert_eq!(past.scale, None, "the padding rows' scales land nowhere");
        let ending = transform
            .of_units(tail + 32 * 4, &stored[32 * 4..64 * 4], Some(tail))
            .expect("a run across the real rows' end");
        assert_eq!(
            ending.scale,
            Some((32 * 4, Cow::Borrowed(&stored[32 * 4..40 * 4])))
        );
        let scales: Vec<u8> = (0..40 * 4).map(|i| i as u8).collect();
        let placed = transform
            .of_units(tail + 16, &scales[16..], Some(tail))
            .expect("a tail run");
        assert_eq!(placed.data, None);
        assert_eq!(placed.scale, Some((16, Cow::Borrowed(&scales[16..]))));
        let mut across = codes[96 * 256..].to_vec();
        across.extend_from_slice(&scales);
        assert!(
            transform.of_units(96 * 256, &across, Some(tail)).is_err(),
            "across the tail"
        );
        assert!(
            transform
                .of_units(tail + 2, &scales[2..6], Some(tail))
                .is_err(),
            "part of a scale"
        );
    }

    /// **An embedding table's K-quant rows are any whole rows**: a vocabulary of 21 rows past its last whole group
    /// (Qwen3's 151,669) arrives in one run of a padded group, and only a product's codes are held to 16-row tiles.
    ///
    /// **Mutation.** Count `EncoderKquant { tiles: false }` as tiled: the table's run is refused.
    #[test]
    fn an_untiled_tables_rows_are_any_whole_rows() {
        for tiles in [false, true] {
            let transform = UnitTransform {
                layout: RowLayout::Interleaved {
                    real_rows: 21,
                    stored_rows: 128,
                    unrelay: Unrelay::Same,
                },
                product: WeightForm::EncoderKquant {
                    k: 256,
                    bits: 4,
                    second: false,
                    tiles,
                },
            };
            let answer = transform.of_units(0, &rows(144, 32), None).is_ok();
            assert_eq!(answer, !tiles, "tiles {tiles}");
        }
    }

    /// **Relayed interleaved groups come back to the source's blocks**: an MXFP4 and a BF16 matrix of 48 rows, relayed
    /// and interleaved as a load stores them, give group by group the whole transform of their source rows.
    ///
    /// **Mutation.** Lay a resident step back as it lies (`Unrelay::Same`): the codes differ.
    #[test]
    fn relayed_groups_come_back_to_their_source() {
        let real = 48_usize;
        for (form, unrelay, relay) in [
            (
                WeightForm::Mxfp4Tiles { k: 512 },
                Unrelay::Mxfp4,
                tenta_execution_artifact::relay_mxfp4_step as fn(&[u8], &mut [u8]) -> _,
            ),
            (
                WeightForm::Plain { step: 512, k: 512 },
                Unrelay::Bf16,
                tenta_execution_artifact::relay_bf16_step,
            ),
        ] {
            let step = form.step_bytes().expect("a step") as usize;
            let steps = 2;
            let row = step * steps;
            let mut source = rows(row, real);
            if unrelay == Unrelay::Mxfp4 {
                // an E8M0 scale the relay admits (104..=128) at each 17-byte block's head
                for (i, block) in source.as_chunks_mut::<17>().0.iter_mut().enumerate() {
                    block[0] = 104 + (i % 25) as u8;
                }
            }
            let mut stored = vec![0_u8; real.div_ceil(32) * 32 * row];
            for r in 0..real {
                let (g, i) = (r / 32, r % 32);
                for s in 0..steps {
                    relay(
                        &source[r * row + s * step..][..step],
                        &mut stored[g * 32 * row + (s * 32 + i) * step..][..step],
                    )
                    .expect("relayed");
                }
            }
            let (whole_data, whole_scale) = whole_of(form, &source, real);
            let transform = UnitTransform {
                layout: RowLayout::Interleaved {
                    real_rows: real as u64,
                    stored_rows: real.div_ceil(32) as u64 * 32,
                    unrelay,
                },
                product: form,
            };
            let group = 32 * row;
            let (data_row, scale_row) = form.split_row_bytes().unwrap_or((row as u64, 0));
            for g in 0..2 {
                let placed = transform
                    .of_units(
                        (g * group) as u64,
                        &stored[g * group..(g + 1) * group],
                        None,
                    )
                    .expect("a group");
                let (from, to) = (g * 32, ((g + 1) * 32).min(real));
                let (at, codes) = placed.data.expect("codes");
                assert_eq!(at, from as u64 * data_row);
                assert_eq!(
                    *codes,
                    whole_data[from * data_row as usize..to * data_row as usize],
                    "{form:?} group {g}"
                );
                if let Some((at, scales)) = placed.scale {
                    assert_eq!(at, from as u64 * scale_row);
                    assert_eq!(
                        *scales,
                        whole_scale[from * scale_row as usize..to * scale_row as usize]
                    );
                }
            }
        }
    }

    /// **A tensor that fills several destinations is written in all or none**: a run of 8 rows that the plain rows
    /// take and the tiles refuse writes neither; a whole tile is written in both. A tensor read whole moves into a host
    /// destination that keeps it as it came, after the card's (here a second host) destination took its transform.
    ///
    /// **Mutation.** Write each destination as it admits the run: the plain rows count 8 rows placed.
    #[test]
    fn a_tensor_of_several_destinations_is_written_in_all_or_none() {
        let (form, row) = (WeightForm::Q4kTiles { k: 512 }, 288_usize);
        let plain = WeightForm::Plain { step: 144, k: 512 };
        let tensor = rows(row, 32);
        let mut fill = WeightFill::default();
        fill.name_host("m", tensor.len(), (plain, Pull::KQuantRows))
            .expect("rows");
        fill.name_host("m", tensor.len(), (form, Pull::KQuantRows))
            .expect("tiles");
        assert!(
            fill.place("m", 0, &tensor[..8 * row]).is_err(),
            "half a tile"
        );
        assert!(
            fill.destinations["m"].iter().all(|d| d.placed == (0, 0)),
            "nothing written"
        );
        fill.place("m", 0, &tensor[..16 * row])
            .expect("a whole tile");
        assert!(
            fill.destinations["m"]
                .iter()
                .all(|d| d.placed == ((16 * row) as u64, 0))
        );

        struct Whole(Vec<u8>);
        impl WeightSource for Whole {
            fn scalar(&mut self, _name: &str) -> R<Option<f32>> {
                Ok(None)
            }
            fn mxfp4(&mut self, name: &str) -> R<crate::engine::Mxfp4Weight> {
                Err(EngineError(format!("{name}: none")))
            }
            fn bf16(&mut self, name: &str) -> R<Vec<u8>> {
                Err(EngineError(format!("{name}: none")))
            }
            fn f32s(&mut self, name: &str) -> R<Vec<u8>> {
                Err(EngineError(format!("{name}: none")))
            }
            fn kquant(&mut self, _name: &str) -> R<crate::engine::KQuantWeight> {
                Ok(crate::engine::KQuantWeight {
                    raw: self.0.clone(),
                    k: 512,
                    n: 32,
                })
            }
        }
        let mut fill = WeightFill::default();
        fill.name_host("m", tensor.len(), (form, Pull::KQuantRows))
            .expect("tiles");
        fill.name_host("m", tensor.len(), (plain, Pull::KQuantRows))
            .expect("rows");
        fill.fill_from(&mut Whole(tensor.clone())).expect("filled");
        let tiles = kquant_gemm::repack_q4k(&tensor, 32, 512);
        let held: Vec<Vec<u8>> = fill.destinations["m"]
            .iter()
            .map(|d| match &d.into {
                Landing::Host(bytes) => bytes.clone(),
                _ => Vec::new(),
            })
            .collect();
        assert!(
            held.contains(&tiles) && held.contains(&tensor),
            "the tiles and the rows"
        );
    }

    /// The host bytes `name`'s destinations hold, in naming order.
    fn host_bytes(fill: &WeightFill, name: &str) -> Vec<Vec<u8>> {
        fill.destinations[name]
            .iter()
            .map(|d| match &d.into {
                Landing::Host(bytes) => bytes.clone(),
                _ => Vec::new(),
            })
            .collect()
    }

    /// **The whole road's forms of matrices read whole are their definitions'**:
    /// - an `f32` matrix of 20 rows of 40 padded to 40 rows of 64 is its half bits in a zeroed grid of 40 by 64,
    ///   tile-major, and the same matrix kept as values is its bytes;
    /// - a transposed matrix of the same count is refused as a shape, before a value no half holds is converted;
    /// - `Q6_K` rows are `q6_k_interleave`'s groups, and a `Q6_K` block whose `d` is not finite is refused.
    ///
    /// **Mutation.** Copy a padded row to the start of its padded row's place minus a column: the tiles differ; check
    /// the shape after the conversion: the transposed matrix is refused as a value.
    #[test]
    fn whole_matrices_are_their_forms_definitions() {
        let (rows, columns, padded_rows, k) = (20_usize, 40_usize, 40_usize, 64_usize);
        let values: Vec<f32> = (0..rows * columns)
            .map(|i| (i as f32 - 400.0) / 64.0)
            .collect();
        let tiles = WeightForm::F16Tiles {
            rows: rows as u32,
            padded_rows: padded_rows as u32,
            k: k as u32,
            columns: columns as u32,
        };
        let kept = WeightForm::F32Rows {
            rows: rows as u32,
            columns: columns as u32,
        };
        let pull = |transposed: bool, poisoned: bool| {
            let mut values = values.clone();
            if poisoned {
                values[7] = f32::INFINITY;
            }
            let (rows, columns) = if transposed {
                (columns, rows)
            } else {
                (rows, columns)
            };
            move |_: &str, _: Pull| -> R<Pulled> {
                Ok(Pulled::Floats {
                    values: values.clone(),
                    rows,
                    columns,
                })
            }
        };
        let mut fill = WeightFill::default();
        let tiled_bytes = f16_gemm::f16_tile_major_bytes(padded_rows, k);
        fill.name_host("m", tiled_bytes, (tiles, Pull::F32Matrix))
            .expect("tiles");
        fill.name_host("m", rows * columns * 4, (kept, Pull::F32Matrix))
            .expect("values");
        fill.fill_with(&mut pull(false, false)).expect("filled");
        let mut grid = vec![0_u8; padded_rows * k * 2];
        for r in 0..rows {
            for c in 0..columns {
                let bits = crate::vision::f16_bits(values[r * columns + c]).expect("a half");
                grid[(r * k + c) * 2..(r * k + c) * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let want_tiles = f16_gemm::f16_tile_major_repack(&grid, padded_rows, k);
        let want_values: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(host_bytes(&fill, "m"), vec![want_tiles, want_values]);

        for form in [tiles, kept] {
            let mut fill = WeightFill::default();
            let length = if form == tiles {
                tiled_bytes
            } else {
                rows * columns * 4
            };
            fill.name_host("m", length, (form, Pull::F32Matrix))
                .expect("named");
            let refused = fill
                .fill_with(&mut pull(true, true))
                .expect_err("a transposed matrix")
                .0;
            assert!(refused.contains("rows of"), "{form:?}: {refused}");
        }

        // Q6_K rows: 40 rows of 256 columns, interleaved in two groups (the last padded)
        let mut q6: Vec<u8> = (0..40 * 210).map(|i| (i * 53 + 5) as u8).collect();
        for block in q6.as_chunks_mut::<210>().0 {
            block[208..210].copy_from_slice(&0x3c00_u16.to_le_bytes());
        }
        let form = WeightForm::Q6kInterleave { k: 256 };
        let interleaved = gemma4_head::q6_k_interleave(&q6, 40, 256).expect("finite scales");
        let mut fill = WeightFill::default();
        fill.name_host("t", interleaved.len(), (form, Pull::Record))
            .expect("named");
        let whole = q6.clone();
        fill.fill_with(&mut |_, _| Ok(Pulled::Bytes(whole.clone())))
            .expect("filled");
        assert_eq!(host_bytes(&fill, "t"), vec![interleaved.clone()]);
        q6[3 * 210 + 209] = 0x7c;
        let mut fill = WeightFill::default();
        fill.name_host("t", interleaved.len(), (form, Pull::Record))
            .expect("named");
        assert!(
            fill.fill_with(&mut |_, _| Ok(Pulled::Bytes(q6.clone())))
                .is_err(),
            "a scale not finite"
        );
    }

    /// **A plane's runs are its whole transform there**: a 40-row half-precision product of 40 columns padded to 48
    /// rows of 64, arriving as half precision, `bfloat16` or `f32` rows, and the same plane kept as `f32` values, give in
    /// runs of 16, 16 and 8 rows (and in one run) the bytes the whole road writes at each run's place; a 40-row `Q6_K`
    /// word table gives its groups in runs of 32 and 8 rows. A run that begins inside a tile or a group is refused.
    ///
    /// **Mutation.** Place a run's tiles at its first row times the file's columns rather than the padded width: the
    /// second run lands short of its tiles; widen `bfloat16` as a half: the runs differ from the whole.
    #[test]
    fn a_planes_runs_are_its_whole_transform_there() {
        // 40 rows padded to 64: past the last real tile a whole tile of padding, which the run ending the matrix carries
        let (rows, columns, padded_rows, k) = (40_usize, 40_usize, 64_usize, 64_usize);
        let values: Vec<f32> = (0..rows * columns)
            .map(|i| ((i * 37) % 101) as f32 / 16.0 - 3.0)
            .collect();
        for stored in [PlaneStorage::F16, PlaneStorage::Bf16, PlaneStorage::F32] {
            let arriving: Vec<u8> = match stored {
                PlaneStorage::F16 => half_of(&values).expect("halves"),
                PlaneStorage::Bf16 => values
                    .iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
                PlaneStorage::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            };
            let widened = stored.widened(&arriving);
            for (form, whole_length) in [
                (
                    WeightForm::F16Tiles {
                        rows: rows as u32,
                        padded_rows: padded_rows as u32,
                        k: k as u32,
                        columns: columns as u32,
                    },
                    f16_gemm::f16_tile_major_bytes(padded_rows, k),
                ),
                (
                    WeightForm::F32Rows {
                        rows: rows as u32,
                        columns: columns as u32,
                    },
                    rows * columns * 4,
                ),
            ] {
                let mut fill = WeightFill::default();
                fill.name_host("m", whole_length, (form, Pull::F32Matrix))
                    .expect("named");
                let (floats, half) = (widened.clone(), arriving.clone());
                fill.fill_with(&mut |_, _| {
                    Ok(
                        if stored == PlaneStorage::F16
                            && matches!(form, WeightForm::F16Tiles { .. })
                        {
                            Pulled::F16 {
                                bytes: half.clone(),
                                rows,
                                columns,
                            }
                        } else {
                            Pulled::Floats {
                                values: floats.clone(),
                                rows,
                                columns,
                            }
                        },
                    )
                })
                .expect("filled whole");
                let whole = host_bytes(&fill, "m").remove(0);
                let transform = UnitTransform {
                    layout: RowLayout::Plane(stored),
                    product: form,
                };
                let row = columns * stored.bytes();
                for cuts in [&[0, 16, 32, 40][..], &[0, 40][..]] {
                    for pair in cuts.windows(2) {
                        let (from, to) = (pair[0], pair[1]);
                        let placed = transform
                            .of_units((from * row) as u64, &arriving[from * row..to * row], None)
                            .expect("a run of whole units");
                        let (at, bytes) = placed.data.expect("bytes");
                        let at = at as usize;
                        assert_eq!(
                            *bytes,
                            whole[at..at + bytes.len()],
                            "{stored:?} {form:?} rows {from}..{to}"
                        );
                    }
                    // the runs placed through the fill come to the whole bytes, and the fill is whole
                    let mut runs = WeightFill::default();
                    runs.name_host("m", whole_length, (form, Pull::F32Matrix))
                        .expect("named");
                    assert!(
                        runs.lay_out(
                            "m",
                            RowLayout::Plane(stored),
                            &[2 * columns as u64, rows as u64 / 2]
                        )
                        .is_err(),
                        "a record of the same size and another shape"
                    );
                    runs.lay_out(
                        "m",
                        RowLayout::Plane(stored),
                        &[columns as u64, rows as u64],
                    )
                    .expect("laid out");
                    for pair in cuts.windows(2) {
                        let (from, to) = (pair[0], pair[1]);
                        runs.place("m", (from * row) as u64, &arriving[from * row..to * row])
                            .expect("placed");
                    }
                    runs.finish().expect("every destination whole");
                    assert_eq!(
                        host_bytes(&runs, "m")[0],
                        whole,
                        "{stored:?} {form:?} {cuts:?}"
                    );
                }
                assert!(
                    transform
                        .of_units(8 * row as u64, &arriving[8 * row..24 * row], None)
                        .is_err()
                        || matches!(form, WeightForm::F32Rows { .. }),
                    "{stored:?}: a run inside a tile"
                );
            }
        }

        let mut q6: Vec<u8> = (0..40 * 210).map(|i| (i * 53 + 5) as u8).collect();
        for block in q6.as_chunks_mut::<210>().0 {
            block[208..210].copy_from_slice(&0x3c00_u16.to_le_bytes());
        }
        let whole = gemma4_head::q6_k_interleave(&q6, 40, 256).expect("finite scales");
        let transform = UnitTransform {
            layout: RowLayout::Rows,
            product: WeightForm::Q6kInterleave { k: 256 },
        };
        for (from, to) in [(0, 32), (32, 40)] {
            let (at, bytes) = transform
                .of_units((from * 210) as u64, &q6[from * 210..to * 210], None)
                .expect("whole groups")
                .data
                .expect("bytes");
            assert_eq!(
                *bytes,
                whole[at as usize..at as usize + bytes.len()],
                "rows {from}..{to}"
            );
        }
        assert!(
            transform
                .of_units(16 * 210, &q6[16 * 210..40 * 210], None)
                .is_err(),
            "inside a group"
        );
        // through the fill: a short group that does not end the table is refused before it is written, and the table's
        // runs come to its whole bytes
        let mut runs = WeightFill::default();
        runs.name_host(
            "t",
            whole.len(),
            (WeightForm::Q6kInterleave { k: 256 }, Pull::Record),
        )
        .expect("named");
        assert!(
            runs.place("t", 0, &q6[..10 * 210]).is_err(),
            "a short group ahead of another"
        );
        runs.place("t", 0, &q6[..32 * 210]).expect("a whole group");
        runs.place("t", 32 * 210, &q6[32 * 210..])
            .expect("the short last group");
        runs.finish().expect("whole");
        assert_eq!(host_bytes(&runs, "t")[0], whole);

        // a half that is not finite is refused on both roads, whatever the plane arrives as
        let mut infinite = half_of(&values).expect("halves");
        infinite[2..4].copy_from_slice(&0x7c00_u16.to_le_bytes());
        let form = WeightForm::F16Tiles {
            rows: rows as u32,
            padded_rows: padded_rows as u32,
            k: k as u32,
            columns: columns as u32,
        };
        let transform = UnitTransform {
            layout: RowLayout::Plane(PlaneStorage::F16),
            product: form,
        };
        assert!(
            transform
                .of_units(0, &infinite[..16 * columns * 2], None)
                .is_err()
        );
        let mut fill = WeightFill::default();
        fill.name_host(
            "m",
            f16_gemm::f16_tile_major_bytes(padded_rows, k),
            (form, Pull::F32Matrix),
        )
        .expect("named");
        assert!(
            fill.fill_with(&mut |_, _| Ok(Pulled::F16 {
                bytes: infinite.clone(),
                rows,
                columns,
            }))
            .is_err()
        );
    }

    /// **An affine record's runs of groups are the encoder's affine form of its rows**: a 48-row MLX matrix of 256
    /// columns at 4 bits and groups of 64, written in the resident layout by the artifact's own writer, gives in runs of
    /// its four 32-row groups (the last half and the two of padding; and in one run) its codes tile-major and as rows, and its scales and biases a 32-element
    /// block, each at its run's first row, as the matrix's own codes, scales and biases define them.
    ///
    /// **Mutation.** Read a group's chunks in stored order rather than half-split: the codes differ; place a run's scales
    /// at its first row times the codes' row bytes: the second run's scales land elsewhere.
    #[test]
    fn an_affine_records_runs_are_its_rows_affine_form() {
        use tenta_execution_artifact::{
            AffineResident, AffineScaleEncoding, AffineSource, write_affine_resident,
        };
        let (rows, columns, bits, group) = (48_usize, 256_usize, 4_u32, 64_usize);
        let codes: Vec<u8> = (0..rows * columns)
            .map(|i| ((i / columns) * 7 + (i % columns) * 3) as u8 % 16)
            .collect();
        let per_row = columns / group;
        let scales: Vec<f32> = (0..rows * per_row).map(|i| 1.0 + i as f32 / 64.0).collect();
        let biases: Vec<f32> = scales.iter().map(|v| -v / 2.0).collect();
        // MLX packs a row's codes least significant bits first
        let words: Vec<u8> = codes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| pair[0] | (pair[1] << 4))
            .collect();
        let layout = AffineResident::new(bits, group).expect("a layout");
        let mut resident = vec![0_u8; layout.tensor_bytes(rows, columns).expect("bytes")];
        let floats = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        };
        write_affine_resident(
            &AffineSource {
                layout,
                rows,
                columns,
                words: &words,
                scales: &floats(&scales),
                biases: &floats(&biases),
                encoding: AffineScaleEncoding::F32,
            },
            &mut resident,
        )
        .expect("written");
        // the writer pads the rows to 128: four groups, the last two padding
        let step_bytes = layout.step_bytes() as u32;
        let group_bytes = 32 * (columns / 128) * layout.step_bytes();
        assert_eq!(resident.len(), 4 * group_bytes);
        for tiles in [false, true] {
            let transform = UnitTransform {
                layout: RowLayout::AffineGroups {
                    real_rows: rows as u64,
                    step_bytes,
                },
                product: WeightForm::Affine {
                    k: columns as u32,
                    tiles,
                },
            };
            let want_codes = if tiles {
                q8_gemm::q8_tile_major_repack(&codes, rows, columns)
            } else {
                codes.clone()
            };
            let (want_scales, want_biases) = (
                per_block(&scales, group as u32),
                per_block(&biases, group as u32),
            );
            for cuts in [&[0, 1, 2, 4][..], &[0, 4][..]] {
                for pair in cuts.windows(2) {
                    let placed = transform
                        .of_units(
                            (pair[0] * group_bytes) as u64,
                            &resident[pair[0] * group_bytes..pair[1] * group_bytes],
                            None,
                        )
                        .expect("whole groups");
                    for (which, part, want) in [
                        ("codes", placed.data, &want_codes),
                        ("scales", placed.scale, &want_scales),
                        ("biases", placed.bias, &want_biases),
                    ] {
                        let Some((at, bytes)) = part else {
                            assert!(pair[0] >= 2, "{which}: groups {pair:?} hold real rows");
                            continue;
                        };
                        assert_eq!(
                            *bytes,
                            want[at as usize..at as usize + bytes.len()],
                            "{which}, tiles {tiles}, groups {pair:?}"
                        );
                    }
                }
            }
            assert!(
                transform
                    .of_units(16, &resident[16..group_bytes + 16], None)
                    .is_err(),
                "inside a group"
            );
        }
    }

    /// **Interleaved groups come back to their real rows, then their repack**: an 80-row `Q6_K` matrix interleaved in
    /// three groups (the last padded by 16 rows) gives, group by group and in runs of groups, the repack of its rows,
    /// each at its first real row's place, the padding dropped.
    ///
    /// **Mutation.** Read a group's rows step-major as they lie: the bytes differ from the rows' repack.
    #[test]
    fn interleaved_groups_come_back_to_their_rows() {
        let product = WeightForm::Q6kTiles { k: 512 };
        let (step, steps, real) = (210_usize, 2_usize, 80_usize);
        let row = step * steps;
        let tensor = rows(row, real);
        // interleave by 32 rows, padding the last group with zero rows
        let groups = real.div_ceil(32);
        let mut stored = vec![0_u8; groups * 32 * row];
        for r in 0..real {
            let (g, i) = (r / 32, r % 32);
            for s in 0..steps {
                stored[g * 32 * row + (s * 32 + i) * step..][..step]
                    .copy_from_slice(&tensor[r * row + s * step..][..step]);
            }
        }
        let flat = UnitTransform {
            layout: RowLayout::Rows,
            product,
        };
        let whole = data(flat.of_units(0, &tensor, None).expect("the rows' repack")).1;
        let interleaved = UnitTransform {
            layout: RowLayout::Interleaved {
                real_rows: real as u64,
                stored_rows: real.div_ceil(32) as u64 * 32,
                unrelay: Unrelay::Same,
            },
            product,
        };
        let group = 32 * row;
        for (from, to) in [(0, 1), (1, 2), (2, 3), (0, 3), (1, 3)] {
            let (at, part) = data(
                interleaved
                    .of_units(
                        (from * group) as u64,
                        &stored[from * group..to * group],
                        None,
                    )
                    .expect("whole groups"),
            );
            let end = (to * 32).min(real) * row;
            assert_eq!(at as usize, from * 32 * row);
            assert_eq!(*part, whole[from * 32 * row..end], "groups {from}..{to}");
        }
        assert!(
            interleaved
                .of_units(row as u64, &stored[row..row + group], None)
                .is_err(),
            "off a group"
        );
    }

    /// **A fill on the card takes a destination's runs in order and nothing twice**: runs placed in order read back as
    /// the whole repack; a run given again, a run past a gap and a tensor read whole at another length are refused
    /// before anything is written; `finish` refuses a destination not whole and accepts one that is.
    ///
    /// **Mutation.** Drop the order check in `place`: the repeated run is accepted and `finish` counts it whole.
    #[test]
    #[ignore = "opens card 0"]
    fn a_fill_on_the_card_takes_runs_in_order_and_nothing_twice() {
        let card = crate::driver::Driver::load().unwrap().open(0).unwrap();
        let form = WeightForm::Q4kTiles { k: 512 };
        let row = 288;
        let tensor = rows(row, 64);
        let (_, whole) = data(
            UnitTransform {
                layout: RowLayout::Rows,
                product: form,
            }
            .of_units(0, &tensor, None)
            .expect("the whole repack"),
        );
        let buffer = crate::engine::held::weight_of(&card, tensor.len()).expect("a weight");
        let mut fill = WeightFill::default();
        fill.name("m", &buffer, (0, tensor.len()), (form, Pull::KQuantRows))
            .expect("named");
        fill.place("m", 0, &tensor[..32 * row])
            .expect("the first group");
        assert!(
            fill.place("m", 0, &tensor[..32 * row]).is_err(),
            "the same run again"
        );
        assert!(fill.finish().is_err(), "half placed");
        assert!(
            fill.place("m", 48 * row as u64, &tensor[48 * row..])
                .is_err(),
            "past a gap"
        );
        fill.place("m", 32 * row as u64, &tensor[32 * row..])
            .expect("the rest");
        fill.finish().expect("whole");
        let mut back = vec![0_u8; tensor.len()];
        buffer.read(&mut back).expect("read back");
        assert_eq!(back, *whole);
        // a tensor read whole at another length is refused before it is written
        struct Short;
        impl WeightSource for Short {
            fn scalar(&mut self, _name: &str) -> R<Option<f32>> {
                Ok(None)
            }
            fn mxfp4(&mut self, name: &str) -> R<crate::engine::Mxfp4Weight> {
                Err(EngineError(format!("{name}: none")))
            }
            fn bf16(&mut self, name: &str) -> R<Vec<u8>> {
                Err(EngineError(format!("{name}: none")))
            }
            fn f32s(&mut self, name: &str) -> R<Vec<u8>> {
                Err(EngineError(format!("{name}: none")))
            }
            fn kquant(&mut self, _name: &str) -> R<crate::engine::KQuantWeight> {
                Ok(crate::engine::KQuantWeight {
                    raw: vec![0; 32 * 288],
                    k: 512,
                    n: 32,
                })
            }
        }
        let other = crate::engine::held::weight_of(&card, tensor.len()).expect("a weight");
        let mut fill = WeightFill::default();
        fill.name("m", &other, (0, tensor.len()), (form, Pull::KQuantRows))
            .expect("named");
        assert!(fill.fill_from(&mut Short).is_err());
        assert_eq!(fill.destinations["m"][0].placed, (0, 0), "nothing written");
    }

    /// **A `BF16` tile-major matrix short of a tile fills a destination of its padded rows, run by run and whole**
    /// (the Stream engine's 260-row `hc_ffn_down_inject`, 272 rows on the card): 20 rows placed as their first 16 and
    /// their last 4 read back as the 32 rows' repack of the 20 and 12 zero rows, and so does the tensor pulled whole;
    /// a destination named at the 20 rows' bytes refuses the padded last run and the padded whole.
    ///
    /// **Mutation.** Name the destination at `n * k * 2` (the Stream engine's `bf16` before the review of e840da6df):
    /// the last run and the whole pull are refused.
    #[test]
    #[ignore = "opens card 0"]
    fn a_bf16_tile_matrix_short_of_a_tile_fills_its_padded_destination() {
        let card = crate::driver::Driver::load().unwrap().open(0).unwrap();
        let k = 256_u32;
        let form = WeightForm::Bf16Tiles { k };
        let row = k as usize * 2;
        let tensor = rows(row, 20);
        let mut padded = tensor.clone();
        padded.resize(32 * row, 0);
        let whole = bf16_gemm::bf16_tile_major_repack(&padded, 32, k as usize);
        let buffer = crate::engine::held::weight_of(&card, padded.len()).expect("a weight");
        let mut fill = WeightFill::default();
        fill.name("m", &buffer, (0, padded.len()), (form, Pull::Bf16))
            .expect("named");
        fill.place("m", 0, &tensor[..16 * row]).expect("a tile");
        fill.place("m", 16 * row as u64, &tensor[16 * row..])
            .expect("the last rows, padded");
        fill.finish().expect("whole");
        let mut back = vec![0_u8; padded.len()];
        buffer.read(&mut back).expect("read back");
        assert_eq!(back, whole);
        let short = crate::engine::held::weight_of(&card, tensor.len()).expect("a weight");
        let mut fill = WeightFill::default();
        fill.name("m", &short, (0, tensor.len()), (form, Pull::Bf16))
            .expect("named");
        fill.place("m", 0, &tensor[..16 * row]).expect("a tile");
        assert!(
            fill.place("m", 16 * row as u64, &tensor[16 * row..])
                .is_err(),
            "the padded last run past the 20 rows' bytes"
        );
        struct Rows(Vec<u8>);
        impl WeightSource for Rows {
            fn scalar(&mut self, _name: &str) -> R<Option<f32>> {
                Ok(None)
            }
            fn mxfp4(&mut self, name: &str) -> R<crate::engine::Mxfp4Weight> {
                Err(EngineError(format!("{name}: none")))
            }
            fn bf16(&mut self, _name: &str) -> R<Vec<u8>> {
                Ok(self.0.clone())
            }
            fn f32s(&mut self, name: &str) -> R<Vec<u8>> {
                Err(EngineError(format!("{name}: none")))
            }
            fn kquant(&mut self, name: &str) -> R<crate::engine::KQuantWeight> {
                Err(EngineError(format!("{name}: none")))
            }
        }
        let pulled = crate::engine::held::weight_of(&card, padded.len()).expect("a weight");
        let mut fill = WeightFill::default();
        fill.name("m", &pulled, (0, padded.len()), (form, Pull::Bf16))
            .expect("named");
        fill.fill_from(&mut Rows(tensor.clone()))
            .expect("the whole, padded");
        pulled.read(&mut back).expect("read back");
        assert_eq!(back, whole);
        let mut fill = WeightFill::default();
        fill.name("m", &short, (0, tensor.len()), (form, Pull::Bf16))
            .expect("named");
        assert!(
            fill.fill_from(&mut Rows(tensor.clone())).is_err(),
            "the padded whole past the 20 rows' bytes"
        );
    }

    /// **A `BF16` row's load-time copy is the shared encoder's `Q8_0` blocks laid as the half-scale tiles** (plan role
    /// 26): [`WeightForm::Q8CopyTiles`] of 32 rows of 256 values answers [`WeightForm::Q8HalfTiles`] of the rows' blocks
    /// by `tenta_quant::encode_q8_0_block`, and a weight that is not finite is refused.
    ///
    /// **Mutation.** Encode each block's codes over the `f16` scale, or keep a row's blocks in another order: this fails.
    #[test]
    fn a_copy_is_the_shared_encoders_blocks_as_half_scale_tiles() {
        let (count, k) = (32_usize, 256_usize);
        let values: Vec<f32> = (0..count * k)
            .map(|i| {
                ((i * 7919 % 2003) as f32 - 1001.0) * 1.0e-4 * if i % 97 == 5 { 50.0 } else { 1.0 }
            })
            .collect();
        let bf16: Vec<u8> = values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let blocks: Vec<u8> = bf16
            .as_chunks::<64>()
            .0
            .iter()
            .flat_map(|group| {
                let mut block = [0_f32; 32];
                for (value, pair) in block.iter_mut().zip(group.as_chunks::<2>().0) {
                    *value = f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16);
                }
                tenta_quant::encode_q8_0_block(&block).expect("finite")
            })
            .collect();
        let k32 = u32::try_from(k).expect("k");
        let copied = WeightForm::Q8CopyTiles { k: k32 }
            .of_rows(Cow::Borrowed(&bf16), count)
            .expect("copied");
        let half = WeightForm::Q8HalfTiles { k: k32 }
            .of_rows(Cow::Borrowed(&blocks), count)
            .expect("split");
        assert_eq!(copied, half);
        let mut bad = bf16.clone();
        bad[2..4].copy_from_slice(&0x7fc0_u16.to_le_bytes());
        assert!(
            WeightForm::Q8CopyTiles { k: k32 }
                .of_rows(Cow::Borrowed(&bad), count)
                .is_err()
        );
    }
}
