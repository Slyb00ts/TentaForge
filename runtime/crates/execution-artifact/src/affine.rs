// =============================================================================
// File: affine.rs
// Description: The MLX affine resident layout of the ADR-0016 amendment of 2026-10-07: the geometry of one step, the exact transcode into it from an MLX affine weight and from GGUF Q4_1 and Q5_1 blocks, and the engine's own reading of a resident row.
// Example: let written = write_affine_resident(&AffineSource { layout, rows, columns, words, scales, biases, encoding }, &mut destination)?;
// =============================================================================

//! **What the layout is** (`decisions/ADR-0016-amendment-2026-10-07-mlx-affine-resident.md`). A row is cut into steps of
//! [`AFFINE_STEP_COLUMNS`] columns. A step is a header — one `(scale, bias)` pair per group, in
//! column order, in the layout's header width ([`AffineResident::header`]: `f32` by default, or the
//! release's own `BF16` or `F16` where a backend keeps the release's width) — followed by the step's
//! codes at their stored width. The codes of eight
//! consecutive columns are a *chunk*: exactly `bits` bytes of MLX's own little-endian bit stream,
//! copied unchanged. A step holds its even chunks before its odd ones, so each half of a gfx1201
//! wave reads one contiguous run of `8 · bits` bytes. Rows are interleaved in groups of
//! [`INTERLEAVE_ROWS`] and padded to [`AFFINE_ROW_PADDING`] with `0x00`, which reads as scale and
//! bias `+0`.
//!
//! **Exact.** Every byte of code is copied, never decoded and re-encoded; F16 and BF16 scales and
//! biases widen to `f32` exactly under an `f32` header and are copied as stored under a header of
//! their own width (a header narrower than the release's is refused, never rounded). A value read back is `fma(s, q, b)` in `f32`, which is MLX's
//! affine value correctly rounded and, for a GGUF `Q4_1` or `Q5_1` source, the registry's.

use super::{ExecutionArtifactRefusal, ExecutionArtifactResult, INTERLEAVE_ROWS, refusal};

/// Columns one step of the affine layout covers: the largest MLX group, so a step holds a whole
/// number of groups at every group size.
pub const AFFINE_STEP_COLUMNS: usize = 128;

/// Columns one chunk of codes covers: eight codes are exactly `bits` bytes at every width.
pub const AFFINE_CHUNK_COLUMNS: usize = 8;

/// The rows a resident affine tensor is padded to: what one workgroup of the wide products answers.
pub const AFFINE_ROW_PADDING: usize = 128;

/// Bytes one GGUF `Q4_1` block of 32 occupies: `d`, `m`, then sixteen bytes of nibbles.
pub const GGUF_Q4_1_BLOCK_BYTES: usize = 20;

/// Bytes one GGUF `Q5_1` block of 32 occupies: `d`, `m`, the fifth bits, then the nibbles.
pub const GGUF_Q5_1_BLOCK_BYTES: usize = 24;

/// The group a GGUF `Q4_1` or `Q5_1` block is.
const GGUF_LEGACY_GROUP: usize = 32;

/// The bit widths MLX's affine quantization has, in the order the profile rows list them.
pub const AFFINE_BITS: [u32; 6] = [2, 3, 4, 5, 6, 8];

/// The group sizes it has, in the order the profile rows list them within one width.
pub const AFFINE_GROUPS: [usize; 3] = [32, 64, 128];

fn invalid(message: String) -> ExecutionArtifactRefusal {
    ExecutionArtifactRefusal::Invalid { message }
}

/// **One affine quantization's resident geometry**: bits a code and values a group, as MLX
/// defines them, and the step that follows from them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineResident {
    bits: u32,
    group: usize,
    header: AffineScaleEncoding,
}

impl AffineResident {
    /// The layout of `bits` a code at `group` values a scale, its pairs `f32`, refused outside MLX's own settings.
    pub fn new(bits: u32, group: usize) -> ExecutionArtifactResult<Self> {
        if !AFFINE_BITS.contains(&bits) || !AFFINE_GROUPS.contains(&group) {
            return Err(invalid(format!(
                "an affine quantization of {bits} bits at group {group} has no resident layout"
            )));
        }
        Ok(Self {
            bits,
            group,
            header: AffineScaleEncoding::F32,
        })
    }

    /// **The same setting with its pairs kept in `header`**: `F32` (every pair widened exactly), or a release's own
    /// `BF16` or `F16` (its pairs copied as stored; only a release in that encoding is written into it).
    #[must_use]
    pub const fn with_header(self, header: AffineScaleEncoding) -> Self {
        Self { header, ..self }
    }

    /// The encoding a step's `(scale, bias)` pairs are kept in.
    #[must_use]
    pub const fn header(self) -> AffineScaleEncoding {
        self.header
    }

    #[must_use]
    pub const fn bits(self) -> u32 {
        self.bits
    }

    #[must_use]
    pub const fn group(self) -> usize {
        self.group
    }

    /// **The group as the kernels take it**: `log2(group / 32)`, so 0, 1 or 2.
    #[must_use]
    pub const fn group_shift(self) -> u32 {
        (self.group / 32).trailing_zeros()
    }

    /// Bytes of `(scale, bias)` pairs at the head of a step: two values of the header's width a group.
    #[must_use]
    pub const fn header_bytes(self) -> usize {
        2 * self.header.width() * (AFFINE_STEP_COLUMNS / self.group)
    }

    /// Bytes of codes in a step: 128 codes of `bits`.
    #[must_use]
    pub const fn code_bytes(self) -> usize {
        AFFINE_STEP_COLUMNS * self.bits as usize / 8
    }

    /// Bytes one row's step occupies.
    #[must_use]
    pub const fn step_bytes(self) -> usize {
        self.header_bytes() + self.code_bytes()
    }

    /// Steps across a row of `columns`, refused unless the columns are whole steps.
    pub fn steps(self, columns: usize) -> ExecutionArtifactResult<usize> {
        if columns == 0 || !columns.is_multiple_of(AFFINE_STEP_COLUMNS) {
            return Err(invalid(format!(
                "an affine row of {columns} columns is not a whole number of \
                 {AFFINE_STEP_COLUMNS}-column steps"
            )));
        }
        Ok(columns / AFFINE_STEP_COLUMNS)
    }

    /// Bytes a resident tensor of `rows` real rows and `columns` occupies, its padding rows
    /// included.
    pub fn tensor_bytes(self, rows: usize, columns: usize) -> ExecutionArtifactResult<usize> {
        let steps = self.steps(columns)?;
        affine_padded_rows(rows)?
            .checked_mul(steps)
            .and_then(|value| value.checked_mul(self.step_bytes()))
            .ok_or_else(|| refusal("affine tensor length overflows"))
    }

    /// **Where one row's step begins**: ADR-0016's interleaved address with the step as its block.
    pub fn step_offset(
        self,
        row: usize,
        step: usize,
        steps: usize,
    ) -> ExecutionArtifactResult<usize> {
        let block = self.step_bytes();
        (row / INTERLEAVE_ROWS)
            .checked_mul(steps)
            .and_then(|value| value.checked_mul(INTERLEAVE_ROWS))
            .and_then(|value| value.checked_mul(block))
            .and_then(|group| {
                step.checked_mul(INTERLEAVE_ROWS)
                    .and_then(|value| value.checked_mul(block))
                    .and_then(|column| group.checked_add(column))
            })
            .and_then(|value| value.checked_add((row % INTERLEAVE_ROWS) * block))
            .ok_or_else(|| refusal("affine step offset overflows"))
    }

    /// **Where chunk `chunk` of a step sits among the step's codes**, in bytes from the first
    /// code: the even chunks first, then the odd ones.
    #[must_use]
    pub const fn chunk_offset(self, chunk: usize) -> usize {
        ((chunk % 2) * (AFFINE_STEP_COLUMNS / AFFINE_CHUNK_COLUMNS / 2) + chunk / 2)
            * self.bits as usize
    }
}

/// `rows` rounded up to [`AFFINE_ROW_PADDING`].
pub fn affine_padded_rows(rows: usize) -> ExecutionArtifactResult<usize> {
    if rows == 0 {
        return Err(refusal("an affine tensor has no rows"));
    }
    rows.checked_next_multiple_of(AFFINE_ROW_PADDING)
        .ok_or_else(|| refusal("affine row count overflows"))
}

/// The dtype an MLX file carries its scales and biases in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineScaleEncoding {
    F16,
    Bf16,
    F32,
}

impl AffineScaleEncoding {
    /// Bytes one scale or bias takes.
    #[must_use]
    pub const fn width(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }

    /// **The stored scale or bias at `at` as `f32` bits**, exactly: a BF16 is the top half of an
    /// `f32`, and every F16 — subnormal, infinity and NaN payload included — is an `f32` too.
    fn widen(self, bytes: &[u8], at: usize) -> ExecutionArtifactResult<u32> {
        Ok(match self {
            Self::F32 => word(bytes, at)?,
            Self::Bf16 => u32::from(half(bytes, at)?) << 16,
            Self::F16 => f16_to_f32_bits(half(bytes, at)?),
        })
    }

    /// **The stored scale or bias at `at` as a header of `header` keeps it**: widened to `f32` bits under an `F32`
    /// header, its own bits under a header of its own encoding; any other header is refused (never rounded).
    fn kept(self, header: Self, bytes: &[u8], at: usize) -> ExecutionArtifactResult<u32> {
        match header {
            Self::F32 => self.widen(bytes, at),
            _ if header == self => Ok(u32::from(half(bytes, at)?)),
            _ => Err(invalid(format!(
                "an affine release's {self:?} scales cannot be kept in a {header:?} header"
            ))),
        }
    }

    /// **The `f32` value of one stored scale or bias** of this encoding, `value` its bits (a half in the low sixteen),
    /// widened exactly.
    #[must_use]
    pub fn value(self, value: u32) -> f32 {
        f32::from_bits(match self {
            Self::F32 => value,
            Self::Bf16 => value << 16,
            Self::F16 => f16_to_f32_bits(value as u16),
        })
    }
}

/// The bytes `at .. at + length` of `bytes`, refused when they are not all there.
fn span(bytes: &[u8], at: usize, length: usize) -> ExecutionArtifactResult<&[u8]> {
    at.checked_add(length)
        .and_then(|end| bytes.get(at..end))
        .ok_or_else(|| refusal("an affine span is out of bounds"))
}

fn span_mut(bytes: &mut [u8], at: usize, length: usize) -> ExecutionArtifactResult<&mut [u8]> {
    at.checked_add(length)
        .and_then(|end| bytes.get_mut(at..end))
        .ok_or_else(|| refusal("an affine span is out of bounds"))
}

fn half(bytes: &[u8], at: usize) -> ExecutionArtifactResult<u16> {
    let pair = <[u8; 2]>::try_from(span(bytes, at, 2)?)
        .map_err(|_| refusal("an affine half is out of bounds"))?;
    Ok(u16::from_le_bytes(pair))
}

fn word(bytes: &[u8], at: usize) -> ExecutionArtifactResult<u32> {
    let quad = <[u8; 4]>::try_from(span(bytes, at, 4)?)
        .map_err(|_| refusal("an affine word is out of bounds"))?;
    Ok(u32::from_le_bytes(quad))
}

/// An F16 bit pattern as the `f32` bit pattern of the same number.
fn f16_to_f32_bits(half: u16) -> u32 {
    let sign = u32::from(half >> 15) << 31;
    let exponent = u32::from((half >> 10) & 0x1f);
    let mantissa = u32::from(half & 0x3ff);
    match (exponent, mantissa) {
        (0, 0) => sign,
        (0, _) => {
            // a subnormal half: shift its leading one up to the implicit position
            let shift = mantissa.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | (((mantissa << shift) & 0x3ff) << 13)
        }
        (0x1f, _) => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 112) << 23) | (mantissa << 13),
    }
}

/// **An MLX affine weight as the file stores it**: the codes as the `u32` words' little-endian
/// bytes, `rows · columns · bits / 8` of them, and one scale and one bias a group of a row in
/// `encoding`.
#[derive(Clone, Copy, Debug)]
pub struct AffineSource<'a> {
    pub layout: AffineResident,
    pub rows: usize,
    pub columns: usize,
    pub words: &'a [u8],
    pub scales: &'a [u8],
    pub biases: &'a [u8],
    pub encoding: AffineScaleEncoding,
}

/// **Writes an MLX affine weight into the resident layout**, padding rows included, and answers
/// the bytes written, which is `destination.len()`. `destination` must be
/// [`AffineResident::tensor_bytes`] long.
pub fn write_affine_resident(
    source: &AffineSource<'_>,
    destination: &mut [u8],
) -> ExecutionArtifactResult<usize> {
    let layout = source.layout;
    let steps = layout.steps(source.columns)?;
    let row_bytes = row_code_bytes(layout.bits(), source.columns)?;
    let pair_bytes = row_pair_bytes(source)?;
    let expected = |per_row: usize, what: &str, found: usize| {
        let needed = source
            .rows
            .checked_mul(per_row)
            .ok_or_else(|| refusal("affine source length overflows"))?;
        if needed == found {
            Ok(())
        } else {
            Err(invalid(format!(
                "{} rows of {} columns need {needed} bytes of {what}, not {found}",
                source.rows, source.columns
            )))
        }
    };
    expected(row_bytes, "codes", source.words.len())?;
    expected(pair_bytes, "scales", source.scales.len())?;
    expected(pair_bytes, "biases", source.biases.len())?;
    prepare(layout, source.rows, source.columns, destination)?;
    place_rows(source, steps, destination)?;
    Ok(destination.len())
}

/// **Writes one interleave group of an MLX affine weight**: `source` holds the group's real rows —
/// at most [`INTERLEAVE_ROWS`], the first of them a multiple of it in the whole tensor — and
/// `destination` is the group's `INTERLEAVE_ROWS · steps · step_bytes` bytes, which the rows the
/// group does not have keep as the padding byte. The bytes are exactly those
/// [`write_affine_resident`] writes for the same rows, so a tensor can be streamed a group at a
/// time.
pub fn write_affine_resident_group(
    source: &AffineSource<'_>,
    destination: &mut [u8],
) -> ExecutionArtifactResult<usize> {
    let layout = source.layout;
    let steps = layout.steps(source.columns)?;
    let row_bytes = row_code_bytes(layout.bits(), source.columns)?;
    let pair_bytes = row_pair_bytes(source)?;
    let declared = INTERLEAVE_ROWS
        .checked_mul(steps)
        .and_then(|value| value.checked_mul(layout.step_bytes()))
        .ok_or_else(|| refusal("affine group length overflows"))?;
    if source.rows == 0
        || source.rows > INTERLEAVE_ROWS
        || destination.len() != declared
        || Some(source.words.len()) != source.rows.checked_mul(row_bytes)
        || Some(source.scales.len()) != source.rows.checked_mul(pair_bytes)
        || Some(source.biases.len()) != source.rows.checked_mul(pair_bytes)
    {
        return Err(invalid(format!(
            "an affine group of {} rows of {} columns does not fit {} destination bytes",
            source.rows,
            source.columns,
            destination.len()
        )));
    }
    destination.fill(0x00);
    place_rows(source, steps, destination)?;
    Ok(destination.len())
}

/// Every row of `source` into its steps, rows numbered from zero.
fn place_rows(
    source: &AffineSource<'_>,
    steps: usize,
    destination: &mut [u8],
) -> ExecutionArtifactResult<()> {
    let layout = source.layout;
    let row_bytes = row_code_bytes(layout.bits(), source.columns)?;
    let pair_bytes = row_pair_bytes(source)?;
    let groups = source.columns / layout.group();
    let width = source.encoding.width();
    let mut pairs = Vec::with_capacity(2 * groups);
    for row in 0..source.rows {
        pairs.clear();
        // the callers held `rows · row_bytes` and `rows · pair_bytes` to the slices, so these
        // products are within them; checked all the same
        let first_pair = row
            .checked_mul(pair_bytes)
            .ok_or_else(|| refusal("affine scale offset overflows"))?;
        for group in 0..groups {
            let at = first_pair + group * width;
            pairs.push(source.encoding.kept(layout.header(), source.scales, at)?);
            pairs.push(source.encoding.kept(layout.header(), source.biases, at)?);
        }
        let first_code = row
            .checked_mul(row_bytes)
            .ok_or_else(|| refusal("affine code offset overflows"))?;
        let stream = span(source.words, first_code, row_bytes)?;
        place_row(layout, steps, row, stream, &pairs, destination)?;
    }
    Ok(())
}

/// **Writes GGUF `Q4_1` blocks into the resident layout at 4 bits, group 32**: each block's `d` and
/// `m` widened to the group's scale and bias, its codes `q_j = qs[j] & 15` and
/// `q_(j+16) = qs[j] >> 4` re-packed into MLX's stream order.
pub fn write_q4_1_resident(
    rows: usize,
    columns: usize,
    blocks: &[u8],
    destination: &mut [u8],
) -> ExecutionArtifactResult<usize> {
    write_block_affine_resident(4, GGUF_Q4_1_BLOCK_BYTES, rows, columns, blocks, destination)
}

/// **Writes GGUF `Q5_1` blocks into the resident layout at 5 bits, group 32**: as `Q4_1`, with the
/// fifth bit of `q_j` read from bit `j` of the block's little-endian `qh` word.
pub fn write_q5_1_resident(
    rows: usize,
    columns: usize,
    blocks: &[u8],
    destination: &mut [u8],
) -> ExecutionArtifactResult<usize> {
    write_block_affine_resident(5, GGUF_Q5_1_BLOCK_BYTES, rows, columns, blocks, destination)
}

fn write_block_affine_resident(
    bits: u32,
    block_bytes: usize,
    rows: usize,
    columns: usize,
    blocks: &[u8],
    destination: &mut [u8],
) -> ExecutionArtifactResult<usize> {
    let layout = AffineResident::new(bits, GGUF_LEGACY_GROUP)?;
    let steps = layout.steps(columns)?;
    let per_row = columns / GGUF_LEGACY_GROUP;
    let needed = rows
        .checked_mul(per_row)
        .and_then(|value| value.checked_mul(block_bytes))
        .ok_or_else(|| refusal("legacy source length overflows"))?;
    if blocks.len() != needed {
        return Err(invalid(format!(
            "{rows} rows of {columns} columns need {needed} bytes of {bits}-bit blocks, not {}",
            blocks.len()
        )));
    }
    prepare(layout, rows, columns, destination)?;
    // The nibbles follow `d` and `m`, and in `Q5_1` the word of fifth bits too.
    let nibbles_at = if bits == 5 { 8 } else { 4 };
    let mut pairs = Vec::with_capacity(2 * per_row);
    let mut codes = Vec::with_capacity(columns);
    let mut stream = vec![0_u8; row_code_bytes(bits, columns)?];
    for row in 0..rows {
        pairs.clear();
        codes.clear();
        for group in 0..per_row {
            // within `needed`, which was checked above
            let block = span(blocks, (row * per_row + group) * block_bytes, block_bytes)?;
            pairs.push(f16_to_f32_bits(half(block, 0)?));
            pairs.push(f16_to_f32_bits(half(block, 2)?));
            let high = if bits == 5 { word(block, 4)? } else { 0 };
            let nibbles = span(block, nibbles_at, 16)?;
            let fifth = |at: usize| ((high >> at) & 1) << 4;
            let low = nibbles
                .iter()
                .enumerate()
                .map(|(j, byte)| u32::from(byte & 15) | fifth(j));
            let upper = nibbles
                .iter()
                .enumerate()
                .map(|(j, byte)| u32::from(byte >> 4) | fifth(j + 16));
            codes.extend(low.chain(upper));
        }
        pack_stream(&codes, bits, &mut stream)?;
        place_row(layout, steps, row, &stream, &pairs, destination)?;
    }
    Ok(destination.len())
}

/// Bytes of codes one row of `columns` holds at `bits`, refused on overflow (MLX review N-3:
/// `columns` is the caller's).
fn row_code_bytes(bits: u32, columns: usize) -> ExecutionArtifactResult<usize> {
    columns
        .checked_mul(bits as usize)
        .map(|row_bits| row_bits / 8)
        .ok_or_else(|| refusal("affine row length overflows"))
}

/// Bytes of scales (or of biases) one row of `source` holds, refused on overflow.
fn row_pair_bytes(source: &AffineSource<'_>) -> ExecutionArtifactResult<usize> {
    (source.columns / source.layout.group())
        .checked_mul(source.encoding.width())
        .ok_or_else(|| refusal("affine scale row length overflows"))
}

/// **Codes into one MLX bit stream**: code `k` at bits `k · bits` onwards, least significant bit
/// first, as MLX's `affine_quantize` lays a row.
fn pack_stream(codes: &[u32], bits: u32, stream: &mut [u8]) -> ExecutionArtifactResult<()> {
    stream.fill(0);
    let mask = (1_u32 << bits) - 1;
    for (index, code) in codes.iter().enumerate() {
        let bit = index * bits as usize;
        let wide = (code & mask) << (bit % 8);
        for (offset, byte) in
            span_mut(stream, bit / 8, 2.min(stream.len().saturating_sub(bit / 8)))?
                .iter_mut()
                .enumerate()
        {
            *byte |= (wide >> (8 * offset)) as u8;
        }
    }
    Ok(())
}

/// Checks the destination's length and fills it with the padding byte, so every byte a real row
/// does not write — the padding rows — reads as scale and bias `+0`.
fn prepare(
    layout: AffineResident,
    rows: usize,
    columns: usize,
    destination: &mut [u8],
) -> ExecutionArtifactResult<()> {
    let declared = layout.tensor_bytes(rows, columns)?;
    if destination.len() != declared {
        return Err(invalid(format!(
            "an affine destination of {} bytes for a layout declaring {declared}",
            destination.len()
        )));
    }
    destination.fill(0x00);
    Ok(())
}

/// **One row into its steps**: each step's `(scale, bias)` pairs, then its chunks of `stream` —
/// the row's MLX bit stream — each copied whole to its place in the half-split order.
fn place_row(
    layout: AffineResident,
    steps: usize,
    row: usize,
    stream: &[u8],
    pairs: &[u32],
    destination: &mut [u8],
) -> ExecutionArtifactResult<()> {
    let bits = layout.bits() as usize;
    let per_step = 2 * AFFINE_STEP_COLUMNS / layout.group();
    let chunks = AFFINE_STEP_COLUMNS / AFFINE_CHUNK_COLUMNS;
    for step in 0..steps {
        let at = layout.step_offset(row, step, steps)?;
        let target = span_mut(destination, at, layout.step_bytes())?;
        let own = pairs
            .get(step * per_step..(step + 1) * per_step)
            .ok_or_else(|| refusal("an affine row has fewer pairs than steps"))?;
        let width = layout.header().width();
        for (slot, pair) in own.iter().enumerate() {
            let kept = pair.to_le_bytes();
            span_mut(target, width * slot, width)?.copy_from_slice(span(&kept, 0, width)?);
        }
        for chunk in 0..chunks {
            let run = span(stream, (step * chunks + chunk) * bits, bits)?;
            let to = layout.header_bytes() + layout.chunk_offset(chunk);
            span_mut(target, to, bits)?.copy_from_slice(run);
        }
    }
    Ok(())
}

/// **The engine's reading of one resident row**: each value `fma(s, q, b)` in `f32` from the
/// step's own header and the chunk its column is stored in. What the products and the gather
/// compute, on the host.
pub fn read_affine_resident_row(
    layout: AffineResident,
    resident: &[u8],
    row: usize,
    columns: usize,
) -> ExecutionArtifactResult<Vec<f32>> {
    let steps = layout.steps(columns)?;
    let bits = layout.bits() as usize;
    let mask = (1_u32 << bits) - 1;
    let mut values = Vec::with_capacity(columns);
    for step in 0..steps {
        let source = span(
            resident,
            layout.step_offset(row, step, steps)?,
            layout.step_bytes(),
        )?;
        let codes = span(source, layout.header_bytes(), layout.code_bytes())?;
        for column in 0..AFFINE_STEP_COLUMNS {
            let bit = (column % AFFINE_CHUNK_COLUMNS) * bits;
            let start = layout.chunk_offset(column / AFFINE_CHUNK_COLUMNS) + bit / 8;
            // a code of at most eight bits starting inside a byte reaches at most into the next
            let reach = 2.min(codes.len().saturating_sub(start));
            let window = span(codes, start, reach)?
                .iter()
                .enumerate()
                .fold(0_u32, |window, (index, byte)| {
                    window | u32::from(*byte) << (8 * index)
                });
            let code = (window >> (bit % 8)) & mask;
            let group = column / layout.group();
            let width = layout.header().width();
            let slot = |at: usize| -> ExecutionArtifactResult<f32> {
                let value = if width == 4 {
                    word(source, at)?
                } else {
                    u32::from(half(source, at)?)
                };
                Ok(layout.header().value(value))
            };
            let scale = slot(2 * width * group)?;
            let bias = slot(2 * width * group + width)?;
            values.push(scale.mul_add(code as f32, bias));
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic byte stream for codes and scales.
    fn pattern(length: usize, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
        (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect()
    }

    /// **Every setting's step has the size the amendment's table gives**, and the group shift the
    /// kernels take is `log2(group / 32)`.
    #[test]
    fn every_setting_has_the_amendments_step() {
        let table = [
            (2_u32, [64_usize, 48, 40]),
            (3, [80, 64, 56]),
            (4, [96, 80, 72]),
            (5, [112, 96, 88]),
            (6, [128, 112, 104]),
            (8, [160, 144, 136]),
        ];
        for (bits, steps) in table {
            for (index, group) in [32_usize, 64, 128].into_iter().enumerate() {
                let layout = AffineResident::new(bits, group).expect("an MLX setting");
                assert_eq!(
                    layout.step_bytes(),
                    steps[index],
                    "{bits} bits, group {group}"
                );
                assert_eq!(layout.group_shift(), index as u32);
                assert_eq!(layout.step_bytes() % 8, 0);
            }
        }
        assert!(AffineResident::new(7, 64).is_err());
        assert!(AffineResident::new(4, 16).is_err());
    }

    /// **Every chunk lands where the half-split order puts it and nowhere else**: the sixteen
    /// chunk offsets of a step are its sixteen `bits`-byte runs, each once, the even chunks first.
    #[test]
    fn the_chunks_of_a_step_tile_its_codes_once() {
        for bits in [2_u32, 3, 4, 5, 6, 8] {
            let layout = AffineResident::new(bits, 64).expect("an MLX setting");
            let mut offsets: Vec<usize> = (0..16).map(|chunk| layout.chunk_offset(chunk)).collect();
            assert_eq!(offsets[0], 0);
            assert_eq!(
                offsets[1],
                8 * bits as usize,
                "the odd chunks follow the even ones"
            );
            assert_eq!(offsets[2], bits as usize);
            offsets.sort_unstable();
            let expected: Vec<usize> = (0..16).map(|run| run * bits as usize).collect();
            assert_eq!(offsets, expected, "{bits} bits");
        }
    }

    /// **The transcode and the reading are each other's inverse on every code and every pair**:
    /// a row's values read back are `fma(scale, q, bias)` of the codes written into the source
    /// stream, at every width and dtype, with the padding rows reading `+0`.
    ///
    /// Mutation caught: copying a chunk from the wrong run of the source stream, placing a pair in
    /// another group's slot, or reading a code from the wrong bit of its chunk. (The chunk order
    /// itself is pinned by the test above, and the widening by the one below; the backend's tests
    /// hold all of it to `tenta_reference::mlx` and to the registry.)
    #[test]
    fn a_row_written_reads_back_as_its_codes_scaled() {
        for bits in [2_u32, 3, 4, 5, 6, 8] {
            for group in [32_usize, 64, 128] {
                for encoding in [
                    AffineScaleEncoding::F16,
                    AffineScaleEncoding::Bf16,
                    AffineScaleEncoding::F32,
                ] {
                    // the pairs widened to `f32`, and kept in the release's own width (a half header of
                    // the other half encoding refused)
                    let wide = AffineResident::new(bits, group).expect("a setting");
                    let own = wide.with_header(encoding);
                    let (rows, columns) = (33_usize, 256_usize);
                    let codes: Vec<u32> = (0..rows * columns)
                        .map(|index| (index as u32 * 7 + 3) % (1 << bits))
                        .collect();
                    let mut words = vec![0_u8; rows * columns * bits as usize / 8];
                    for (row, chunk) in words.chunks_mut(columns * bits as usize / 8).enumerate() {
                        pack_stream(&codes[row * columns..(row + 1) * columns], bits, chunk)
                            .unwrap();
                    }
                    let width = encoding.width();
                    let mut scales = pattern(rows * columns / group * width, bits);
                    let mut biases = pattern(rows * columns / group * width, bits + 9);
                    if encoding == AffineScaleEncoding::F16 {
                        // an F16 subnormal and a negative zero, beside the random normals
                        scales[0..2].copy_from_slice(&0x0003_u16.to_le_bytes());
                        biases[0..2].copy_from_slice(&0x8000_u16.to_le_bytes());
                    }
                    for pair in scales.chunks_mut(width).chain(biases.chunks_mut(width)) {
                        // no infinities or NaNs: clearing the exponent's top bit makes one finite
                        if !f32::from_bits(encoding.widen(pair, 0).unwrap()).is_finite() {
                            pair[width - 1] &= 0xbf;
                        }
                    }
                    if encoding != AffineScaleEncoding::F32 {
                        let other = if encoding == AffineScaleEncoding::Bf16 {
                            AffineScaleEncoding::F16
                        } else {
                            AffineScaleEncoding::Bf16
                        };
                        for header in [other, AffineScaleEncoding::F32] {
                            let layout = wide.with_header(header);
                            let source = AffineSource {
                                layout,
                                rows,
                                columns,
                                words: &words,
                                scales: &scales,
                                biases: &biases,
                                encoding,
                            };
                            let mut destination =
                                vec![0_u8; layout.tensor_bytes(rows, columns).expect("bytes")];
                            let written = write_affine_resident(&source, &mut destination);
                            assert_eq!(
                                written.is_ok(),
                                header == AffineScaleEncoding::F32,
                                "{encoding:?} scales into a {header:?} header"
                            );
                        }
                    }
                    for layout in [wide, own] {
                        assert_eq!(
                            layout.header_bytes(),
                            2 * layout.header().width() * (128 / group)
                        );
                        let source = AffineSource {
                            layout,
                            rows,
                            columns,
                            words: &words,
                            scales: &scales,
                            biases: &biases,
                            encoding,
                        };
                        let mut destination =
                            vec![0xa5_u8; layout.tensor_bytes(rows, columns).expect("bytes")];
                        assert_eq!(
                            write_affine_resident(&source, &mut destination),
                            Ok(destination.len())
                        );
                        for row in [0_usize, 1, 31, 32] {
                            let values =
                                read_affine_resident_row(layout, &destination, row, columns)
                                    .expect("a row");
                            for (column, value) in values.iter().enumerate() {
                                let at = (row * columns / group + column / group) * width;
                                let scale = f32::from_bits(encoding.widen(&scales, at).unwrap());
                                let bias = f32::from_bits(encoding.widen(&biases, at).unwrap());
                                let expected =
                                    scale.mul_add(codes[row * columns + column] as f32, bias);
                                assert_eq!(
                                    value.to_bits(),
                                    expected.to_bits(),
                                    "{bits} bits, group {group}, {encoding:?}: row {row} column {column}"
                                );
                            }
                        }
                        for padding in [33_usize, 127] {
                            let values =
                                read_affine_resident_row(layout, &destination, padding, columns)
                                    .expect("a padding row");
                            assert!(values.iter().all(|value| value.to_bits() == 0));
                        }
                    }
                }
            }
        }
    }

    /// **A BF16 scale and bias widen as the top half of an `f32`**, checked against literal values
    /// rather than against `widen` itself (TF-P02-079 review L-5): a row of codes 0 to 15 at four
    /// bits, scale BF16 `0x3fc0` (1.5) and bias BF16 `0xbe80` (−0.25), reads back as
    /// `1.5 · q − 0.25`; the smallest BF16 subnormal widens to `f32` bits `0x0001_0000`.
    ///
    /// Mutation caught: BF16 read as F16 (`0x3fc0` would be 1.9375 and `0xbe80` −1.625), or the
    /// half shifted by any other amount.
    #[test]
    fn bf16_widens_as_the_top_half_of_an_f32() {
        let encoding = AffineScaleEncoding::Bf16;
        assert_eq!(
            encoding.widen(&0x3fc0_u16.to_le_bytes(), 0),
            Ok(1.5_f32.to_bits())
        );
        assert_eq!(
            encoding.widen(&0xbe80_u16.to_le_bytes(), 0),
            Ok((-0.25_f32).to_bits())
        );
        assert_eq!(
            encoding.widen(&0x0001_u16.to_le_bytes(), 0),
            Ok(0x0001_0000)
        );
        assert_eq!(
            encoding.widen(&0xff80_u16.to_le_bytes(), 0),
            Ok(f32::NEG_INFINITY.to_bits())
        );
        let layout = AffineResident::new(4, 128).expect("a setting");
        let (rows, columns) = (1_usize, 128_usize);
        let codes: Vec<u32> = (0..columns as u32).map(|column| column % 16).collect();
        let mut words = vec![0_u8; columns / 2];
        pack_stream(&codes, 4, &mut words).expect("a stream");
        let source = AffineSource {
            layout,
            rows,
            columns,
            words: &words,
            scales: &0x3fc0_u16.to_le_bytes(),
            biases: &0xbe80_u16.to_le_bytes(),
            encoding,
        };
        let mut destination = vec![0_u8; layout.tensor_bytes(rows, columns).expect("bytes")];
        assert_eq!(
            write_affine_resident(&source, &mut destination),
            Ok(destination.len())
        );
        let values = read_affine_resident_row(layout, &destination, 0, columns).expect("a row");
        for (column, value) in values.iter().enumerate() {
            assert_eq!(*value, 1.5 * (column % 16) as f32 - 0.25, "column {column}");
        }
    }

    /// F16 scales and biases preserve literal values through resident writing and reading.
    #[test]
    fn f16_widens_as_the_f32_of_the_same_number() {
        let encoding = AffineScaleEncoding::F16;
        assert_eq!(
            encoding.widen(&0x3e00_u16.to_le_bytes(), 0),
            Ok(1.5_f32.to_bits())
        );
        assert_eq!(
            encoding.widen(&0xb400_u16.to_le_bytes(), 0),
            Ok((-0.25_f32).to_bits())
        );
        assert_eq!(
            encoding.widen(&0x0001_u16.to_le_bytes(), 0),
            Ok(0x3380_0000)
        );
        assert_eq!(
            encoding.widen(&0x7c00_u16.to_le_bytes(), 0),
            Ok(f32::INFINITY.to_bits())
        );
        let layout = AffineResident::new(4, 128).expect("a setting");
        let (rows, columns) = (1_usize, 128_usize);
        let codes: Vec<u32> = (0..columns as u32).map(|column| column % 16).collect();
        let mut words = vec![0_u8; columns / 2];
        pack_stream(&codes, 4, &mut words).expect("a stream");
        let source = AffineSource {
            layout,
            rows,
            columns,
            words: &words,
            scales: &0x3e00_u16.to_le_bytes(),
            biases: &0xb400_u16.to_le_bytes(),
            encoding,
        };
        let mut destination = vec![0_u8; layout.tensor_bytes(rows, columns).expect("bytes")];
        assert_eq!(
            write_affine_resident(&source, &mut destination),
            Ok(destination.len())
        );
        let values = read_affine_resident_row(layout, &destination, 0, columns).expect("a row");
        for (column, value) in values.iter().enumerate() {
            assert_eq!(*value, 1.5 * (column % 16) as f32 - 0.25, "column {column}");
        }
    }

    /// The exact F16 widening, on patterns whose `f32` is known.
    #[test]
    fn f16_widens_exactly() {
        assert_eq!(f16_to_f32_bits(0x3c00), 1.0_f32.to_bits());
        assert_eq!(f16_to_f32_bits(0xc000), (-2.0_f32).to_bits());
        assert_eq!(f16_to_f32_bits(0x0001), 2.0_f32.powi(-24).to_bits());
        assert_eq!(
            f16_to_f32_bits(0x03ff),
            (1023.0 * 2.0_f32.powi(-24)).to_bits()
        );
        assert_eq!(f16_to_f32_bits(0x7c00), f32::INFINITY.to_bits());
        assert_eq!(f16_to_f32_bits(0x8000), 0x8000_0000);
        assert_eq!(f16_to_f32_bits(0x7e00), 0x7fc0_0000);
    }

    /// **The shapes that do not fit are refused**: columns that are not whole steps, a source of the
    /// wrong length, a destination of the wrong length.
    #[test]
    fn shapes_that_do_not_fit_are_refused() {
        let layout = AffineResident::new(4, 64).expect("a setting");
        assert!(layout.steps(192).is_err());
        assert!(layout.steps(0).is_err());
        let words = vec![0_u8; 2 * 128 / 2];
        let pairs = vec![0_u8; 2 * 2 * 2];
        let mut source = AffineSource {
            layout,
            rows: 2,
            columns: 128,
            words: &words,
            scales: &pairs,
            biases: &pairs,
            encoding: AffineScaleEncoding::F16,
        };
        let mut destination = vec![0_u8; layout.tensor_bytes(2, 128).expect("bytes")];
        assert!(write_affine_resident(&source, &mut destination).is_ok());
        assert!(write_affine_resident(&source, &mut destination[1..]).is_err());
        source.words = &words[1..];
        assert!(write_affine_resident(&source, &mut destination).is_err());
        assert!(write_q4_1_resident(1, 128, &[0; 79], &mut destination).is_err());
    }

    /// **Extents whose products overflow are refused, not wrapped** (MLX confirmation review
    /// N-3): a row of the largest whole number of steps `usize` holds, at every width, through the
    /// tensor writer and the group writer, answers a refusal and leaves the destination as it was.
    ///
    /// Mutation caught: `columns · bits` multiplied unchecked (a debug build panics on the
    /// overflow, a release build wraps to a small length and goes on). `groups · width` is at most
    /// `columns / 8` and cannot overflow; it is checked all the same.
    #[test]
    fn extents_whose_products_overflow_are_refused() {
        let columns = usize::MAX / AFFINE_STEP_COLUMNS * AFFINE_STEP_COLUMNS;
        for bits in AFFINE_BITS {
            let layout = AffineResident::new(bits, 32).expect("a setting");
            let source = AffineSource {
                layout,
                rows: 1,
                columns,
                words: &[],
                scales: &[],
                biases: &[],
                encoding: AffineScaleEncoding::F32,
            };
            let mut destination = [0x5a_u8; 16];
            assert!(write_affine_resident(&source, &mut destination).is_err());
            assert!(write_affine_resident_group(&source, &mut destination).is_err());
            assert_eq!(destination, [0x5a; 16], "{bits} bits");
            assert!(row_code_bytes(bits, columns).is_err(), "{bits} bits");
        }
    }
}
