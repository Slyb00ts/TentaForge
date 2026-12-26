// =============================================================================
// File: transcode.rs
// Description: The one ADR-0016 source-to-destination transcode for resident model tensors.
// Example: let written = write_resident_tensor(&source, &bytes, &mut destination)?;
// =============================================================================

use super::{ExecutionArtifactResult, ResidentMetadataSource, refusal};

/// Rows an interleaved destination group holds, fixed by ADR-0016.
pub const INTERLEAVE_ROWS: usize = 32;

/// Elements one NVFP4 **weight** block covers in a GGUF file (GGML type 40). Not the NVFP4 key and
/// value encoding of `tenta-state`, whose block is sixteen elements in nine bytes.
pub const GGML_NVFP4_BLOCK_ELEMENTS: usize = 64;

/// Bytes one GGML NVFP4 weight block occupies: four E4M3 scales, then thirty-two code bytes.
pub const GGML_NVFP4_BLOCK_BYTES: usize = 36;

/// Bytes one 256-element NVFP4 step occupies, in the source and in the resident layout alike.
pub const NVFP4_STEP_BYTES: usize = 4 * GGML_NVFP4_BLOCK_BYTES;

/// Elements one quantized block covers, fixed by ADR-0016.
pub const BLOCK_ELEMENTS: usize = 256;

fn invalid(message: String) -> super::ExecutionArtifactRefusal {
    super::ExecutionArtifactRefusal::Invalid { message }
}

/// The block widths and row strides one interleaved source declares.
struct InterleaveGeometry {
    /// Blocks of `BLOCK_ELEMENTS` elements across one row.
    steps: usize,
    /// Bytes one source block occupies.
    source_block: usize,
    /// Bytes one destination block occupies.
    destination_block: usize,
    /// Bytes one source row occupies.
    source_row_bytes: usize,
    /// Bytes one destination group of `INTERLEAVE_ROWS` rows occupies.
    group_bytes: usize,
    /// Rows the destination stores, padding included.
    destination_rows: usize,
    /// Rows the source actually supplies.
    real_rows: usize,
    /// The byte an added row is padded with.
    padding: u8,
}

impl InterleaveGeometry {
    fn of(source: &ResidentMetadataSource) -> ExecutionArtifactResult<Self> {
        let columns = usize::try_from(source.destination_columns)
            .map_err(|_| refusal("destination columns exceed host width"))?;
        if columns == 0 || columns % BLOCK_ELEMENTS != 0 {
            return Err(refusal("destination columns are not block aligned"));
        }
        let steps = columns / BLOCK_ELEMENTS;
        let destination_rows = usize::try_from(source.destination_rows)
            .map_err(|_| refusal("destination rows exceed host width"))?;
        let padding_rows = usize::try_from(source.destination_row_padding)
            .map_err(|_| refusal("destination row padding exceeds host width"))?;
        let real_rows = destination_rows
            .checked_sub(padding_rows)
            .ok_or_else(|| refusal("destination row padding underflows its rows"))?;
        if destination_rows % INTERLEAVE_ROWS != 0 {
            return Err(refusal(
                "an interleaved destination stores a whole number of groups",
            ));
        }
        // The packing is keyed on the SOURCE encoding, because that is what decides whether a
        // block is copied whole (Q4, Q6) or split into scales and XOR-biased values (Q8). The
        // ADR-0016 pairs are source 3 -> destination 7, source 4 -> destination 8 and source 9 ->
        // destination 6; the padding byte follows the destination code, `0x80` for 6 and `0x00`
        // for 7 and 8, which is the same choice as `source_encoding == 9`.
        let (source_block, blocks_per_row, padding) = match source.source_encoding {
            3 => (144_usize, steps, 0x00_u8),
            4 => (210, steps, 0x00),
            // `Q5_K` (registry code 120 -> 121, `amd-qwen3-dense`): the 176-byte block copied
            // whole, as Q4 and Q6 blocks are (TF-P02-079).
            tenta_core_types::encoding_code::Q5_K_SOURCE => (176, steps, 0x00),
            // Four 36-byte NVFP4 blocks cover one 256-element step, so a step is the unit here as
            // it is for Q4 and Q6; `pack_nvfp4_row` re-lays each one.
            5 => (NVFP4_STEP_BYTES, steps, 0x00),
            // ggml `MXFP4` (registry code 180 -> 95, `amd-qwen38-mxfp4`): eight 17-byte blocks
            // cover one 256-element step; `relay_mxfp4_step` re-lays each step.
            tenta_core_types::encoding_code::MXFP4_SOURCE => {
                (8 * GGML_MXFP4_BLOCK_BYTES, steps, 0x00)
            }
            // BF16 (fixed code 1 -> 71): 256 values a step, copied whole.
            1 => (super::BF16_STEP_BYTES, steps, 0x00),
            9 => (
                34,
                steps
                    .checked_mul(8)
                    .ok_or_else(|| refusal("Q8 source block count overflows"))?,
                0x80,
            ),
            other => {
                return Err(invalid(format!(
                    "interleaved source encoding {other} is outside ADR-0016's set"
                )));
            }
        };
        let destination_block = usize::try_from(source.destination_block_bytes)
            .map_err(|_| refusal("destination block width exceeds host width"))?;
        if destination_block == 0 {
            return Err(refusal("destination block width is zero"));
        }
        let source_row_bytes = blocks_per_row
            .checked_mul(source_block)
            .ok_or_else(|| refusal("source row length overflows"))?;
        let group_bytes = INTERLEAVE_ROWS
            .checked_mul(steps)
            .and_then(|value| value.checked_mul(destination_block))
            .ok_or_else(|| refusal("destination group length overflows"))?;
        Ok(Self {
            steps,
            source_block,
            destination_block,
            source_row_bytes,
            group_bytes,
            destination_rows,
            real_rows,
            padding,
        })
    }
}

/// The destination offset of one row's step, relative to the tensor's own start.
///
/// This is ADR-0016's address formula: `group * steps * INTERLEAVE_ROWS * block_bytes + step *
/// INTERLEAVE_ROWS * block_bytes + row_in_group * block_bytes`.
fn interleaved(row: usize, step: usize, steps: usize, block_bytes: usize) -> Option<usize> {
    let group = (row / INTERLEAVE_ROWS)
        .checked_mul(steps)?
        .checked_mul(INTERLEAVE_ROWS)?
        .checked_mul(block_bytes)?;
    let column = step
        .checked_mul(INTERLEAVE_ROWS)?
        .checked_mul(block_bytes)?;
    let within = (row % INTERLEAVE_ROWS).checked_mul(block_bytes)?;
    group.checked_add(column)?.checked_add(within)
}

/// Writes one source tensor's bytes into the destination layout `source` declares.
///
/// `destination.len()` must equal `source.destination_length`; `bytes` must be the whole source
/// tensor, `source.source_byte_length` long. Answers **the number of destination bytes written**,
/// which its caller compares against `destination.len()`.
///
/// **Row padding exists only for the interleaved destination codes.** ADR-0016 fixes
/// `row_padding_multiple = 1` and *no* row padding for the dense recipe (codes 0, 3, 4). The mixed
/// recipe (codes 6, 7, 8) pads Q4 rows to 256 and Q6/Q8 rows to 128, and
/// `real_rows + destination_row_padding == destination_rows`. The padding byte is `0x80` for code 6
/// — including its sixteen-byte scale prefixes, hence f16 bits `0x8080` — and `0x00` for codes 7
/// and 8 (and for 121, `Q5_K`). Q4, Q5 and Q6 copy their raw source block bytes unchanged into the
/// interleaved step; Q8 copies the little-endian source f16 scales and XOR-biases only the 32
/// source values per block.
pub fn write_resident_tensor(
    source: &ResidentMetadataSource,
    bytes: &[u8],
    destination: &mut [u8],
) -> ExecutionArtifactResult<usize> {
    let declared = usize::try_from(source.destination_length)
        .map_err(|_| refusal("destination length exceeds host width"))?;
    if destination.len() != declared {
        return Err(invalid(format!(
            "destination is {} bytes for a source declaring {declared}",
            destination.len()
        )));
    }
    let source_length = usize::try_from(source.source_byte_length)
        .map_err(|_| refusal("source length exceeds host width"))?;
    if bytes.len() != source_length {
        return Err(invalid(format!(
            "source is {} bytes for a record declaring {source_length}",
            bytes.len()
        )));
    }
    if source.destination_group_shift == 0 {
        if destination.len() != bytes.len() {
            return Err(invalid(format!(
                "a row-major destination of {} bytes cannot hold {} source bytes",
                destination.len(),
                bytes.len()
            )));
        }
        destination.copy_from_slice(bytes);
        return Ok(destination.len());
    }
    let geometry = InterleaveGeometry::of(source)?;
    let expected_source = geometry
        .real_rows
        .checked_mul(geometry.source_row_bytes)
        .ok_or_else(|| refusal("source tensor length overflows"))?;
    if bytes.len() != expected_source {
        return Err(invalid(format!(
            "an interleaved source of {} rows needs {expected_source} bytes, not {}",
            geometry.real_rows,
            bytes.len()
        )));
    }
    let mut written = 0_usize;
    let mut group_start = 0_usize;
    while group_start < geometry.destination_rows {
        let rows_in_group = geometry
            .real_rows
            .saturating_sub(group_start)
            .min(INTERLEAVE_ROWS);
        // A group past the last real row starts at the end of the source, not past it.
        let source_start = group_start
            .min(geometry.real_rows)
            .checked_mul(geometry.source_row_bytes)
            .ok_or_else(|| refusal("source group offset overflows"))?;
        let source_end = rows_in_group
            .checked_mul(geometry.source_row_bytes)
            .and_then(|length| source_start.checked_add(length))
            .ok_or_else(|| refusal("source group end overflows"))?;
        let group_bytes = bytes
            .get(source_start..source_end)
            .ok_or_else(|| refusal("source group is truncated"))?;
        let destination_start = (group_start / INTERLEAVE_ROWS)
            .checked_mul(geometry.group_bytes)
            .ok_or_else(|| refusal("destination group offset overflows"))?;
        let destination_end = destination_start
            .checked_add(geometry.group_bytes)
            .ok_or_else(|| refusal("destination group end overflows"))?;
        let destination_group = destination
            .get_mut(destination_start..destination_end)
            .ok_or_else(|| refusal("destination group is out of bounds"))?;
        written = written
            .checked_add(write_resident_group(
                source,
                group_bytes,
                destination_group,
                group_start,
                rows_in_group,
            )?)
            .ok_or_else(|| refusal("written byte count overflows"))?;
        group_start = group_start
            .checked_add(INTERLEAVE_ROWS)
            .ok_or_else(|| refusal("group cursor overflows"))?;
    }
    if written != destination.len() {
        return Err(invalid(format!(
            "the groups wrote {written} of {} destination bytes",
            destination.len()
        )));
    }
    Ok(written)
}

/// The same packing over one interleave group, for a streaming producer that never holds the whole
/// tensor. `group_start` is a multiple of 32. Answers the bytes written into `destination_group`.
///
/// The **whole** destination group is filled with the padding byte before any row is packed, so a
/// caller does not have to prepare the buffer and a reused buffer never leaks the previous group's
/// bytes. The real rows then overwrite their own bytes, and what keeps the padding byte is exactly
/// the rows past `rows_in_group` — the added rows.
pub fn write_resident_group(
    source: &ResidentMetadataSource,
    group_bytes: &[u8],
    destination_group: &mut [u8],
    group_start: usize,
    rows_in_group: usize,
) -> ExecutionArtifactResult<usize> {
    if source.destination_group_shift == 0 {
        return Err(refusal("a row-major destination has no interleave groups"));
    }
    let geometry = InterleaveGeometry::of(source)?;
    if !group_start.is_multiple_of(INTERLEAVE_ROWS) {
        return Err(invalid(format!(
            "group start {group_start} is not a multiple of {INTERLEAVE_ROWS}"
        )));
    }
    if rows_in_group > INTERLEAVE_ROWS {
        return Err(invalid(format!(
            "a group holds at most {INTERLEAVE_ROWS} rows, not {rows_in_group}"
        )));
    }
    if destination_group.len() != geometry.group_bytes {
        return Err(invalid(format!(
            "destination group is {} bytes for a geometry declaring {}",
            destination_group.len(),
            geometry.group_bytes
        )));
    }
    let expected = rows_in_group
        .checked_mul(geometry.source_row_bytes)
        .ok_or_else(|| refusal("source group length overflows"))?;
    if group_bytes.len() != expected {
        return Err(invalid(format!(
            "a group of {rows_in_group} rows needs {expected} source bytes, not {}",
            group_bytes.len()
        )));
    }
    destination_group.fill(geometry.padding);
    let group_base = group_start
        .checked_mul(geometry.steps)
        .and_then(|value| value.checked_mul(geometry.destination_block))
        .ok_or_else(|| refusal("destination group offset overflows"))?;
    for row in 0..rows_in_group {
        if source.source_encoding == 1 {
            pack_stepped_row(
                &geometry,
                group_bytes,
                destination_group,
                group_base,
                group_start,
                row,
                relay_bf16_step,
            )?;
        } else if source.source_encoding == tenta_core_types::encoding_code::MXFP4_SOURCE {
            pack_stepped_row(
                &geometry,
                group_bytes,
                destination_group,
                group_base,
                group_start,
                row,
                relay_mxfp4_step,
            )?;
        } else if source.source_encoding == 5 {
            pack_nvfp4_row(
                &geometry,
                group_bytes,
                destination_group,
                group_base,
                group_start,
                row,
            )?;
        } else if source.source_encoding == 9 {
            pack_q8_row(
                &geometry,
                group_bytes,
                destination_group,
                group_base,
                group_start,
                row,
            )?;
        } else {
            pack_block_row(
                &geometry,
                group_bytes,
                destination_group,
                group_base,
                group_start,
                row,
            )?;
        }
    }
    Ok(destination_group.len())
}

/// Copies one row of whole Q4, Q5 or Q6 blocks into its interleaved steps.
fn pack_block_row(
    geometry: &InterleaveGeometry,
    group_bytes: &[u8],
    destination_group: &mut [u8],
    group_base: usize,
    group_start: usize,
    row: usize,
) -> ExecutionArtifactResult<()> {
    if geometry.source_block != geometry.destination_block {
        return Err(invalid(format!(
            "a {}-byte source block cannot fill a {}-byte destination block",
            geometry.source_block, geometry.destination_block
        )));
    }
    for step in 0..geometry.steps {
        let source_offset = row
            .checked_mul(geometry.steps)
            .and_then(|value| value.checked_add(step))
            .and_then(|value| value.checked_mul(geometry.source_block))
            .ok_or_else(|| refusal("quantized source offset overflows"))?;
        let source_end = source_offset
            .checked_add(geometry.source_block)
            .ok_or_else(|| refusal("quantized source block end overflows"))?;
        let target = interleaved(
            group_start
                .checked_add(row)
                .ok_or_else(|| refusal("row index overflows"))?,
            step,
            geometry.steps,
            geometry.destination_block,
        )
        .and_then(|value| value.checked_sub(group_base))
        .ok_or_else(|| refusal("destination offset underflows its group"))?;
        let target_end = target
            .checked_add(geometry.destination_block)
            .ok_or_else(|| refusal("destination block end overflows"))?;
        let block = group_bytes
            .get(source_offset..source_end)
            .ok_or_else(|| refusal("quantized source block is truncated"))?;
        destination_group
            .get_mut(target..target_end)
            .ok_or_else(|| refusal("quantized destination block is out of bounds"))?
            .copy_from_slice(block);
    }
    Ok(())
}

/// **One NVFP4 step, re-laid for the half-precision product: the same bytes, a different order.**
///
/// The source step is four GGML `block_nvfp4`s: `d[4]` (one E4M3 scale per sixteen elements) then
/// `qs[32]`, where element `j` of sub-block `s` is the low nibble of `qs[8s + j]` for `j < 8` and the
/// high nibble of `qs[8s + j - 8]` otherwise. The resident step is
///
/// ```text
/// bytes   0 ..  16  the scale of sixteen-element group g at byte g
/// bytes  16 ..  80  dword g: elements 0..8 of group g
/// bytes  80 .. 144  dword g: elements 8..16 of group g
/// in a dword, byte b holds element b in its low nibble and element b + 4 in its high nibble
/// ```
///
/// so a lane that owns one half of a group's contraction step reads one dword per group from one
/// contiguous run, and a single `0x000f000f` mask over that dword and its shifts by 8, 4 and 12
/// yields the pairs `(0,2) (1,3) (4,6) (5,7)` — the order the shared activation tile is written in.
///
/// Every scale byte and every code is copied, none is changed, so the step decodes to exactly the
/// file's values. **A scale byte with its top bit set, or `0x7F`, is refused**: GGML's scale is
/// unsigned and treats `0x7F` as zero, while the card's OCP E4M3 convert reads both as something
/// else (a negative value, a NaN), so such a byte would not mean on the card what it means in the
/// file.
fn pack_nvfp4_row(
    geometry: &InterleaveGeometry,
    group_bytes: &[u8],
    destination_group: &mut [u8],
    group_base: usize,
    group_start: usize,
    row: usize,
) -> ExecutionArtifactResult<()> {
    if geometry.source_block != NVFP4_STEP_BYTES || geometry.destination_block != NVFP4_STEP_BYTES {
        return Err(invalid(format!(
            "an NVFP4 step is {NVFP4_STEP_BYTES} bytes on both sides, not {} and {}",
            geometry.source_block, geometry.destination_block
        )));
    }
    for step in 0..geometry.steps {
        let source_offset = row
            .checked_mul(geometry.steps)
            .and_then(|value| value.checked_add(step))
            .and_then(|value| value.checked_mul(NVFP4_STEP_BYTES))
            .ok_or_else(|| refusal("NVFP4 source offset overflows"))?;
        let source_end = source_offset
            .checked_add(NVFP4_STEP_BYTES)
            .ok_or_else(|| refusal("NVFP4 source step end overflows"))?;
        let source_step = group_bytes
            .get(source_offset..source_end)
            .ok_or_else(|| refusal("NVFP4 source step is truncated"))?;
        let target = interleaved(
            group_start
                .checked_add(row)
                .ok_or_else(|| refusal("row index overflows"))?,
            step,
            geometry.steps,
            NVFP4_STEP_BYTES,
        )
        .and_then(|value| value.checked_sub(group_base))
        .ok_or_else(|| refusal("NVFP4 destination offset underflows its group"))?;
        let target_end = target
            .checked_add(NVFP4_STEP_BYTES)
            .ok_or_else(|| refusal("NVFP4 destination step end overflows"))?;
        let destination_step = destination_group
            .get_mut(target..target_end)
            .ok_or_else(|| refusal("NVFP4 destination step is out of bounds"))?;
        relay_nvfp4_step(source_step, destination_step)?;
    }
    Ok(())
}

/// The permutation itself, over exactly one 144-byte step on each side.
fn relay_nvfp4_step(source: &[u8], destination: &mut [u8]) -> ExecutionArtifactResult<()> {
    if source.len() != NVFP4_STEP_BYTES || destination.len() != NVFP4_STEP_BYTES {
        return Err(refusal("an NVFP4 step is one hundred and forty-four bytes"));
    }
    for group in 0..16 {
        let block = source
            .get(group / 4 * GGML_NVFP4_BLOCK_BYTES..(group / 4 + 1) * GGML_NVFP4_BLOCK_BYTES)
            .ok_or_else(|| refusal("NVFP4 source block is truncated"))?;
        let sub = group % 4;
        let scale = *block
            .get(sub)
            .ok_or_else(|| refusal("NVFP4 source scale is truncated"))?;
        if scale & 0x80 != 0 || scale == 0x7f {
            return Err(invalid(format!(
                "NVFP4 block scale byte {scale:#04x} is not an unsigned E4M3 value the card reads alike"
            )));
        }
        *destination
            .get_mut(group)
            .ok_or_else(|| refusal("NVFP4 destination scale is out of bounds"))? = scale;
        let codes = block
            .get(4 + 8 * sub..4 + 8 * sub + 8)
            .ok_or_else(|| refusal("NVFP4 source codes are truncated"))?;
        // element j of the group: the low nibble of codes[j] for j < 8, else the high nibble of
        // codes[j - 8]
        let code = |element: usize| -> ExecutionArtifactResult<u8> {
            let byte = codes
                .get(element % 8)
                .ok_or_else(|| refusal("NVFP4 source code is truncated"))?;
            Ok(if element < 8 { byte & 0x0f } else { byte >> 4 })
        };
        for half in 0..2 {
            let at = 16 + 64 * half + 4 * group;
            let word = destination
                .get_mut(at..at + 4)
                .ok_or_else(|| refusal("NVFP4 destination codes are out of bounds"))?;
            for (byte, slot) in word.iter_mut().enumerate() {
                *slot = code(8 * half + byte)? | (code(8 * half + 4 + byte)? << 4);
            }
        }
    }
    Ok(())
}

/// Bytes of ggml's `MXFP4` block: one E8M0 scale, sixteen bytes of codes (element `j` low and
/// `j + 16` high in byte `j`).
pub const GGML_MXFP4_BLOCK_BYTES: usize = 17;

/// **One row whose every step is re-laid by `relay`**, a step of `source_block` bytes into one of
/// `destination_block` bytes at the interleaved address.
fn pack_stepped_row(
    geometry: &InterleaveGeometry,
    group_bytes: &[u8],
    destination_group: &mut [u8],
    group_base: usize,
    group_start: usize,
    row: usize,
    relay: fn(&[u8], &mut [u8]) -> ExecutionArtifactResult<()>,
) -> ExecutionArtifactResult<()> {
    for step in 0..geometry.steps {
        let source_offset = row
            .checked_mul(geometry.steps)
            .and_then(|value| value.checked_add(step))
            .and_then(|value| value.checked_mul(geometry.source_block))
            .ok_or_else(|| refusal("stepped source offset overflows"))?;
        let source_step = source_offset
            .checked_add(geometry.source_block)
            .and_then(|end| group_bytes.get(source_offset..end))
            .ok_or_else(|| refusal("stepped source step is truncated"))?;
        let target = interleaved(
            group_start
                .checked_add(row)
                .ok_or_else(|| refusal("row index overflows"))?,
            step,
            geometry.steps,
            geometry.destination_block,
        )
        .and_then(|value| value.checked_sub(group_base))
        .ok_or_else(|| refusal("stepped destination offset underflows its group"))?;
        let destination_step = target
            .checked_add(geometry.destination_block)
            .and_then(|end| destination_group.get_mut(target..end))
            .ok_or_else(|| refusal("stepped destination step is out of bounds"))?;
        relay(source_step, destination_step)?;
    }
    Ok(())
}

/// **The E8M0 scale bytes whose blocks the half-precision MXFP4 product computes exactly.**
///
/// The product (`kernel-forge`'s `gemm_mxfp4`) makes the single `e << 23 = 2^(e − 127)`, multiplies
/// it by `2^14` and rounds it to half precision (`v_cvt_f16_f32`, to nearest even), then multiplies
/// each E2M1 code placed as the half `c · 2^-14` by it, half-precision denormals kept. Both must be
/// exact:
///
/// - the scale `2^(e − 113)` is a half-precision number for `89 ≤ e ≤ 128`; at `e = 129` it is
///   `2^16`, which rounds to infinity, and a zero code then makes NaN;
/// - the weight `c · 2^(e − 127)` over the codes `±{0.5, 1, 1.5, 2, 3, 4, 6}` is a half-precision
///   number for `104 ≤ e ≤ 140`: below 104 the smallest code `0.5 · 2^(e − 127)` falls under the
///   least subnormal `2^-24`, above 140 the largest exceeds 65504.
///
/// So the exact range is `104..=128` (`e = 0` reads `+0` where E8M0 means `2^-127`, and `0xff` is
/// NaN; both lie outside it). `the_exact_mxfp4_scales_follow_from_the_product` derives it.
pub const MXFP4_EXACT_SCALES: core::ops::RangeInclusive<u8> = 104..=128;

/// **One MXFP4 step, re-laid for the half-precision product: the same codes and scales.**
///
/// The source step is eight ggml `block_mxfp4`s, `e` then `qs[16]`, element `j` of block `b` the
/// low nibble of `qs[j]` for `j < 16` and the high nibble of `qs[j - 16]` otherwise. The resident
/// step is
///
/// ```text
/// bytes   0 ..   8  the E8M0 scale of 32-element block b at byte b
/// bytes   8 ..  72  dword g: elements 0..8 of 16-element group g (block g / 2)
/// bytes  72 .. 136  dword g: elements 8..16 of group g
/// in a dword, byte b holds element b in its low nibble and element b + 4 in its high nibble
/// ```
///
/// — the NVFP4 step's code order (`pack_nvfp4_row`) behind eight scales instead of sixteen, so the
/// product reads its codes the way the NVFP4 product does. Every scale byte and every code is
/// copied, none changed. **A scale byte outside [`MXFP4_EXACT_SCALES`] is refused**: the card's
/// product computes such a block's weights inexactly or not at all (`0xff`, E8M0's NaN, among
/// them).
pub fn relay_mxfp4_step(source: &[u8], destination: &mut [u8]) -> ExecutionArtifactResult<()> {
    if source.len() != 8 * GGML_MXFP4_BLOCK_BYTES || destination.len() != super::MXFP4_STEP_BYTES {
        return Err(refusal(
            "an MXFP4 step is 136 bytes of ggml blocks and 136 resident",
        ));
    }
    for (block, scale_slot) in destination.iter_mut().take(8).enumerate() {
        let scale = *source
            .get(block * GGML_MXFP4_BLOCK_BYTES)
            .ok_or_else(|| refusal("MXFP4 source scale is truncated"))?;
        if !MXFP4_EXACT_SCALES.contains(&scale) {
            return Err(invalid(format!(
                "MXFP4 scale byte {scale} of block {block} lies outside {}..={}, the E8M0 \
                 exponents the half-precision product computes exactly",
                MXFP4_EXACT_SCALES.start(),
                MXFP4_EXACT_SCALES.end()
            )));
        }
        *scale_slot = scale;
    }
    for group in 0..16 {
        let base = (group / 2) * GGML_MXFP4_BLOCK_BYTES + 1;
        let code = |element_of_group: usize| -> ExecutionArtifactResult<u8> {
            let j = (group % 2) * 16 + element_of_group;
            let byte = *source
                .get(base + j % 16)
                .ok_or_else(|| refusal("MXFP4 source code is truncated"))?;
            Ok(if j < 16 { byte & 0x0f } else { byte >> 4 })
        };
        for half in 0..2 {
            let at = 8 + 64 * half + 4 * group;
            let word = destination
                .get_mut(at..at + 4)
                .ok_or_else(|| refusal("MXFP4 destination codes are out of bounds"))?;
            for (byte, slot) in word.iter_mut().enumerate() {
                *slot = code(8 * half + byte)? | (code(8 * half + 4 + byte)? << 4);
            }
        }
    }
    Ok(())
}

/// The order a lane's eight values of a half-precision matrix step are stored in: position `p`
/// holds value `BF16_LANE_ORDER[p]` (the two low bits swapped), the activation tile's order.
pub const BF16_LANE_ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];

/// **The byte one BF16 value of a 256-element step sits at in the resident step**: element `e`,
/// in sixteen-element group `g = e / 16` and half `h = (e / 8) mod 2`, at `256h + 16g` plus its
/// place in [`BF16_LANE_ORDER`], two bytes a value.
#[must_use]
pub const fn bf16_resident_offset(element: usize) -> usize {
    let (group, half, index) = (element / 16, (element / 8) % 2, element % 8);
    let position = (index & 4) | ((index & 1) << 1) | ((index >> 1) & 1);
    256 * half + 16 * group + 2 * position
}

/// **One BF16 step, re-laid for the half-precision product: the same values, a different order.**
///
/// A lane that carries half `h` of a sixteen-element group's contraction step reads its eight
/// values as one sixteen-byte load at `256h + 16g`, in the activation tile's order
/// ([`bf16_resident_offset`]). Every value's two bytes are copied unchanged.
pub fn relay_bf16_step(source: &[u8], destination: &mut [u8]) -> ExecutionArtifactResult<()> {
    if source.len() != super::BF16_STEP_BYTES || destination.len() != super::BF16_STEP_BYTES {
        return Err(refusal("a BF16 step is 512 bytes on both sides"));
    }
    for element in 0..256 {
        let at = bf16_resident_offset(element);
        let value = source
            .get(2 * element..2 * element + 2)
            .ok_or_else(|| refusal("BF16 source value is truncated"))?;
        destination
            .get_mut(at..at + 2)
            .ok_or_else(|| refusal("BF16 destination value is out of bounds"))?
            .copy_from_slice(value);
    }
    Ok(())
}

/// Splits one row of Q8 source blocks into a destination step's scale prefix and biased values.
fn pack_q8_row(
    geometry: &InterleaveGeometry,
    group_bytes: &[u8],
    destination_group: &mut [u8],
    group_base: usize,
    group_start: usize,
    row: usize,
) -> ExecutionArtifactResult<()> {
    let blocks = geometry
        .steps
        .checked_mul(8)
        .ok_or_else(|| refusal("Q8 block count overflows"))?;
    for block in 0..blocks {
        let source_offset = row
            .checked_mul(blocks)
            .and_then(|value| value.checked_add(block))
            .and_then(|value| value.checked_mul(34))
            .ok_or_else(|| refusal("Q8 source offset overflows"))?;
        let base = interleaved(
            group_start
                .checked_add(row)
                .ok_or_else(|| refusal("row index overflows"))?,
            block / 8,
            geometry.steps,
            geometry.destination_block,
        )
        .and_then(|value| value.checked_sub(group_base))
        .ok_or_else(|| refusal("Q8 destination offset underflows its group"))?;
        let base_end = base
            .checked_add(geometry.destination_block)
            .ok_or_else(|| refusal("Q8 destination block end overflows"))?;
        let within = block % 8;
        let step_block = destination_group
            .get_mut(base..base_end)
            .ok_or_else(|| refusal("Q8 destination block is out of bounds"))?;
        let scale_source = group_bytes
            .get(source_offset..source_offset + 2)
            .ok_or_else(|| refusal("Q8 source block is truncated"))?;
        step_block
            .get_mut(within * 2..within * 2 + 2)
            .ok_or_else(|| refusal("Q8 destination scale is out of bounds"))?
            .copy_from_slice(scale_source);
        let quant_source = group_bytes
            .get(source_offset + 2..source_offset + 34)
            .ok_or_else(|| refusal("Q8 source values are truncated"))?;
        let quant_target = step_block
            .get_mut(16 + within * 32..16 + within * 32 + 32)
            .ok_or_else(|| refusal("Q8 destination bytes are out of bounds"))?;
        for (target, value) in quant_target.iter_mut().zip(quant_source) {
            *target = *value ^ 0x80;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ContentHash;
    use tenta_core_types::SchemaId;

    fn hash(value: u8) -> ContentHash {
        ContentHash::new(
            SchemaId::of_source("tentaforge-model-source").expect("schema"),
            [value; 32],
        )
    }

    /// A record with the layout ADR-0016 gives one destination encoding.
    fn record(
        source_encoding: u32,
        destination_encoding: u32,
        block_bytes: u32,
        columns: u32,
        real_rows: u32,
        stored_rows: u32,
    ) -> ResidentMetadataSource {
        let steps = u64::from(columns) / 256;
        let interleaved = destination_encoding >= 5 || source_encoding == 1;
        let source_block = match source_encoding {
            0 => 0,
            3 => 144_u64,
            4 => 210,
            5 => 144,
            9 => 34,
            120 => 176,
            1 => 512,
            180 => 136,
            _ => unreachable!("test encoding"),
        };
        let source_byte_length = if source_encoding == 0 {
            u64::from(real_rows) * 4
        } else if source_encoding == 9 {
            u64::from(real_rows) * steps * 8 * source_block
        } else {
            u64::from(real_rows) * steps * source_block
        };
        let destination_length = if source_encoding == 0 {
            u64::from(real_rows) * 4
        } else {
            u64::from(stored_rows) * steps * u64::from(block_bytes)
        };
        ResidentMetadataSource {
            name: "test.weight".to_owned(),
            source_artifact_hash: hash(1),
            source_byte_offset: 0,
            source_byte_length,
            source_dimensions: vec![u64::from(columns), u64::from(real_rows)],
            source_encoding,
            source_content_hash: hash(2),
            destination_span: 0,
            destination_offset: 0,
            destination_length,
            destination_rows: if source_encoding == 0 {
                real_rows
            } else {
                stored_rows
            },
            destination_columns: if source_encoding == 0 { 1 } else { columns },
            destination_groups: real_rows.div_ceil(32),
            destination_encoding,
            destination_group_shift: if interleaved { 5 } else { 0 },
            destination_row_padding: if source_encoding == 0 {
                0
            } else {
                stored_rows - real_rows
            },
            destination_block_bytes: block_bytes,
            destination_alignment: if source_encoding == 0 { 4 } else { 256 },
        }
    }

    fn pattern(length: usize, salt: usize) -> Vec<u8> {
        (0..length)
            .map(|index| ((index * 7 + salt * 31) % 251) as u8)
            .collect()
    }

    /// The address formula, written out again so the test does not share the implementation's.
    fn address(row: usize, step: usize, steps: usize, block: usize) -> usize {
        (row / 32) * steps * 32 * block + step * 32 * block + (row % 32) * block
    }

    #[test]
    fn row_major_encodings_copy_their_source_and_answer_its_length() {
        for (source_encoding, destination_encoding, block, columns, rows) in [
            (0_u32, 0_u32, 4_u32, 1_u32, 37_u32),
            (3, 3, 144, 512, 33),
            (4, 4, 210, 512, 33),
        ] {
            let source = record(
                source_encoding,
                destination_encoding,
                block,
                columns,
                rows,
                rows,
            );
            let bytes = pattern(source.source_byte_length as usize, source_encoding as usize);
            let mut destination = vec![0xFF_u8; source.destination_length as usize];
            let written = write_resident_tensor(&source, &bytes, &mut destination)
                .expect("row-major transcode");
            assert_eq!(
                written,
                destination.len(),
                "encoding {destination_encoding}"
            );
            assert_eq!(destination, bytes, "encoding {destination_encoding}");
            assert_eq!(
                source.destination_row_padding, 0,
                "the dense recipe pads no rows"
            );
        }
    }

    #[test]
    fn interleaved_q4_q5_and_q6_copy_blocks_and_pad_added_rows_with_zero() {
        for (source_encoding, destination_encoding, block) in
            [(3_u32, 7_u32, 144_usize), (4, 8, 210), (120, 121, 176)]
        {
            let columns = 512_usize;
            let steps = columns / 256;
            let real_rows = 33_usize;
            let stored_rows = 64_usize;
            let source = record(
                source_encoding,
                destination_encoding,
                block as u32,
                columns as u32,
                real_rows as u32,
                stored_rows as u32,
            );
            let bytes = pattern(
                source.source_byte_length as usize,
                destination_encoding as usize,
            );
            let mut destination = vec![0x11_u8; source.destination_length as usize];
            let written =
                write_resident_tensor(&source, &bytes, &mut destination).expect("transcode");
            assert_eq!(written, destination.len());

            let mut expected = vec![0x00_u8; stored_rows * steps * block];
            for row in 0..real_rows {
                for step in 0..steps {
                    let target = address(row, step, steps, block);
                    let origin = (row * steps + step) * block;
                    expected
                        .get_mut(target..target + block)
                        .expect("target")
                        .copy_from_slice(bytes.get(origin..origin + block).expect("origin"));
                }
            }
            assert_eq!(destination, expected, "encoding {destination_encoding}");
            let tail = address(real_rows, 0, steps, block);
            assert!(
                destination
                    .get(tail..tail + block)
                    .expect("tail")
                    .iter()
                    .all(|byte| *byte == 0),
                "added rows are zero for encoding {destination_encoding}"
            );
        }
    }

    #[test]
    fn interleaved_q8_splits_scales_biases_values_and_pads_with_the_high_bit() {
        let columns = 512_usize;
        let steps = columns / 256;
        let block = 272_usize;
        let real_rows = 33_usize;
        let stored_rows = 128_usize;
        let source = record(
            9,
            6,
            block as u32,
            columns as u32,
            real_rows as u32,
            stored_rows as u32,
        );
        let bytes = pattern(source.source_byte_length as usize, 9);
        let mut destination = vec![0x11_u8; source.destination_length as usize];
        let written = write_resident_tensor(&source, &bytes, &mut destination).expect("transcode");
        assert_eq!(written, destination.len());

        let mut expected = vec![0x80_u8; stored_rows * steps * block];
        for row in 0..real_rows {
            for index in 0..steps * 8 {
                let origin = (row * steps * 8 + index) * 34;
                let base = address(row, index / 8, steps, block);
                let within = index % 8;
                expected
                    .get_mut(base + within * 2..base + within * 2 + 2)
                    .expect("scale")
                    .copy_from_slice(bytes.get(origin..origin + 2).expect("source scale"));
                for value in 0..32 {
                    *expected
                        .get_mut(base + 16 + within * 32 + value)
                        .expect("value") =
                        *bytes.get(origin + 2 + value).expect("source value") ^ 0x80;
                }
            }
        }
        assert_eq!(destination, expected);
        let tail = address(real_rows, 0, steps, block);
        assert!(
            destination
                .get(tail..tail + block)
                .expect("tail")
                .iter()
                .all(|byte| *byte == 0x80),
            "an added Q8 row is 0x80 across its scale prefix and its values"
        );
        assert_eq!(
            destination.get(tail..tail + 2).expect("scale prefix"),
            &[0x80, 0x80],
            "the sixteen-byte scale prefix of an added row reads as f16 bits 0x8080"
        );
    }

    #[test]
    fn a_short_final_group_pads_the_rows_it_does_not_have() {
        let source = record(3, 7, 144, 256, 33, 64);
        let bytes = pattern(source.source_byte_length as usize, 5);
        let mut destination = vec![0x11_u8; source.destination_length as usize];
        write_resident_tensor(&source, &bytes, &mut destination).expect("transcode");
        // The second group holds one real row (row 32) and thirty-one added ones.
        // One step of 144 bytes per row, thirty-two rows to a group.
        let group = 32 * 144;
        assert_ne!(
            destination.get(group..group + 144).expect("real row"),
            &vec![0_u8; 144][..]
        );
        assert_eq!(
            destination
                .get(group + 144..group + 32 * 144)
                .expect("added rows"),
            &vec![0_u8; 31 * 144][..]
        );
    }

    #[test]
    fn a_group_that_holds_no_real_row_is_all_padding() {
        let source = record(9, 6, 272, 256, 33, 128);
        let bytes = pattern(source.source_byte_length as usize, 6);
        let mut destination = vec![0x11_u8; source.destination_length as usize];
        write_resident_tensor(&source, &bytes, &mut destination).expect("transcode");
        let last = 3 * 32 * 272;
        assert!(
            destination
                .get(last..)
                .expect("last group")
                .iter()
                .all(|byte| *byte == 0x80),
            "the fourth group has no real row"
        );
    }

    /// A row-major record that declares a destination wider than its source is refused by name.
    ///
    /// The two length checks above compare each side against what the *record* declares; this is
    /// the one that compares the two declarations with each other. A record whose destination is
    /// longer than its source is one whose tail nothing would write, and under ADR-0016 an all-zero
    /// tail is a legal encoding — so nothing later could tell it from a real tensor.
    #[test]
    fn a_row_major_record_whose_two_lengths_disagree_is_refused() {
        let mut source = record(3, 3, 144, 256, 32, 32);
        source.destination_length += 144;
        let bytes = pattern(source.source_byte_length as usize, 1);
        let mut destination = vec![0_u8; source.destination_length as usize];
        let refusal = write_resident_tensor(&source, &bytes, &mut destination)
            .expect_err("a row-major destination is exactly its source");
        assert!(
            format!("{refusal}").contains("row-major destination"),
            "{refusal}"
        );
    }

    #[test]
    fn a_destination_of_the_wrong_length_is_refused() {
        let source = record(3, 7, 144, 256, 32, 32);
        let bytes = pattern(source.source_byte_length as usize, 1);
        let mut destination = vec![0_u8; source.destination_length as usize - 1];
        let refusal = write_resident_tensor(&source, &bytes, &mut destination)
            .expect_err("a short destination is refused");
        assert!(format!("{refusal}").contains("destination is"), "{refusal}");
    }

    #[test]
    fn a_source_of_the_wrong_length_is_refused() {
        let source = record(3, 7, 144, 256, 32, 32);
        let bytes = pattern(source.source_byte_length as usize - 1, 1);
        let mut destination = vec![0_u8; source.destination_length as usize];
        let refusal = write_resident_tensor(&source, &bytes, &mut destination)
            .expect_err("a short source is refused");
        assert!(format!("{refusal}").contains("source is"), "{refusal}");
    }

    #[test]
    fn the_group_entry_point_refuses_a_row_major_record_and_a_misaligned_start() {
        let row_major = record(3, 3, 144, 256, 32, 32);
        let mut destination = vec![0_u8; 32 * 144];
        assert!(
            write_resident_group(&row_major, &[], &mut destination, 0, 0).is_err(),
            "a row-major record has no groups"
        );
        let grouped = record(3, 7, 144, 256, 64, 64);
        let bytes = pattern(32 * 144, 2);
        let refusal = write_resident_group(&grouped, &bytes, &mut destination, 1, 32)
            .expect_err("a misaligned group start is refused");
        assert!(format!("{refusal}").contains("multiple of 32"), "{refusal}");
    }

    #[test]
    fn a_group_never_leaves_the_previous_group_in_a_reused_buffer() {
        let source = record(3, 7, 144, 256, 64, 64);
        let bytes = pattern(source.source_byte_length as usize, 3);
        let mut buffer = vec![0xEE_u8; 32 * 144];
        let first = write_resident_group(
            &source,
            bytes.get(..32 * 144).expect("first group"),
            &mut buffer,
            0,
            32,
        )
        .expect("first group");
        assert_eq!(first, buffer.len());
        let second = write_resident_group(&source, &[], &mut buffer, 32, 0).expect("empty group");
        assert_eq!(second, buffer.len());
        assert!(
            buffer.iter().all(|byte| *byte == 0),
            "an empty group fills the whole buffer with its padding"
        );
    }

    /// The value GGML gives one element of an NVFP4 source row, read straight from its own layout:
    /// block `i / 64`, sub-block `(i % 64) / 16`, element `j = i % 16` in the low nibble of
    /// `qs[8s + j]` below eight and in the high nibble of `qs[8s + j - 8]` above. Codes and scale
    /// bytes, not floats: the claim is that no byte moved anywhere its meaning did not follow.
    fn source_element(row: &[u8], index: usize) -> (u8, u8) {
        let block = &row[index / 64 * 36..index / 64 * 36 + 36];
        let sub = (index % 64) / 16;
        let j = index % 16;
        let code = if j < 8 {
            block[4 + 8 * sub + j] & 0x0f
        } else {
            block[4 + 8 * sub + j - 8] >> 4
        };
        (block[sub], code)
    }

    /// The same element read from the resident step, from the layout written in
    /// `pack_nvfp4_row`'s documentation and nothing else.
    fn resident_element(step: &[u8], within: usize) -> (u8, u8) {
        let group = within / 16;
        let element = within % 16;
        let half = element / 8;
        let in_half = element % 8;
        let byte = step[16 + 64 * half + 4 * group + in_half % 4];
        let code = if in_half < 4 { byte & 0x0f } else { byte >> 4 };
        (step[group], code)
    }

    fn nvfp4_source(rows: usize, columns: usize, salt: usize) -> Vec<u8> {
        let mut bytes = pattern(rows * columns / 64 * 36, salt);
        // scale bytes are unsigned E4M3 below 0x7f; walk every one of them across the tensor
        for (block, chunk) in bytes.as_chunks_mut::<36>().0.iter_mut().enumerate() {
            for (sub, scale) in chunk[..4].iter_mut().enumerate() {
                *scale = ((block * 4 + sub + salt) % 0x7f) as u8;
            }
        }
        bytes
    }

    /// **Every element of every row lands where the product reads it, with its own scale.**
    ///
    /// Forty-one rows (a full group, a short one and padding), two steps a row, every code value and
    /// every admitted scale byte present.
    #[test]
    fn interleaved_nvfp4_moves_every_code_with_its_scale_and_pads_with_zero() {
        let (columns, rows, stored) = (512_usize, 41_usize, 128_usize);
        let source = record(5, 5, 144, columns as u32, rows as u32, stored as u32);
        let bytes = nvfp4_source(rows, columns, 3);
        let mut seen_codes = [false; 16];
        let mut seen_scales = [false; 0x7f];
        let mut destination = vec![0xa5_u8; source.destination_length as usize];
        assert_eq!(
            write_resident_tensor(&source, &bytes, &mut destination),
            Ok(destination.len())
        );
        let row_bytes = columns / 64 * 36;
        for row in 0..stored {
            for step in 0..columns / 256 {
                let at = address(row, step, columns / 256, 144);
                let resident = &destination[at..at + 144];
                if row >= rows {
                    assert!(resident.iter().all(|byte| *byte == 0), "padding row {row}");
                    continue;
                }
                let source_row = &bytes[row * row_bytes..(row + 1) * row_bytes];
                for within in 0..256 {
                    let expected = source_element(source_row, step * 256 + within);
                    assert_eq!(
                        resident_element(resident, within),
                        expected,
                        "row {row} step {step} element {within}"
                    );
                    seen_codes[expected.1 as usize] = true;
                    seen_scales[expected.0 as usize] = true;
                }
            }
        }
        assert!(seen_codes.iter().all(|seen| *seen));
        assert!(seen_scales.iter().all(|seen| *seen));
    }

    /// The streaming entry point answers the same bytes group by group.
    #[test]
    fn the_nvfp4_group_entry_point_matches_the_whole_tensor() {
        let (columns, rows, stored) = (256_usize, 70_usize, 128_usize);
        let source = record(5, 5, 144, columns as u32, rows as u32, stored as u32);
        let bytes = nvfp4_source(rows, columns, 11);
        let mut whole = vec![0_u8; source.destination_length as usize];
        write_resident_tensor(&source, &bytes, &mut whole).expect("whole tensor");
        let row_bytes = columns / 64 * 36;
        let group_bytes = 32 * (columns / 256) * 144;
        for group_start in (0..stored).step_by(32) {
            let real = rows.saturating_sub(group_start).min(32);
            let first = group_start.min(rows) * row_bytes;
            let mut group = vec![0x5a_u8; group_bytes];
            write_resident_group(
                &source,
                &bytes[first..first + real * row_bytes],
                &mut group,
                group_start,
                real,
            )
            .expect("group");
            let at = group_start / 32 * group_bytes;
            assert_eq!(group, whole[at..at + group_bytes], "group {group_start}");
        }
    }

    /// A scale byte GGML reads as one number and the card's OCP convert as another is refused.
    #[test]
    fn an_nvfp4_scale_byte_the_card_would_read_differently_is_refused() {
        let source = record(5, 5, 144, 256, 32, 128);
        for (block, sub, value) in [(0, 0, 0x7f_u8), (3, 2, 0x80), (1, 3, 0xff)] {
            let mut bytes = nvfp4_source(32, 256, 5);
            bytes[(7 * 4 + block) * 36 + sub] = value;
            let mut destination = vec![0_u8; source.destination_length as usize];
            assert!(
                write_resident_tensor(&source, &bytes, &mut destination).is_err(),
                "scale byte {value:#04x}"
            );
        }
    }

    /// **Every MXFP4 code lands where the documented resident step puts it, under its own scale**,
    /// and the padded rows are zero. Each element's code is a hash of its row and column, so a
    /// misplaced nibble reads as a wrong code; the scales are a hash of row and block.
    #[test]
    fn interleaved_mxfp4_moves_every_code_with_its_scale_and_pads_with_zero() {
        let (rows, columns) = (40_usize, 512_usize);
        let code_of = |row: usize, column: usize| ((row * 7 + column * 13 + column / 5) % 16) as u8;
        let scale_of = |row: usize, block: usize| (104 + (row * 3 + block * 5) % 25) as u8;
        let mut source = Vec::new();
        for row in 0..rows {
            for block in 0..columns / 32 {
                source.push(scale_of(row, block));
                for j in 0..16 {
                    let column = block * 32 + j;
                    source.push(code_of(row, column) | (code_of(row, column + 16) << 4));
                }
            }
        }
        let record = record(180, 95, 136, columns as u32, rows as u32, 128);
        let mut resident = vec![0xaa_u8; record.destination_length as usize];
        write_resident_tensor(&record, &source, &mut resident).expect("the transcoder");
        let steps = columns / 256;
        for row in 0..128 {
            for step in 0..steps {
                let at = address(row, step, steps, 136);
                let bytes = &resident[at..at + 136];
                for element in 0..256 {
                    let (group, within) = (element / 16, element % 16);
                    let (half, index) = (within / 8, within % 8);
                    let byte = bytes[8 + 64 * half + 4 * group + index % 4];
                    let code = if index < 4 { byte & 15 } else { byte >> 4 };
                    let column = step * 256 + element;
                    let (want_code, want_scale) = if row < rows {
                        (code_of(row, column), scale_of(row, column / 32))
                    } else {
                        (0, 0)
                    };
                    assert_eq!(code, want_code, "row {row} column {column}");
                    assert_eq!(bytes[element / 32], want_scale, "row {row} column {column}");
                }
            }
        }
        // E8M0's NaN is refused
        let mut nan = source.clone();
        nan[0] = 0xff;
        let mut resident = vec![0_u8; record.destination_length as usize];
        assert!(write_resident_tensor(&record, &nan, &mut resident).is_err());
    }

    /// Whether `value` is a finite half-precision number: at most 65504, a whole multiple of the
    /// least subnormal `2^-24`, and at most eleven significant bits.
    fn is_half(value: f64) -> bool {
        let magnitude = value.abs();
        if !magnitude.is_finite() || magnitude > 65_504.0 {
            return false;
        }
        if magnitude == 0.0 {
            return true;
        }
        let step = if magnitude < 2f64.powi(-14) {
            2f64.powi(-24)
        } else {
            2f64.powi(magnitude.log2().floor() as i32 - 10)
        };
        (magnitude / step).fract() == 0.0
    }

    /// **[`MXFP4_EXACT_SCALES`] is exactly the set of E8M0 bytes the product computes exactly**,
    /// derived from the kernel's arithmetic: the single `e << 23` times `2^14` must survive the
    /// rounding to half precision unchanged, and every E2M1 code `c` placed as `c · 2^-14` times
    /// that half must be the half-precision number `c · 2^(e − 127)` E8M0 means.
    #[test]
    fn the_exact_mxfp4_scales_follow_from_the_product() {
        const CODES: [f64; 7] = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let exact = |e: u8| -> bool {
            if e == 0xff {
                return false;
            }
            let scale = f64::from(f32::from_bits(u32::from(e) << 23) * 16_384.0);
            if !is_half(scale) {
                return false;
            }
            CODES.iter().all(|&code| {
                let weight = code * 2f64.powi(-14) * scale;
                is_half(weight) && weight == code * 2f64.powi(i32::from(e) - 127)
            })
        };
        let derived: Vec<u8> = (0..=u8::MAX).filter(|&e| exact(e)).collect();
        let declared: Vec<u8> = MXFP4_EXACT_SCALES.collect();
        assert_eq!(derived, declared);
        // the boundaries, and why each neighbour fails
        assert!(exact(104) && exact(128));
        assert!(
            !is_half(0.5 * 2f64.powi(103 - 127)),
            "103 loses the smallest code"
        );
        assert!(
            !is_half(2f64.powi(129 - 113)),
            "129's scale is 2^16, infinite in half"
        );
        assert!(!exact(0), "0 reads +0, not 2^-127");
    }

    /// **A block whose scale lies outside the exact range is refused at load**, and the two
    /// boundary bytes are accepted.
    #[test]
    fn an_mxfp4_block_with_an_inexact_scale_is_refused() {
        let (rows, columns) = (32_usize, 256_usize);
        let record = record(180, 95, 136, columns as u32, rows as u32, 128);
        let source_with = |scale: u8| -> Vec<u8> {
            let mut source = Vec::new();
            for row in 0..rows {
                for block in 0..columns / 32 {
                    source.push(if row == 5 && block == 3 { scale } else { 117 });
                    source.extend((0..16).map(|j| ((row + j) % 256) as u8));
                }
            }
            source
        };
        for (scale, accepted) in [
            (0_u8, false),
            (103, false),
            (104, true),
            (128, true),
            (129, false),
            (142, false),
            (0xff, false),
        ] {
            let mut resident = vec![0_u8; record.destination_length as usize];
            let result = write_resident_tensor(&record, &source_with(scale), &mut resident);
            assert_eq!(result.is_ok(), accepted, "scale byte {scale}: {result:?}");
            if let Err(refusal) = result {
                let crate::ExecutionArtifactRefusal::Invalid { message } = refusal;
                assert!(message.contains("104..=128"), "{message}");
            }
        }
    }

    /// **A BF16 table keeps every value's bits, each at its documented place in its step**, and the
    /// padded rows are zero. The offsets of a step are a permutation of its 256 values.
    #[test]
    fn interleaved_bf16_moves_every_value_to_its_lane_place() {
        let mut seen = [false; 256];
        for element in 0..256 {
            let at = bf16_resident_offset(element);
            assert_eq!(at % 2, 0);
            assert!(!seen[at / 2], "two values at {at}");
            seen[at / 2] = true;
        }
        assert_eq!(
            bf16_resident_offset(1),
            4,
            "value 1 is the lane's third half"
        );
        assert_eq!(bf16_resident_offset(8), 256, "the second half of a group");
        assert_eq!(bf16_resident_offset(16), 16, "the next group");
        let (rows, columns) = (33_usize, 512_usize);
        let value = |row: usize, column: usize| (row * 1000 + column) as u16;
        let mut source = Vec::new();
        for row in 0..rows {
            for column in 0..columns {
                source.extend_from_slice(&value(row, column).to_le_bytes());
            }
        }
        let record = record(1, 71, 512, columns as u32, rows as u32, 128);
        let mut resident = vec![0xaa_u8; record.destination_length as usize];
        write_resident_tensor(&record, &source, &mut resident).expect("the transcoder");
        for row in 0..128 {
            for step in 0..2 {
                let at = address(row, step, 2, 512);
                for element in 0..256 {
                    let offset = at + bf16_resident_offset(element);
                    let stored = u16::from_le_bytes([resident[offset], resident[offset + 1]]);
                    let expected = if row < rows {
                        value(row, step * 256 + element)
                    } else {
                        0
                    };
                    assert_eq!(
                        stored,
                        expected,
                        "row {row} column {}",
                        step * 256 + element
                    );
                }
            }
        }
    }
}
