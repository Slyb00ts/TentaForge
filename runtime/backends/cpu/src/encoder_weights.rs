// =============================================================================
// File: encoder_weights.rs
// Description: Reads the registered resident Q8, K-quant and pinned F32 affine layouts into one bounded CPU F32 plane or embedding row, without changing the verified immutable arena representation.
// Example: decode_rows(&source, &weights, 0, rows, &mut scratch)?;
// =============================================================================

use std::io;
use tenta_execution_artifact::{INTERLEAVE_ROWS, ResidentMetadataSource};

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

/// Decodes only real rows; the producer's 128-row padding is never promoted to model weight.
pub(crate) fn decode_rows(
    source: &ResidentMetadataSource,
    weights: &[u8],
    first: usize,
    rows: usize,
    into: &mut [f32],
) -> io::Result<()> {
    let columns = source.destination_columns as usize;
    let stored = source.destination_rows as usize;
    let real = stored
        .checked_sub(source.destination_row_padding as usize)
        .ok_or_else(|| invalid("CPU resident row padding underflow"))?;
    let mut layout = None;
    let mut k_quant = None;
    match source.destination_encoding {
        185 => {
            let setting = tenta_schedule::dense::affine_of(
                source,
                tenta_execution_artifact::AffineScaleEncoding::F32,
            )?;
            if !matches!(setting.bits(), 4 | 8) || setting.group() != 64 {
                return Err(invalid("CPU affine setting is not computed"));
            }
            layout = Some(setting);
        }
        6 => {}
        // The K-quants keep the file's blocks whole: `Q4_K` raw row-major (the embedding) or
        // interleaved, `Q6_K` and `Q5_K` interleaved.
        3 | 7 => k_quant = Some(KQuant::Q4),
        8 => k_quant = Some(KQuant::Q6),
        tenta_core_types::encoding_code::Q5_K_RESIDENT => k_quant = Some(KQuant::Q5),
        _ => return Err(invalid("CPU resident encoding is not computed")),
    }
    let raw = source.destination_encoding == 3;
    let (step_columns, step_bytes) = match (layout, k_quant) {
        (Some(setting), _) => (128, setting.step_bytes()),
        (None, Some(quant)) => (256, quant.block_bytes()),
        (None, None) => (256, 272),
    };
    let elements = rows
        .checked_mul(columns)
        .ok_or_else(|| invalid("CPU resident extent overflow"))?;
    let bytes = stored
        .checked_mul(columns / step_columns)
        .and_then(|n| n.checked_mul(step_bytes))
        .ok_or_else(|| invalid("CPU resident byte extent overflow"))?;
    if source.destination_group_shift != if raw { 0 } else { 5 }
        || source.destination_block_bytes as usize != step_bytes
        || columns == 0
        || !columns.is_multiple_of(step_columns)
        || stored == 0
        || (!raw && !stored.is_multiple_of(128))
        || source.destination_length != bytes as u64
        || first.checked_add(rows).is_none_or(|end| end > real)
        || into.len() != elements
    {
        return Err(invalid("CPU resident row geometry"));
    }
    let start = usize::try_from(source.destination_offset)
        .map_err(|_| invalid("CPU resident arena offset"))?;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| invalid("CPU resident arena extent overflow"))?;
    let plane = weights
        .get(start..end)
        .ok_or_else(|| invalid("CPU resident arena short"))?;
    let steps = columns / step_columns;
    for (index, output) in into.chunks_exact_mut(columns).enumerate() {
        let row = first + index;
        for (step, output) in output.chunks_exact_mut(step_columns).enumerate() {
            let at = if raw {
                (row * steps + step) * step_bytes
            } else {
                ((row / INTERLEAVE_ROWS) * steps * INTERLEAVE_ROWS
                    + step * INTERLEAVE_ROWS
                    + row % INTERLEAVE_ROWS)
                    * step_bytes
            };
            let block = &plane[at..at + step_bytes];
            if let Some(quant) = k_quant {
                quant.decode(block, output)?;
            } else if let Some(setting) = layout {
                let bits = setting.bits() as usize;
                for (column, value) in output.iter_mut().enumerate() {
                    let group = column / 64;
                    let scale = f32::from_le_bytes(
                        block[group * 8..group * 8 + 4]
                            .try_into()
                            .map_err(|_| invalid("CPU affine scale extent"))?,
                    );
                    let bias = f32::from_le_bytes(
                        block[group * 8 + 4..group * 8 + 8]
                            .try_into()
                            .map_err(|_| invalid("CPU affine bias extent"))?,
                    );
                    let chunk = column / 8;
                    let packed = (chunk % 2 * 8 + chunk / 2) * bits;
                    let bit = column % 8 * bits;
                    let byte = 16 + packed + bit / 8;
                    let code = (block[byte] >> (bit % 8)) & ((1u16 << bits) - 1) as u8;
                    *value = scale.mul_add(f32::from(code), bias);
                    if !scale.is_finite() || !bias.is_finite() || !value.is_finite() {
                        return Err(invalid("CPU affine value is nonfinite"));
                    }
                }
            } else {
                for (quant, output) in output.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([
                        block[quant * 2],
                        block[quant * 2 + 1],
                    ]));
                    if !scale.is_finite() {
                        return Err(invalid("CPU Q8 scale is nonfinite"));
                    }
                    for (column, value) in output.iter_mut().enumerate() {
                        *value = f32::from((block[16 + quant * 32 + column] ^ 0x80) as i8) * scale;
                    }
                }
            }
        }
    }
    Ok(())
}

/// The three K-quant storages, decoded by hand exactly as the `tenta-quant` registry defines their
/// values (a unit test compares every block of a randomized sweep, bit for bit): a generic
/// registry walk costs microseconds a block, and a pass decodes half a million of them.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum KQuant {
    Q4,
    Q5,
    Q6,
}

impl KQuant {
    pub(crate) const fn block_bytes(self) -> usize {
        match self {
            Self::Q4 => 144,
            Self::Q5 => 176,
            Self::Q6 => 210,
        }
    }

    pub(crate) fn decode(self, block: &[u8], output: &mut [f32]) -> io::Result<()> {
        if block.len() != self.block_bytes() || output.len() != 256 {
            return Err(invalid("CPU K-quant block extent"));
        }
        match self {
            Self::Q4 | Self::Q5 => decode_q4_q5(self, block, output),
            Self::Q6 => decode_q6(block, output),
        }
        if output.iter().any(|value| !value.is_finite()) {
            return Err(invalid("CPU K-quant value is nonfinite"));
        }
        Ok(())
    }
}

/// The 6-bit scale and minimum of sub-block `index` of a `Q4_K` or `Q5_K` block's 12 packed bytes.
pub(crate) fn scale_and_minimum(packed: &[u8], index: usize) -> (u8, u8) {
    if index < 4 {
        (packed[index] & 63, packed[index + 4] & 63)
    } else {
        (
            (packed[index + 4] & 0x0f) | ((packed[index - 4] >> 6) << 4),
            (packed[index + 4] >> 4) | ((packed[index] >> 6) << 4),
        )
    }
}

fn decode_q4_q5(kind: KQuant, block: &[u8], output: &mut [f32]) {
    let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let minimum = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let packed = &block[4..16];
    let (high, codes) = match kind {
        KQuant::Q5 => (&block[16..48], &block[48..176]),
        _ => (&block[0..0], &block[16..144]),
    };
    for group in 0..4 {
        let (sc_low, m_low) = scale_and_minimum(packed, 2 * group);
        let (sc_high, m_high) = scale_and_minimum(packed, 2 * group + 1);
        let (d_low, min_low) = (scale * f32::from(sc_low), minimum * f32::from(m_low));
        let (d_high, min_high) = (scale * f32::from(sc_high), minimum * f32::from(m_high));
        for lane in 0..32 {
            let byte = codes[group * 32 + lane];
            let (mut low, mut upper) = (f32::from(byte & 0x0f), f32::from(byte >> 4));
            if kind == KQuant::Q5 {
                if high[lane] >> (2 * group) & 1 == 1 {
                    low += 16.0;
                }
                if high[lane] >> (2 * group + 1) & 1 == 1 {
                    upper += 16.0;
                }
            }
            output[group * 64 + lane] = d_low * low - min_low;
            output[group * 64 + 32 + lane] = d_high * upper - min_high;
        }
    }
}

fn decode_q6(block: &[u8], output: &mut [f32]) {
    let low = &block[0..128];
    let high = &block[128..192];
    let scales = &block[192..208];
    let d = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    for half in 0..2 {
        for lane in 0..32 {
            let (ql, qh) = (low[half * 64 + lane], high[half * 32 + lane]);
            let (ql2, qh_byte) = (low[half * 64 + lane + 32], qh);
            let sub = lane / 16;
            let q1 = i32::from((ql & 0x0f) | ((qh_byte & 3) << 4)) - 32;
            let q2 = i32::from((ql2 & 0x0f) | (((qh_byte >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((ql >> 4) | (((qh_byte >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((ql2 >> 4) | (((qh_byte >> 6) & 3) << 4)) - 32;
            let scale = |offset: usize| f32::from(scales[half * 8 + sub + offset] as i8);
            let base = half * 128;
            output[base + lane] = d * scale(0) * q1 as f32;
            output[base + lane + 32] = d * scale(2) * q2 as f32;
            output[base + lane + 64] = d * scale(4) * q3 as f32;
            output[base + lane + 96] = d * scale(6) * q4 as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_core_types::{ContentHash, SchemaId};

    fn source() -> ResidentMetadataSource {
        let hash = ContentHash::new(
            SchemaId::new("cpu-q8-literal", 1).expect("literal schema"),
            [0; 32],
        );
        ResidentMetadataSource {
            name: "literal.weight".to_owned(),
            source_artifact_hash: hash.clone(),
            source_byte_offset: 0,
            source_byte_length: 64 * 512 / 32 * 34,
            source_dimensions: vec![512, 64],
            source_encoding: 5,
            source_content_hash: hash,
            destination_span: 0,
            destination_offset: 256,
            destination_length: 128 * 2 * 272,
            destination_rows: 128,
            destination_columns: 512,
            destination_groups: 2,
            destination_encoding: 6,
            destination_group_shift: 5,
            destination_row_padding: 64,
            destination_block_bytes: 272,
            destination_alignment: 256,
        }
    }

    /// **The hand decoders are the registry's values, bit for bit**, over a randomized sweep of
    /// whole blocks of each K-quant (random codes, packed scales and high bits; finite
    /// half-precision scales).
    ///
    /// **Mutation caught:** a scale index, a high-bit position or a sign offset of any of the three
    /// decoders moved by one, or a product taken in another order (the last bit moves).
    #[test]
    fn the_k_quant_decoders_are_the_registry_values_bit_for_bit() {
        use tenta_quant::{
            BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry,
            RegisteredSemanticRef, ScalarByteOrder, decode_block, standard_alias,
        };
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let halves = [
            0x3c00_u16, 0x2e66, 0x3555, 0x4200, 0x1400, 0x5640, 0x0400, 0x3a00,
        ];
        for (quant, alias) in [
            (KQuant::Q4, "gguf-q4-k"),
            (KQuant::Q5, "gguf-q5-k"),
            (KQuant::Q6, "gguf-q6-k"),
        ] {
            let storage = RegisteredSemanticRef::of(
                registry
                    .resolve(&standard_alias(&registry, alias).expect("alias"))
                    .expect("storage"),
            )
            .expect("reference");
            for _ in 0..400 {
                let mut block: Vec<u8> = (0..quant.block_bytes())
                    .map(|_| (next() >> 24) as u8)
                    .collect();
                let (first, second) = match quant {
                    KQuant::Q6 => (208, 208),
                    _ => (0, 2),
                };
                let a = halves[(next() % 8) as usize];
                let b = halves[(next() % 8) as usize];
                block[first..first + 2].copy_from_slice(&a.to_le_bytes());
                if second != first {
                    block[second..second + 2].copy_from_slice(&b.to_le_bytes());
                }
                let mut bits = [0_u32; 256];
                let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                    blocks: 1,
                    input_bytes: block.len() as u64,
                    output_elements: 256,
                });
                let expected = decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: &block,
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut bits,
                    &mut budget,
                )
                .expect("registry decode");
                let mut ours = [0.0_f32; 256];
                quant.decode(&block, &mut ours).expect("hand decode");
                for (index, (mine, theirs)) in ours.iter().zip(expected.bits()).enumerate() {
                    assert_eq!(mine.to_bits(), *theirs, "{alias} element {index}");
                }
            }
        }
    }

    /// **The dense `qwen3` profile's K-quant rows (`Q6_K` 8, `Q5_K` 121) and the Gemma rows (`Q4_K`
    /// 7) decode a row of interleaved blocks to the registry's values**, bit for bit (TF-P02-137):
    /// each block of the arena is a random block generated from its own (row, step), so the expected
    /// values come from the generator and the registry, never from the decoder's addressing rule.
    /// Rows straddle the 32-row interleave groups; a padding row and a short arena refuse.
    ///
    /// **Mutation caught:** an interleave group, a step stride or a row offset moved, or a code
    /// mapped to the wrong decoder.
    #[test]
    fn interleaved_k_quant_rows_decode_to_the_registry_values() {
        use tenta_quant::{
            BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry,
            RegisteredSemanticRef, ScalarByteOrder, decode_block, standard_alias,
        };
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let halves = [0x3c00_u16, 0x2e66, 0x3555, 0x1400, 0x3a00];
        let generate = |row: usize, step: usize, bytes: usize, scales: &[usize]| -> Vec<u8> {
            let mut state = 0x9e37_79b9_u64 ^ ((row as u64) << 20) ^ ((step as u64) << 4) ^ 1;
            let mut block: Vec<u8> = (0..bytes)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 24) as u8
                })
                .collect();
            for (n, &at) in scales.iter().enumerate() {
                let half = halves[(row + step + n) % halves.len()];
                block[at..at + 2].copy_from_slice(&half.to_le_bytes());
            }
            block
        };
        for (code, quant, alias, scales) in [
            (8_u32, KQuant::Q6, "gguf-q6-k", &[208_usize][..]),
            (
                tenta_core_types::encoding_code::Q5_K_RESIDENT,
                KQuant::Q5,
                "gguf-q5-k",
                &[0, 2][..],
            ),
            (7, KQuant::Q4, "gguf-q4-k", &[0, 2][..]),
        ] {
            let storage = RegisteredSemanticRef::of(
                registry
                    .resolve(&standard_alias(&registry, alias).expect("alias"))
                    .expect("storage"),
            )
            .expect("reference");
            let bytes = quant.block_bytes();
            let (stored, real, steps) = (128_usize, 70_usize, 2_usize);
            let mut source = source();
            source.destination_encoding = code;
            source.destination_columns = (steps * 256) as u32;
            source.destination_rows = stored as u32;
            source.destination_row_padding = (stored - real) as u32;
            source.destination_block_bytes = bytes as u32;
            source.destination_length = (stored * steps * bytes) as u64;
            let mut arena = vec![0_u8; 256 + stored * steps * bytes];
            // Group-major, then step, then the row's place in its group of 32: the producer's
            // interleave written out as three loops.
            let mut at = 256;
            for group in 0..stored / 32 {
                for step in 0..steps {
                    for lane in 0..32 {
                        let row = group * 32 + lane;
                        arena[at..at + bytes].copy_from_slice(&generate(row, step, bytes, scales));
                        at += bytes;
                    }
                }
            }
            let (first, rows) = (30, 5);
            let mut output = vec![0.0_f32; rows * steps * 256];
            decode_rows(&source, &arena, first, rows, &mut output)
                .expect("interleaved K-quant rows");
            for row in first..first + rows {
                for step in 0..steps {
                    let block = generate(row, step, bytes, scales);
                    let mut bits = [0_u32; 256];
                    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                        blocks: 1,
                        input_bytes: bytes as u64,
                        output_elements: 256,
                    });
                    let expected = decode_block(
                        &registry,
                        &storage,
                        BlockInput {
                            bytes: &block,
                            offset: 0,
                            order: ScalarByteOrder::Little,
                        },
                        &mut bits,
                        &mut budget,
                    )
                    .expect("registry decode");
                    let at = ((row - first) * steps + step) * 256;
                    for (index, (mine, theirs)) in
                        output[at..at + 256].iter().zip(expected.bits()).enumerate()
                    {
                        assert_eq!(
                            mine.to_bits(),
                            *theirs,
                            "{alias} row {row} step {step} {index}"
                        );
                    }
                }
            }
            let mut one = vec![0.0_f32; steps * 256];
            assert!(decode_rows(&source, &arena, real, 1, &mut one).is_err());
            assert!(decode_rows(&source, &arena[..arena.len() - 1], 0, 1, &mut one).is_err());
        }
    }

    #[test]
    fn independently_placed_groups_steps_signs_and_padding_decode_exactly() {
        let source = source();
        let mut arena = vec![0x80; 256 + source.destination_length as usize];
        // These addresses are literal group starts, not calls to the decoder's addressing rule.
        for (at, scale, signed) in [
            (256 + 31 * 272, 0x3c00_u16, -7_i8),
            (256 + 32 * 272 + 31 * 272, 0x4000, 11),
            (256 + 64 * 272, 0x3800, 13),
            (256 + 96 * 272, 0x4400, -17),
        ] {
            for q in 0..8 {
                arena[at + q * 2..at + q * 2 + 2].copy_from_slice(&scale.to_le_bytes());
            }
            arena[at + 16..at + 272].fill((signed as u8) ^ 0x80);
        }
        let mut answer = vec![0.0; 2 * 512];
        decode_rows(&source, &arena, 31, 2, &mut answer).expect("group boundary");
        assert!(answer[..256].iter().all(|x| *x == -7.0));
        assert!(answer[256..512].iter().all(|x| *x == 22.0));
        assert!(answer[512..768].iter().all(|x| *x == 6.5));
        assert!(answer[768..].iter().all(|x| *x == -68.0));
        assert!(decode_rows(&source, &arena, 64, 1, &mut answer[..512]).is_err());
    }

    #[test]
    fn foreign_stride_short_arena_and_nonfinite_scale_refuse() {
        let mut source = source();
        let mut arena = vec![0; 256 + source.destination_length as usize];
        let mut output = vec![0.0; 512];
        source.destination_block_bytes = 1088;
        assert!(decode_rows(&source, &arena, 0, 1, &mut output).is_err());
        source.destination_block_bytes = 272;
        assert!(decode_rows(&source, &arena[..arena.len() - 1], 0, 1, &mut output).is_err());
        arena[256..258].copy_from_slice(&0x7c00_u16.to_le_bytes());
        assert!(decode_rows(&source, &arena, 0, 1, &mut output).is_err());
    }

    #[test]
    fn affine_literal_half_split_groups_tails_and_single_rounding_are_exact() {
        for bits in [4_u32, 8] {
            let step = 16 + 16 * bits as usize;
            let mut source = source();
            source.source_encoding = 184;
            source.source_dimensions = vec![256 * u64::from(bits) / 32, 64];
            source.destination_encoding = 185;
            source.destination_columns = 256;
            source.destination_block_bytes = step as u32;
            source.destination_length = (128 * 2 * step) as u64;
            let mut arena = vec![0; 256 + source.destination_length as usize];
            let mut expected = Vec::new();
            for (row, starts) in [(31_usize, [31, 63]), (32, [64, 96])] {
                for (ordinal, block_index) in starts.into_iter().enumerate() {
                    let start = 256 + block_index * step;
                    let block = &mut arena[start..start + step];
                    let pairs = [(f32::from_bits(0x3f80_0001), -3.0_f32), (-0.125, 1.75)];
                    for (group, &(scale, bias)) in pairs.iter().enumerate() {
                        block[group * 8..group * 8 + 4].copy_from_slice(&scale.to_le_bytes());
                        block[group * 8 + 4..group * 8 + 8].copy_from_slice(&bias.to_le_bytes());
                    }
                    let codes: Vec<u8> = (0..128)
                        .map(|column| ((row + column * 7 + ordinal * 13) & ((1 << bits) - 1)) as u8)
                        .collect();
                    // Literal stored chunk sequence; it does not call a resident address helper.
                    for (stored, chunk) in [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]
                        .into_iter()
                        .enumerate()
                    {
                        let run = &codes[chunk * 8..chunk * 8 + 8];
                        let start = 16 + stored * bits as usize;
                        if bits == 8 {
                            block[start..start + 8].copy_from_slice(run);
                        } else {
                            for (pair, values) in run.as_chunks::<2>().0.iter().enumerate() {
                                block[start + pair] = values[0] | values[1] << 4;
                            }
                        }
                    }
                    for (column, &code) in codes.iter().enumerate() {
                        let (scale, bias) = pairs[column / 64];
                        expected
                            .push((f64::from(scale) * f64::from(code) + f64::from(bias)) as f32);
                    }
                }
            }
            let mut output = vec![0.0; 512];
            decode_rows(&source, &arena, 31, 2, &mut output).expect("affine boundary");
            assert_eq!(
                output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert!(decode_rows(&source, &arena, 64, 1, &mut output[..256]).is_err());
            assert!(decode_rows(&source, &arena[..arena.len() - 1], 31, 2, &mut output).is_err());
            let block = 256 + 31 * step;
            arena[block..block + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
            assert!(decode_rows(&source, &arena, 31, 1, &mut output[..256]).is_err());
            arena[block..block + 4].copy_from_slice(&1.0_f32.to_le_bytes());
            arena[block + 4..block + 8].copy_from_slice(&f32::NAN.to_le_bytes());
            assert!(decode_rows(&source, &arena, 31, 1, &mut output[..256]).is_err());
        }
        let scale = f32::from_bits(0x3f80_0001);
        let expected = (f64::from(scale) * 3.0 - 3.0) as f32;
        assert_ne!((scale * 3.0 - 3.0).to_bits(), expected.to_bits());
    }

    #[test]
    fn affine_uncomputed_bits_or_groups_refuse_before_reading_output() {
        for (bits, group) in [(2_u32, 64), (3, 64), (5, 64), (6, 64), (4, 32), (8, 128)] {
            let setting = tenta_execution_artifact::AffineResident::new(bits, group)
                .expect("registered setting");
            let mut source = source();
            source.source_encoding = 184;
            source.source_dimensions = vec![512 * u64::from(bits) / 32, 64];
            source.destination_encoding = 185;
            source.destination_block_bytes = setting.step_bytes() as u32;
            source.destination_length = (128 * 4 * setting.step_bytes()) as u64;
            let mut output = [77.0; 512];
            assert!(decode_rows(&source, &[], 0, 1, &mut output).is_err());
            assert_eq!(output, [77.0; 512]);
        }
    }
}
