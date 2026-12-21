// =============================================================================
// File: packed_lanes.rs
// Description: Lower registered K and IQ storage maps for a 256-value device block.
// Example: let plan = packed_lanes::compile(&registry, 16)?;
// =============================================================================

//! Local kernel parameters only. Resolve the standard storage first. Keep
//! the original block bytes and literal books. Each lane needs at most two
//! contiguous bit runs per field, in order from low to high significance.

use crate::{
    BlockCodes, BlockGridMultiplier, BlockGridShift, BlockGridSigns, BlockIntegerParameters,
    BlockReconstruction, NumericRegistry, RegisteredSemanticRef, standard_alias,
};

fn field(bits: &[u32]) -> Option<u32> {
    let mut packed = 0;
    let mut rest = bits;
    for shift in [0, 16] {
        let Some(&base) = rest.first() else { break };
        let count = rest
            .iter()
            .enumerate()
            .take_while(|&(i, &v)| v == base + i as u32)
            .count();
        if base >= 2048 || count > 15 || (base as usize % 8) + count > 16 {
            return None;
        }
        packed |= (base | (count as u32) << 11) << shift;
        rest = rest.get(count..)?;
    }
    (rest.is_empty() && packed != 0).then_some(packed)
}

fn parameter(params: &BlockIntegerParameters, lane: usize) -> Option<u32> {
    let slot = usize::from(*params.output_parameters().get(lane)?);
    field(params.bit_positions().get(slot)?)
}

fn storage_name(ggml: u32) -> Option<&'static str> {
    let name = match ggml {
        12 => "gguf-q4-k",
        13 => "gguf-q5-k",
        14 => "gguf-q6-k",
        16 => "gguf-iq2-xxs",
        17 => "gguf-iq2-xs",
        18 => "gguf-iq3-xxs",
        19 => "gguf-iq1-s",
        21 => "gguf-iq3-s",
        22 => "gguf-iq2-s",
        23 => "gguf-iq4-xs",
        _ => return None,
    };
    Some(name)
}

/// Build the device table for an original GGUF type. Four little-endian
/// words per lane describe the code, multiplier, auxiliary field and literal
/// coordinate. A run uses eleven bits of bit offset followed by its width.
/// The auxiliary field selects the minimum, sign or eighth shift. A 128-byte
/// sign book follows all lanes, then the type's unmodified literal bytes.
/// No consumer may use these parameters for a different storage type.
pub fn compile(registry: &NumericRegistry, ggml: u32) -> Option<Vec<u8>> {
    let name = storage_name(ggml)?;
    let id = standard_alias(registry, name).ok()?;
    let storage = RegisteredSemanticRef::of(registry.resolve(&id).ok()?).ok()?;
    let block = registry
        .require_standard_block_storage(&storage, name)
        .ok()?;
    let book = |id| {
        registry
            .resolve_literal_codebook(id)
            .ok()
            .map(|b| b.raw_little_endian())
    };
    let mut out = Vec::with_capacity(256 * 16 + 128);
    let mut mask = &[0u8; 128][..];
    let mut grid = &[][..];
    for lane in 0..256 {
        let (code, mut coord) = match block.codes() {
            BlockCodes::Integer { bit_positions, .. } => (field(bit_positions.get(lane)?)?, 0),
            BlockCodes::Grid {
                index_bit_positions,
                output_lanes,
                ..
            } => {
                let index = output_lanes.get(lane)?;
                (
                    field(index_bit_positions.get(usize::from(index.index_field))?)?,
                    u32::from(index.lane),
                )
            }
        };
        let (scale, aux) = match block.reconstruction() {
            BlockReconstruction::ExactF16MappedIntegerProductMinusF16Mapped {
                multipliers,
                subtrahend_multipliers,
                ..
            } => (
                parameter(multipliers, lane)?,
                parameter(subtrahend_multipliers, lane)?,
            ),
            BlockReconstruction::ExactF16MappedIntegerProduct { multipliers } => {
                (parameter(multipliers, lane)?, 0)
            }
            BlockReconstruction::ExactF16MappedLiteralLookup {
                codebook,
                multipliers,
            } => {
                grid = book(codebook)?;
                (parameter(multipliers, lane)?, 0)
            }
            BlockReconstruction::ExactF16Grid {
                codebook,
                multiplier: BlockGridMultiplier::Odd { parameters },
                shift,
                signs,
                ..
            } => {
                grid = book(codebook)?;
                let aux = match (signs, shift) {
                    (
                        BlockGridSigns::Direct {
                            bit_positions,
                            output_parameters,
                        },
                        BlockGridShift::None,
                    )
                    | (
                        BlockGridSigns::None,
                        BlockGridShift::OneEighth {
                            bit_positions,
                            output_parameters,
                        },
                    ) => field(&[*bit_positions.get(usize::from(*output_parameters.get(lane)?))?])?,
                    (BlockGridSigns::MaskLookup(lookup), BlockGridShift::None) => {
                        mask = book(&lookup.codebook)?;
                        coord |= u32::from(*lookup.output_bits.get(lane)?) << 8;
                        parameter(&lookup.indices, lane)?
                    }
                    _ => return None,
                };
                (parameter(parameters, lane)?, aux)
            }
            _ => return None,
        };
        for word in [code, scale, aux, coord] {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    if mask.len() != 128 {
        return None;
    }
    out.extend_from_slice(mask);
    out.extend_from_slice(grid);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, ScalarByteOrder, decode_block,
        fp16_to_f32,
    };

    fn sample(code: u32, table: &[u8], data: &[u8], i: usize) -> f32 {
        let extract = |run: u32| {
            let base = (run & 2047) as usize;
            let width = ((run >> 11) & 15) as usize;
            (0..width).fold(0, |acc, j| {
                acc | (u32::from(data[(base + j) / 8] >> ((base + j) % 8) & 1) << j)
            })
        };
        let [a, b, c, coord] = table.as_chunks::<16>().0[i]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let unpack = |w: u32| extract(w) | (extract(w >> 16) << ((w >> 11) & 15));
        let q = unpack(a) as usize;
        let m = unpack(b) as i32;
        let aux = unpack(c) as usize;
        let half =
            |offset: usize| fp16_to_f32(u16::from_le_bytes([data[offset], data[offset + 1]]));
        let d = half(if code == 14 { 208 } else { 0 });
        let grid = &table[4224..];
        match code {
            12 | 13 => d * (m * q as i32) as f32 - half(2) * aux as f32,
            14 => d * f32::from(m as i8) * (q as i32 - 32) as f32,
            23 => d * (m - 32) as f32 * f32::from(grid[q] as i8),
            _ => {
                let width = if matches!(code, 18 | 21) { 4 } else { 8 };
                let value = grid[q * width + (coord as usize & 255)];
                let scale = d * (2 * m + 1) as f32;
                if code == 19 {
                    return scale
                        * (f32::from(value as i8) + if aux == 0 { 0.125 } else { -0.125 });
                }
                let sign = if matches!(code, 16..=18) {
                    (table[4096 + aux] >> (coord >> 8)) & 1
                } else {
                    aux as u8
                };
                let denom = match code {
                    21 => 1.,
                    18 => 4.,
                    _ => 8.,
                };
                scale * f32::from(value) * if sign == 0 { 1. / denom } else { -1. / denom }
            }
        }
    }

    #[test]
    fn device_maps_match_registered_blocks() {
        let registry = NumericRegistry::with_standard_formats().unwrap();
        for code in [12, 13, 14, 16, 17, 18, 19, 21, 22, 23] {
            let plan = compile(&registry, code).unwrap_or_else(|| panic!("missing type {code}"));
            let id = standard_alias(&registry, storage_name(code).unwrap()).unwrap();
            let storage = RegisteredSemanticRef::of(registry.resolve(&id).unwrap()).unwrap();
            let len = registry
                .resolve_block_storage(&storage)
                .unwrap()
                .block_bytes();
            let mut data = vec![0; len as usize];
            let mut seed = 12345678_u32;
            for k in 0..32 {
                for byte in &mut data {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *byte = (seed >> 24) as u8;
                }
                let offset = if code == 14 { 208 } else { 0 };
                data[offset..offset + 2]
                    .copy_from_slice(&(if k % 2 == 0 { 0x3882u16 } else { 0xc043 }).to_le_bytes());
                if code == 12 || code == 13 {
                    data[2..4].copy_from_slice(&0x3157u16.to_le_bytes());
                }
                let mut expected = [0; 256];
                let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                    blocks: 1,
                    input_bytes: len,
                    output_elements: 256,
                });
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: &data,
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut expected,
                    &mut budget,
                )
                .unwrap();
                for (i, &word) in expected.iter().enumerate() {
                    assert_eq!(
                        sample(code, &plan, &data, i).to_bits(),
                        word,
                        "type={code} case={k} lane={i}"
                    );
                }
            }
        }
        for code in [0, 8, 15, 20, 30, 39, u32::MAX] {
            assert!(compile(&registry, code).is_none());
        }
    }
}
