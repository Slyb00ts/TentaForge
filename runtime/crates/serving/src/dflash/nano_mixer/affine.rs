// =============================================================================
// File: affine.rs
// Description: Compact the verified Nano mixer projections in producer order.
// Example: affine::compact(&mut bytes)?;
// =============================================================================

//! Each 32-row band can overwrite its BF16 source once all its codes are
//! ready. The high water mark is one output band of the five-tap matrix.
//! Read-only files and the target's own vocabulary are never rewritten.

use super::{NanoMixer, ServingResult, refused};
use tenta_execution_artifact::{AFFINE_STEP_COLUMNS as WIDTH, INTERLEAVE_ROWS as STRIP};

const PAIR_BYTES: usize = size_of::<[f32; 2]>();
const COEFFICIENT_BYTES: usize = (WIDTH / 64) * PAIR_BYTES;
const STEP: usize = COEFFICIENT_BYTES + WIDTH / 2;

fn rounded(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// Return the stored coefficients. Each group has an endpoint and an
/// integral number of steps to zero, unless even the endpoint rounds to zero.
fn grid(values: &[f32; 64]) -> (f32, f32) {
    let low = values.iter().copied().fold(f32::INFINITY, f32::min);
    let high = values.iter().copied().fold(0.0, f32::max);
    let spacing = ((high - low) / 15.0).max(1.0e-7);
    let (outer, direction) = if -low > high {
        (low, spacing)
    } else {
        (high, -spacing)
    };
    let zero = (outer / direction).round();
    if zero == 0.0 {
        (direction, 0.0)
    } else {
        (outer / zero, outer)
    }
}

/// One ADR-0016 affine resident step. Quantize with the unrounded
/// coefficients, then write their BF16-rounded values as lossless FP32.
fn pack(words: &[u8; WIDTH * 2], out: &mut [u8]) -> ServingResult<()> {
    if out.len() != STEP {
        return Err(refused("wrong length for a Nano mixer projection step"));
    }
    let (header, codes) = out.split_at_mut(COEFFICIENT_BYTES);
    let (even, odd) = codes.split_at_mut(32);
    let groups = words
        .as_chunks::<128>()
        .0
        .iter()
        .zip(header.as_chunks_mut::<PAIR_BYTES>().0)
        .zip(
            even.as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(odd.as_chunks_mut::<16>().0),
        );
    for ((raw, coefficients), (even, odd)) in groups {
        let mut values = [0.0; 64];
        for (v, &[low, high]) in values.iter_mut().zip(raw.as_chunks::<2>().0) {
            *v = f32::from_le_bytes([0, 0, low, high]);
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(refused("non-finite Nano mixer projection"));
        }
        let (step, origin) = grid(&values);
        let s = rounded(step);
        let b = rounded(origin);
        if !s.is_finite() || s == 0.0 || !b.is_finite() {
            return Err(refused("invalid affine coefficients for Nano mixer"));
        }
        let (scale, bias) = coefficients.split_at_mut(4);
        scale.copy_from_slice(&s.to_le_bytes());
        bias.copy_from_slice(&b.to_le_bytes());
        let index = |v: f32| (((v - origin) / step).round() as u8).min(15);
        // Interleave runs of eight from the two halves of the resident step.
        let runs = even
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(odd.as_chunks_mut::<4>().0)
            .flat_map(|(e, o)| [e, o]);
        for (dest, chunk) in runs.zip(values.as_chunks::<8>().0) {
            for (dst, &[x, y]) in dest.iter_mut().zip(chunk.as_chunks::<2>().0) {
                *dst = index(x) | (index(y) << 4);
            }
        }
    }
    Ok(())
}

pub(super) fn compact(bytes: &mut Vec<u8>) -> ServingResult<()> {
    if bytes.len() as u64 != NanoMixer::BYTES {
        return Err(refused("wrong length for the original Nano mixer payload"));
    }
    let bad_layout = || refused("projection outside the Nano mixer image");
    let mut buffer = vec![0_u8; STRIP * (15_360 / WIDTH) * STEP];
    let mut source = 0;
    let mut destination = 0;
    for (start, width, rows) in NanoMixer::PROJECTIONS {
        bytes.copy_within(source..start, destination);
        destination += start - source;
        let steps = width / WIDTH;
        let scratch = buffer
            .get_mut(..steps * STRIP * STEP)
            .ok_or_else(bad_layout)?;
        source = start;
        for _ in 0..rows / STRIP {
            let end = source + STRIP * width * 2;
            let block = bytes
                .get(source..end)
                .ok_or_else(bad_layout)?
                .as_chunks::<{ WIDTH * 2 }>()
                .0;
            for (i, row) in block.chunks_exact(steps).enumerate() {
                for (column, input) in row.iter().enumerate() {
                    let at = (column * STRIP + i) * STEP;
                    pack(
                        input,
                        scratch.get_mut(at..at + STEP).ok_or_else(bad_layout)?,
                    )?;
                }
            }
            source = end;
            bytes
                .get_mut(destination..destination + scratch.len())
                .ok_or_else(bad_layout)?
                .copy_from_slice(scratch);
            destination += scratch.len();
        }
    }
    bytes.copy_within(source.., destination);
    let length = destination + bytes.len() - source;
    if length as u64 != NanoMixer::AFFINE_BYTES {
        return Err(refused("bad affine image length for the Nano mixer"));
    }
    bytes.truncate(length);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_affine_groups_keep_their_own_codes_and_polarity() {
        let resident = tenta_execution_artifact::AffineResident::new(4, 64).unwrap();
        assert_eq!(resident.header_bytes(), COEFFICIENT_BYTES);
        assert_eq!(resident.step_bytes(), STEP);
        let word = |i: usize| {
            let n = (i / 8 + 5 * i) % 16;
            if i < 64 { -(n as f32) } else { n as f32 / 4.0 }
        };
        let raw = std::array::from_fn(|i| word(i / 2).to_le_bytes()[2 + i % 2]);
        let mut step = [0xaa; STEP];
        pack(&raw, &mut step).unwrap();
        for i in 0..128 {
            let at = 8 * (i / 64);
            let value = |a| f32::from_le_bytes(step[a..a + 4].try_into().unwrap());
            let chunk = i / 8;
            let off = COEFFICIENT_BYTES + 4 * ((chunk & 1) * 8 + chunk / 2) + i % 8 / 2;
            let q = (step[off] >> ((i % 2) * 4)) & 15;
            let reconstructed = value(at).mul_add(f32::from(q), value(at + 4));
            assert_eq!(word(i), reconstructed);
        }
    }

    #[test]
    fn quantization_ties_use_the_grid_before_coefficient_rounding() {
        let mut values = [0.0; 64];
        values[0] = 15.0;
        values[1] = -15.0;
        assert_eq!(grid(&values), (-1.875, 15.0));
        values.fill(0.0);
        assert_eq!(grid(&values), (-1e-7, 0.0));
        assert_eq!(rounded(f32::from_bits(0x3f80_8000)), 1.0);
        assert_eq!(rounded(f32::from_bits(0x3f81_8000)).to_bits(), 0x3f82_0000);
        // The first step is 1/15. Rounding that step before selecting
        // the codes gives 4 for the second value instead of 5.
        let mut words = [0.0_f32; WIDTH];
        words[0] = -1.0;
        words[1] = -179.0 / 256.0;
        words[64] = 15.0;
        words[65] = 14.5;
        let input = std::array::from_fn(|i| words[i / 2].to_le_bytes()[2 + i % 2]);
        let mut out = [0; STEP];
        pack(&input, &mut out).unwrap();
        assert_eq!(&out[0..4], &0x3d89_0000_u32.to_le_bytes());
        assert_eq!(out[COEFFICIENT_BYTES], 0x50);
        assert_eq!(out[COEFFICIENT_BYTES + 16], 0x10);

        let mut raw = [0; 256];
        raw[1] = 0x7f;
        raw[0] = 0xc0;
        assert!(pack(&raw, &mut [0; STEP]).is_err());
        assert!(compact(&mut vec![0; 128]).is_err());
    }
}
