// =============================================================================
// File: draft_head.rs
// Description: The drafter's own copy of the target's BF16 vocabulary head, in MXFP4 (TF-P02-095
//              S17): a draft reads a quarter of the bytes for its proposals' logits, and the
//              target's verify pass, which decides every committed token, keeps the BF16 head.
// Example: let bytes = mxfp4_steps_of_bf16(&bf16_steps)?;
// =============================================================================

//! **Why a draft may read an approximate head.** A drafter proposes; the target's verify pass
//! reads the target's own head and commits only its own greedy choices, so a proposal made from
//! other logits can change how many tokens a round accepts and never which tokens are committed.
//! The DFlash 2 selector reads the head's sixteen largest logits of a proposal row and walks its
//! codebooks over them; this copy only moves those logits by the head's MXFP4 rounding.
//!
//! **The copy.** The resident BF16 head is a sequence of 512-byte steps — 256 values of one row in
//! the lane order [`tenta_execution_artifact::bf16_resident_offset`] names — in the interleaved
//! order of its plane (thirty-two rows a group, step-major inside a group). The MXFP4 plane of the
//! same rows has the same order of 136-byte steps, so step `i` of one is step `i` of the other.
//! Each 32-value block takes the scale the W4A4 profile's activation quantization takes (Quark's
//! even scale: the block maximum rounded to one mantissa bit, ties away, then `2^(E - 2)`), held
//! inside [`tenta_execution_artifact::MXFP4_EXACT_SCALES`] so the card's product reads it exactly,
//! and each value the E2M1 code nearest to it, ties to the even code, saturated at six.

use std::io;

use tenta_execution_artifact::{
    BF16_STEP_BYTES, MXFP4_EXACT_SCALES, MXFP4_STEP_BYTES, bf16_resident_offset, relay_mxfp4_step,
};

/// Bytes of one ggml `block_mxfp4`: the scale, then sixteen bytes of two codes each.
const GGML_BLOCK_BYTES: usize = 17;

/// **The E2M1 code nearest to `y`** (`|y|` already divided by the block's scale), ties to the even
/// code, saturated at six; the sign is the value's unless the code is zero.
fn e2m1_code(y: f32) -> u8 {
    let magnitude = y.abs();
    // the codes 0..=7 are 0, 0.5, 1, 1.5, 2, 3, 4, 6
    let code = if magnitude < 2.0 {
        // steps of a half: rndne(2|y|) half-steps
        (2.0 * magnitude).round_ties_even() as u8
    } else if magnitude < 4.0 {
        // steps of one from two: codes 4 (2), 5 (3), and 6 (4) at a round up
        2 + magnitude.round_ties_even() as u8
    } else {
        // steps of two from four, saturated at six: code 6 (4) or 7 (6)
        let doubled = (0.5 * magnitude).round_ties_even() * 2.0;
        if doubled >= 6.0 { 7 } else { 6 }
    };
    if code == 0 {
        0
    } else if y.is_sign_negative() {
        code | 8
    } else {
        code
    }
}

/// **The E8M0 scale byte of a block whose largest magnitude is `amax`**: Quark's even scale, the
/// exponent of `amax` rounded to one mantissa bit (ties away from zero) less two, clamped into the
/// scales the card's half-precision product reads exactly.
fn block_scale(amax: f32) -> u8 {
    let exponent = ((amax.to_bits().wrapping_add(0x0020_0000) >> 23) & 0xff) as i32;
    let biased = (exponent - 2).clamp(
        i32::from(*MXFP4_EXACT_SCALES.start()),
        i32::from(*MXFP4_EXACT_SCALES.end()),
    );
    biased as u8
}

/// **One resident BF16 step as one resident MXFP4 step**: the step's 256 values read out of their
/// lane order, quantized block by block, and relaid by the transcoder's own
/// [`relay_mxfp4_step`].
pub fn mxfp4_step_of_bf16(bf16: &[u8], mxfp4: &mut [u8]) -> io::Result<()> {
    if bf16.len() != BF16_STEP_BYTES || mxfp4.len() != MXFP4_STEP_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a BF16 step is 512 bytes and an MXFP4 step 136",
        ));
    }
    let value = |element: usize| {
        let at = bf16_resident_offset(element);
        f32::from_bits(u32::from(u16::from_le_bytes([bf16[at], bf16[at + 1]])) << 16)
    };
    let mut ggml = [0_u8; 8 * GGML_BLOCK_BYTES];
    for block in 0..8 {
        let values: [f32; 32] = std::array::from_fn(|index| value(32 * block + index));
        let amax = values
            .iter()
            .fold(0.0_f32, |largest, value| largest.max(value.abs()));
        let scale = block_scale(amax);
        let inverse = f32::from_bits(u32::from(254 - scale) << 23);
        let out = &mut ggml[block * GGML_BLOCK_BYTES..(block + 1) * GGML_BLOCK_BYTES];
        out[0] = scale;
        for j in 0..16 {
            let low = e2m1_code(values[j] * inverse);
            let high = e2m1_code(values[j + 16] * inverse);
            out[1 + j] = low | (high << 4);
        }
    }
    relay_mxfp4_step(&ggml, mxfp4).map_err(|error| io::Error::other(error.to_string()))
}

/// **Every step of a run of resident BF16 steps as MXFP4**, in order, on `threads` threads.
pub fn mxfp4_steps_of_bf16(bf16: &[u8], threads: usize) -> io::Result<Vec<u8>> {
    if !bf16.len().is_multiple_of(BF16_STEP_BYTES) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a run of BF16 steps is a whole number of 512-byte steps",
        ));
    }
    let steps = bf16.len() / BF16_STEP_BYTES;
    let mut out = vec![0_u8; steps * MXFP4_STEP_BYTES];
    let per = steps.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| -> io::Result<()> {
        let workers: Vec<_> = bf16
            .chunks(per * BF16_STEP_BYTES)
            .zip(out.chunks_mut(per * MXFP4_STEP_BYTES))
            .map(|(source, destination)| {
                scope.spawn(move || -> io::Result<()> {
                    for (from, to) in source
                        .as_chunks::<BF16_STEP_BYTES>()
                        .0
                        .iter()
                        .zip(destination.as_chunks_mut::<MXFP4_STEP_BYTES>().0.iter_mut())
                    {
                        mxfp4_step_of_bf16(from, to)?;
                    }
                    Ok(())
                })
            })
            .collect();
        for worker in workers {
            worker
                .join()
                .map_err(|_| io::Error::other("a head conversion thread panicked"))??;
        }
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{e2m1_code, mxfp4_step_of_bf16};
    use tenta_execution_artifact::bf16_resident_offset;

    /// The E2M1 value of a code.
    fn decoded(code: u8) -> f32 {
        let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
        if code & 8 != 0 { -magnitude } else { magnitude }
    }

    /// **Every code is the nearest, ties to the even code, saturated at six.**
    ///
    /// Mutation caught: ties away from zero (`0.25` would be `0.5`, `2.5` would be `3`), no
    /// saturation (`7` would wrap), a negative zero code.
    #[test]
    fn each_value_takes_its_nearest_code_ties_to_even() {
        for (y, expected) in [
            (0.0, 0.0),
            (0.25, 0.0),
            (0.26, 0.5),
            (0.75, 1.0),
            (1.25, 1.0),
            (1.75, 2.0),
            (2.5, 2.0),
            (3.5, 4.0),
            (5.0, 4.0),
            (5.1, 6.0),
            (100.0, 6.0),
            (-1.4, -1.5),
            (-0.1, 0.0),
        ] {
            let code = e2m1_code(y);
            assert_eq!(decoded(code), expected, "{y}");
            if expected == 0.0 {
                assert_eq!(code, 0, "{y} is the positive zero code");
            }
        }
    }

    /// **A step's values come back within the block's half step, from the right lanes.**
    ///
    /// Each value of a 256-element step is placed by the BF16 lane order and read back out of the
    /// MXFP4 resident order the product reads (`8 + 64·half + 4·group + byte`, element `byte` low
    /// and `byte + 4` high, scale `group / 2`); the decoded weight is within half a code step of
    /// the value, a code step being the block's scale times the gap at that magnitude.
    #[test]
    fn a_step_decodes_to_its_values_within_a_code_step() {
        let mut bf16 = [0_u8; 512];
        let value = |element: usize| {
            let raw = ((element * 37 + 11) % 97) as f32 - 48.0;
            raw * if (element / 32).is_multiple_of(2) {
                0.01
            } else {
                0.0003
            }
        };
        for element in 0..256 {
            let bits = (value(element).to_bits() >> 16) as u16;
            let at = bf16_resident_offset(element);
            bf16[at..at + 2].copy_from_slice(&bits.to_le_bytes());
        }
        let mut mx = [0_u8; 136];
        mxfp4_step_of_bf16(&bf16, &mut mx).expect("a step");
        for element in 0..256 {
            let (group, within) = (element / 16, element % 16);
            let (half, index) = (within / 8, within % 8);
            let byte = mx[8 + 64 * half + 4 * group + index % 4];
            let code = if index < 4 { byte & 15 } else { byte >> 4 };
            let scale = f32::from_bits(u32::from(mx[group / 2]) << 23);
            let weight = decoded(code) * scale;
            let exact = f32::from_bits(value(element).to_bits() >> 16 << 16);
            assert!(
                (weight - exact).abs() <= scale + 1e-12,
                "element {element}: {weight} for {exact} at scale {scale}"
            );
        }
    }
}
