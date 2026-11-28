// =============================================================================
// File: mxfp4.rs
// Description: The OCP microscaling FP4 format as the Quark W4A4 export defines it: E2M1 codes
//              under one E8M0 power-of-two scale per 32 elements, the GGUF block that stores it,
//              and Quark's dynamic activation quantize-dequantize (`scale_calculation_mode: even`,
//              `round_method: half_even`), written from the definitions alone.
// Example: let mut block = [0.3_f32; 32]; quark_mxfp4_qdq(&mut block);
// =============================================================================

//! **What is exact here.** An MXFP4 element is `E2M1 · 2^(e − 127)`: a sign, one of the eight
//! magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` and a power of two (OCP Microscaling Formats v1.0,
//! sections 5.3.3 and 5.4.1). Every such value with `1 ≤ e ≤ 254` is an `f32`, so decoding a
//! weight is exact. E8M0 `0xff` is NaN.
//!
//! **The activation quantize-dequantize is Quark's own definition**, read from the published
//! `amd-quark` 0.13 wheel (`quark/torch/quantization/utils.py::even_round` and
//! `quark/torch/kernel/hw_emulation/csrc/mx/funcs.cuh::fake_quantize_element`, MIT), which is the
//! version the checkpoint declares (`quantization_config.version = 0.13+unknown`), and which
//! vLLM's emulated W4A4 path calls. For a block of 32 `f32` values:
//!
//! 1. `amax = max |x|`. Its `f32` bits plus `2^21`, masked to sign and exponent: the magnitude
//!    rounded to one mantissa bit with ties away from zero, so `[2^n · 1.75, 2^(n+1))` rounds up
//!    to `2^(n+1)` (an exact zero becomes `2^-126`, a NaN stays NaN);
//! 2. `scale = 2^clamp(floor(log2(rounded)) − 2, −127, 127)` — `2` is E2M1's largest exponent;
//! 3. each element `x / scale` is rounded to E2M1, **round half to even on the code's mantissa**
//!    with E2M1's one subnormal step of `0.5`, saturated at `6`; an element whose rounded
//!    magnitude is zero answers `+0` (the sign is not kept, as Quark's kernel does not keep it);
//!    an infinite or NaN element passes through unchanged;
//! 4. the code times `scale`.
//!
//! The division and the final multiplication are by powers of two and so exact in `f32` for every
//! block whose scale is a normal number; the reference computes them as Quark does, in `f32`.

/// Elements one MXFP4 block covers, and so one E8M0 scale.
pub const MXFP4_BLOCK_ELEMENTS: usize = 32;
/// Bytes of the GGUF `MXFP4` block (ggml type 39): the E8M0 scale, then sixteen bytes of codes,
/// element `j` in the low nibble of byte `j` and element `j + 16` in its high nibble.
pub const MXFP4_GGUF_BLOCK_BYTES: usize = 17;

/// The eight E2M1 magnitudes, by the code's low three bits (OCP MX v1.0, table 4).
pub const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// An E2M1 code's value: bit 3 the sign, bits 0..2 the magnitude.
#[must_use]
pub fn e2m1_value(code: u8) -> f32 {
    let magnitude = E2M1_MAGNITUDES[usize::from(code & 7)];
    if code & 8 != 0 { -magnitude } else { magnitude }
}

/// An E8M0 scale's value, `2^(e − 127)`, NaN for `0xff`. `e = 0` is `2^-127`, a subnormal `f32`.
#[must_use]
pub fn e8m0_value(exponent: u8) -> f32 {
    match exponent {
        0xff => f32::NAN,
        0 => f32::from_bits(1 << 22),
        e => f32::from_bits(u32::from(e) << 23),
    }
}

/// **Decodes one GGUF `MXFP4` block** into its 32 values, exactly.
#[must_use]
pub fn decode_gguf_mxfp4_block(
    block: &[u8; MXFP4_GGUF_BLOCK_BYTES],
) -> [f32; MXFP4_BLOCK_ELEMENTS] {
    let scale = e8m0_value(block[0]);
    let mut values = [0.0_f32; MXFP4_BLOCK_ELEMENTS];
    for j in 0..16 {
        let byte = block[1 + j];
        values[j] = e2m1_value(byte & 15) * scale;
        values[j + 16] = e2m1_value(byte >> 4) * scale;
    }
    values
}

/// **Quark's E8M0 block scale for a block whose largest magnitude is `amax`** (`even_round`).
#[must_use]
pub fn quark_even_scale(amax: f32) -> f32 {
    if amax.is_nan() {
        return f32::NAN;
    }
    let rounded = if amax == 0.0 {
        f32::from_bits(1 << 23) // 2^-126, Quark's fill for a zero block
    } else {
        f32::from_bits((amax.to_bits().wrapping_add(1 << 21)) & 0xff80_0000)
    };
    // floor(log2(rounded)) for a value that is now a power of two, or zero, or infinity.
    let exponent: i32 = if rounded == 0.0 {
        i32::MIN
    } else if rounded.is_infinite() {
        i32::MAX
    } else {
        ((rounded.to_bits() >> 23) & 0xff) as i32 - 127
    };
    let unbiased = exponent.saturating_sub(2).clamp(-127, 127);
    if unbiased == -127 {
        f32::from_bits(1 << 22)
    } else {
        f32::from_bits(((unbiased + 127) as u32) << 23)
    }
}

/// **Quark's element rounding to E2M1** (`fake_quantize_element` with `ebits = 2`, `mbits = 1`,
/// `max_norm = 6`, round half to even), transcribed bit for bit.
#[must_use]
pub fn quark_e2m1_round(element: f32) -> f32 {
    const MBITS: i32 = 1;
    const EBITS: i32 = 2;
    let bits = element.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    if exp == 0xff {
        return element;
    }
    let new_bias = (1 << (EBITS - 1)) - 1;
    let mut mantissa = bits & 0x007f_ffff;
    let mut mantissa_bits = 23;
    if exp != 0 {
        mantissa |= 1 << 23;
        mantissa_bits += 1;
    }
    let new_exp = exp - 127 + new_bias;
    let exp_shift = if new_exp > 0 { 0 } else { 1 - new_exp };
    let tail_bits = 23 - MBITS + exp_shift;
    mantissa = shift_and_round(mantissa, tail_bits);
    if mantissa == 0 {
        return 0.0;
    }
    // tail_bits is at most 25 here: a larger one rounded to zero above
    mantissa <<= tail_bits;
    let mut exp = exp as u32;
    if mantissa >= (1 << mantissa_bits) {
        if exp != 0 {
            mantissa >>= 1;
        }
        exp += 1;
    }
    let mut absolute = f32::from_bits((exp << 23).wrapping_add(mantissa & 0x007f_ffff));
    if absolute > 6.0 {
        absolute = 6.0;
    }
    f32::from_bits(absolute.to_bits().wrapping_add(bits & 0x8000_0000))
}

fn shift_and_round(mantissa: u32, tail_bits: i32) -> u32 {
    if tail_bits == 0 {
        return mantissa;
    }
    if tail_bits > 25 {
        return 0;
    }
    let half = 1_u32 << (tail_bits - 1);
    let tail = mantissa & ((1_u32 << tail_bits) - 1);
    let ret = mantissa >> tail_bits;
    // up past the half, and at exactly the half up only from an odd result (ties to even)
    if tail > half || (tail == half && ret % 2 == 1) {
        ret + 1
    } else {
        ret
    }
}

/// **Quark's dynamic MXFP4 quantize-dequantize of one 32-element block, in place.** A block of
/// fewer than 32 values is the tail of a row; this model has none (every reduction width is a
/// multiple of 32), and it is computed over the values given.
pub fn quark_mxfp4_qdq(block: &mut [f32]) {
    let amax = block
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f32, |left, right| {
            if right.is_nan() || right > left {
                right
            } else {
                left
            }
        });
    let scale = quark_even_scale(amax);
    for value in block.iter_mut() {
        *value = quark_e2m1_round(*value / scale) * scale;
    }
}

/// **Whether an activation is rounded to half precision before it is quantized** — the engine's
/// own input, a diagnostic: the AMD engine hands its products half-precision activations, so with
/// this set the reference quantizes what the engine quantizes, and what differs between the two is
/// then everything but the quantization's input. Off by default: Quark quantizes the `f32` value.
static HALF_PRECISION_INPUTS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Sets [`HALF_PRECISION_INPUTS`] for the process.
pub fn set_half_precision_inputs(enabled: bool) {
    HALF_PRECISION_INPUTS.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// `value` rounded to the nearest half-precision number, ties to even, as `f32`.
#[must_use]
pub fn round_to_half(value: f32) -> f32 {
    tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(value))
}

/// **Quantize-dequantizes a whole activation row of `f64` values**, block by block along the row:
/// each value is rounded to `f32` first (Quark computes in `f32`), then [`quark_mxfp4_qdq`].
pub fn quark_mxfp4_qdq_row(row: &mut [f64]) {
    let half = HALF_PRECISION_INPUTS.load(std::sync::atomic::Ordering::Relaxed);
    for block in row.chunks_mut(MXFP4_BLOCK_ELEMENTS) {
        let mut values = [0.0_f32; MXFP4_BLOCK_ELEMENTS];
        for (slot, value) in values.iter_mut().zip(block.iter()) {
            *slot = if half {
                round_to_half(*value as f32)
            } else {
                *value as f32
            };
        }
        quark_mxfp4_qdq(&mut values[..block.len()]);
        for (value, slot) in block.iter_mut().zip(values) {
            *value = f64::from(slot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The eight magnitudes and the sign follow the OCP table**; the scale is a power of two.
    #[test]
    fn codes_and_scales_follow_the_spec() {
        let expected = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for code in 0..8_u8 {
            assert_eq!(e2m1_value(code), expected[usize::from(code)]);
            assert_eq!(e2m1_value(code | 8), -expected[usize::from(code)]);
        }
        assert_eq!(e8m0_value(127), 1.0);
        assert_eq!(e8m0_value(120), 2f32.powi(-7));
        assert_eq!(e8m0_value(128), 2.0);
        assert_eq!(e8m0_value(0), 2f32.powi(-127));
        assert!(e8m0_value(255).is_nan());
    }

    /// **The GGUF block holds element `j` low and `j + 16` high**, under its one scale.
    #[test]
    fn a_gguf_block_decodes_low_nibbles_first() {
        let mut block = [0_u8; 17];
        block[0] = 126; // 0.5
        block[1] = 0x7_1; // element 0 = 0.5 code 1, element 16 = 6 code 7
        block[16] = 0xa_f; // element 15 = -6, element 31 = -1
        let values = decode_gguf_mxfp4_block(&block);
        assert_eq!(values[0], 0.25);
        assert_eq!(values[16], 3.0);
        assert_eq!(values[15], -3.0);
        assert_eq!(values[31], -0.5);
        assert_eq!(values[1], 0.0);
    }

    /// **The even scale rounds the block maximum to one mantissa bit, half up.**
    /// Hand computed: 6.0 → 2^2 → scale 1; 7.0 (1.75·4) → 8 → scale 2; 6.99 → stays 4 → scale 1;
    /// 1.0 → scale 1/4; 0 → 2^-127; 3.5 (1.75·2) → 4 → scale 1; `f32::MAX` and infinity → 2^127.
    #[test]
    fn the_even_scale_matches_hand_computed_values() {
        assert_eq!(quark_even_scale(6.0), 1.0);
        assert_eq!(quark_even_scale(7.0), 2.0);
        assert_eq!(quark_even_scale(6.99), 1.0);
        assert_eq!(quark_even_scale(1.0), 0.25);
        assert_eq!(quark_even_scale(3.5), 1.0);
        assert_eq!(quark_even_scale(3.49), 0.5);
        assert_eq!(quark_even_scale(0.0), 2f32.powi(-127));
        assert_eq!(quark_even_scale(1.0e-40), 2f32.powi(-127));
        assert_eq!(quark_even_scale(f32::INFINITY), 2f32.powi(127));
        assert!(quark_even_scale(f32::NAN).is_nan());
        // the rounding carries f32::MAX into the infinity exponent, as Quark's integer add does
        assert_eq!(quark_even_scale(f32::MAX), 2f32.powi(127));
    }

    /// **Element rounding is to the nearest E2M1 value, ties to the even code, saturated at 6.**
    /// Ties: 0.25 → 0 (code 0 even), 0.75 → 1 (code 2), 1.25 → 1 (code 2), 1.75 → 2 (code 4),
    /// 2.5 → 2, 3.5 → 4, 5 → 4; saturation: 6.5 and 100 → 6; tiny → +0 even when negative.
    #[test]
    fn the_element_rounding_matches_hand_computed_ties() {
        for (input, expected) in [
            (0.25, 0.0),
            (0.2501, 0.5),
            (0.75, 1.0),
            (1.25, 1.0),
            (1.2501, 1.5),
            (1.75, 2.0),
            (2.5, 2.0),
            (2.51, 3.0),
            (3.5, 4.0),
            (5.0, 4.0),
            (5.01, 6.0),
            (6.0, 6.0),
            (6.5, 6.0),
            (100.0, 6.0),
            (-2.5, -2.0),
            (-0.75, -1.0),
            (-5.5, -6.0),
        ] {
            assert_eq!(quark_e2m1_round(input), expected, "{input}");
        }
        assert_eq!(quark_e2m1_round(-0.1).to_bits(), 0.0_f32.to_bits());
        assert_eq!(quark_e2m1_round(1.0e-30), 0.0);
        assert!(quark_e2m1_round(f32::NAN).is_nan());
        assert_eq!(quark_e2m1_round(f32::NEG_INFINITY), f32::NEG_INFINITY);
    }

    /// **Every value of every block lies on the grid its scale makes**, and a value already on the
    /// grid is its own image (idempotence), over many pseudo-random blocks of every magnitude.
    #[test]
    fn a_block_lands_on_its_grid_and_stays_there() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for round in 0..4_000 {
            let mut block = [0.0_f32; 32];
            let magnitude = 2f32.powi((round % 60) - 30);
            for value in &mut block {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let unit = (state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
                *value = unit * magnitude;
            }
            let amax = block.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let scale = quark_even_scale(amax);
            let mut quantized = block;
            quark_mxfp4_qdq(&mut quantized);
            for (q, x) in quantized.iter().zip(block) {
                let code = q / scale;
                assert!(
                    E2M1_MAGNITUDES.contains(&code.abs()),
                    "{x} → {q} is not on scale {scale}"
                );
                // nearest: no grid point is closer than the chosen one, except by saturation
                let distance = (q - x).abs();
                for m in E2M1_MAGNITUDES {
                    let candidate = m * scale * x.signum();
                    assert!((candidate - x).abs() >= distance || x.abs() > 6.0 * scale);
                }
            }
            let mut again = quantized;
            quark_mxfp4_qdq(&mut again);
            assert_eq!(again, quantized);
        }
    }

    /// **An all-zero block stays zero and a NaN poisons only its own block.**
    #[test]
    fn zero_and_nan_blocks() {
        let mut zero = [0.0_f32; 32];
        quark_mxfp4_qdq(&mut zero);
        assert!(zero.iter().all(|value| *value == 0.0));
        let mut nan = [1.0_f32; 32];
        nan[3] = f32::NAN;
        quark_mxfp4_qdq(&mut nan);
        assert!(nan.iter().all(|value| value.is_nan()));
        let mut row = vec![1.0_f64; 64];
        row[40] = f64::NAN;
        quark_mxfp4_qdq_row(&mut row);
        assert!(row[..32].iter().all(|value| *value == 1.0));
        assert!(row[32..].iter().all(|value| value.is_nan()));
    }

    /// **A block whose maximum sits just under the next power of two rounds its scale up**, so the
    /// maximum lands on 4 rather than saturating at 6: `[7.5, …]` gives scale 2 and 7.5 → 8.
    #[test]
    fn the_even_scale_keeps_a_large_maximum_off_saturation() {
        let mut block = [0.0_f32; 32];
        block[0] = 7.5;
        block[1] = 1.0;
        block[2] = 0.4;
        quark_mxfp4_qdq(&mut block);
        assert_eq!(block[0], 8.0);
        assert_eq!(block[1], 1.0);
        assert_eq!(block[2], 0.0);
        // with a floor scale the same block would be 6, 1, 0.5
    }

    /// **The decode agrees with `tenta-quant`'s registered `gguf-mxfp4` storage**, bit for bit, on
    /// every code under every scale a model of this family carries.
    #[test]
    fn the_decode_agrees_with_the_registered_gguf_mxfp4_storage() {
        use tenta_quant::{
            BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry,
            RegisteredSemanticRef,
        };
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&tenta_quant::standard_alias(&registry, "gguf-mxfp4").expect("identity"))
                .expect("resolved"),
        )
        .expect("a reference");
        for exponent in [1_u8, 100, 107, 118, 127, 128, 200, 254] {
            let mut block = [0_u8; 17];
            block[0] = exponent;
            for (j, byte) in block[1..].iter_mut().enumerate() {
                *byte = (j as u8) | (((15 - j) as u8) << 4);
            }
            let ours = decode_gguf_mxfp4_block(&block);
            let mut bits = [0_u32; 32];
            let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                blocks: 1,
                input_bytes: 17,
                output_elements: 32,
            });
            tenta_quant::decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: &block,
                    offset: 0,
                    order: tenta_quant::ScalarByteOrder::Little,
                },
                &mut bits,
                &mut budget,
            )
            .expect("decode");
            // ggml's table spells code 8 as `+0` where OCP spells `-0`; the two are equal values
            for (value, word) in ours.iter().zip(bits) {
                assert_eq!(*value, f32::from_bits(word), "exponent {exponent}");
                assert!(
                    value.to_bits() == word || *value == 0.0,
                    "exponent {exponent}"
                );
            }
        }
    }
}
