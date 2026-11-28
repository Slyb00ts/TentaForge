// =============================================================================
// File: mxfp4.rs
// Description: The MXFP4 of the Flash-Next conversion: the Quark export's code packing (proven on the real file), the OCP E2M1 code table, Quark's static weight quantizer (even E8M0 scale, half-even E2M1 rounding, saturation at 6) that the dense part and the MTP experts are quantized by, the ggml block the dense matrices are stored in, and the expert unit's byte layout.
// Example: let (scale, codes) = quantize_block(&values); let unit = UnitLayout::of(2560, 640);
// =============================================================================

//! **The export's packing, proven** (`evidence/TF-P02-138/converter-20261112.md`): a code tensor
//! `U8 [rows, columns / 2]` holds element `2j` of a row in the **low** nibble of byte `j` and
//! element `2j + 1` in the high nibble; a scale tensor `U8 [rows, columns / 32]` holds one E8M0
//! byte per 32 elements of a row, value `2^(e - 127)`. A code is OCP E2M1: bit 3 the sign, bits 0-2
//! the index into `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`. Against the BF16 original of layer 0's experts
//! this reading has the MXFP4 quantization error and the swapped nibble order an error larger than
//! the weights, and [`quantize_block`] applied to the BF16 original reproduces every code and scale
//! byte of the export (`the_real_export_is_quarks_quantizer_of_the_bf16_original`).
//!
//! **The quantizer** is Quark 0.14's static MXFP4 weight quantizer (`scale_calculation_mode:
//! even`, `round_method: half_even`, no AWQ; `config.json` of the export), the rule
//! `tenta_reference::mxfp4` transcribes from Quark's source, written here a second time from the
//! same definition for the production path and held to the reference's bits:
//!
//! 1. `amax = max |x|` over the block's 32 values (every value finite; a NaN or an infinity is
//!    refused by name);
//! 2. `rounded = (bits(amax) + 2^21) & 0xff80_0000`, the magnitude rounded to one mantissa bit,
//!    ties away from zero; `E = clamp(floor(log2(rounded)) - 2, -127, 127)` (a zero block takes
//!    Quark's fill `2^-126`, so `E = -127`); the scale byte is `E + 127`;
//! 3. each code is `x / 2^E` (exact: a power of two) rounded to E2M1, ties to the even code, above
//!    `5` saturated to `6`; a value that rounds to zero is the positive zero code `0`.
//!
//! The thresholds of step 3 on `a = |x / 2^E|`: `a <= 0.25` is 0, below `0.75` is 0.5, up to
//! `1.25` is 1, below `1.75` is 1.5, up to `2.5` is 2, below `3.5` is 3, up to `5` is 4, beyond is 6.
//! The ties at `0.25`, `0.75`, `1.25`, `1.75`, `2.5`, `3.5` and `5` go to the code whose mantissa
//! bit is zero, which is Quark's half-even rounding of the code's one mantissa bit.

/// Elements under one E8M0 scale.
pub const MXFP4_BLOCK: usize = 32;
/// Bytes of the ggml `MXFP4` block (type 39): the E8M0 byte, then element `j` in the low nibble
/// and `j + 16` in the high nibble of byte `j + 1`.
pub use tenta_execution_artifact::GGML_MXFP4_BLOCK_BYTES;

use super::table::DIRECT_PAGE_BYTES;
/// E8M0 `255` is NaN in OCP MX; the export holds none and the conversion refuses one by name.
pub const E8M0_NAN: u8 = 255;

/// The value of an E2M1 code: bit 3 the sign, bits 0-2 the OCP magnitude `{0, 0.5, 1, 1.5, 2, 3,
/// 4, 6}`.
#[must_use]
pub fn e2m1_value(code: u8) -> f32 {
    let magnitude = match code & 7 {
        0 => 0.0,
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        _ => 6.0,
    };
    if code & 8 == 0 { magnitude } else { -magnitude }
}

/// `2^(e - 127)` exactly, `None` for the NaN byte `255`. `e = 0` is the subnormal `2^-127`.
#[must_use]
pub fn e8m0_value(exponent: u8) -> Option<f32> {
    match exponent {
        E8M0_NAN => None,
        0 => Some(f32::from_bits(1 << 22)),
        e => Some(f32::from_bits(u32::from(e) << 23)),
    }
}

/// Element `element` of a row packed the export's way (element `2j` low, `2j + 1` high); `None`
/// past the row.
#[must_use]
pub fn quark_code(codes: &[u8], element: usize) -> Option<u8> {
    let byte = codes.get(element / 2)?;
    Some(if element.is_multiple_of(2) {
        byte & 15
    } else {
        byte >> 4
    })
}

/// **Dequantizes one row stored the export's way** into `out` (`columns` values), exactly. A NaN
/// scale byte is an error naming the block.
pub fn dequantize_quark_row(codes: &[u8], scales: &[u8], out: &mut [f32]) -> Result<(), String> {
    if codes.len() * 2 != out.len() || scales.len() * MXFP4_BLOCK != out.len() {
        return Err(format!(
            "{} code bytes and {} scales do not make a row of {}",
            codes.len(),
            scales.len(),
            out.len()
        ));
    }
    let blocks = out.as_chunks_mut::<MXFP4_BLOCK>().0.iter_mut();
    let code_blocks = codes.as_chunks::<16>().0;
    for (block, ((values, scale), bytes)) in blocks.zip(scales).zip(code_blocks).enumerate() {
        let scale = e8m0_value(*scale).ok_or_else(|| format!("block {block} has the NaN scale"))?;
        for (pair, byte) in values.as_chunks_mut::<2>().0.iter_mut().zip(bytes) {
            *pair = [e2m1_value(byte & 15) * scale, e2m1_value(byte >> 4) * scale];
        }
    }
    Ok(())
}

/// **Quark's `even` scale byte for a block whose largest magnitude is `amax`** (finite, `>= 0`).
#[must_use]
pub fn even_scale_byte(amax: f32) -> u8 {
    let exponent = if amax == 0.0 {
        -126 // Quark's fill for a zero block: 2^-126
    } else {
        let rounded = (amax.to_bits().wrapping_add(1 << 21) >> 23) & 0xff;
        // a magnitude that rounds past the largest finite exponent is infinity, clamped to 127
        if rounded == 0xff {
            129
        } else {
            rounded as i32 - 127
        }
    };
    ((exponent - 2).clamp(-127, 127) + 127) as u8
}

/// **The E2M1 code of `scaled = x / 2^E`**, rounded half to even and saturated at 6.
#[must_use]
pub fn e2m1_code(scaled: f32) -> u8 {
    let magnitude = scaled.abs();
    let index: u8 = if magnitude <= 0.25 {
        0
    } else if magnitude < 0.75 {
        1
    } else if magnitude <= 1.25 {
        2
    } else if magnitude < 1.75 {
        3
    } else if magnitude <= 2.5 {
        4
    } else if magnitude < 3.5 {
        5
    } else if magnitude <= 5.0 {
        6
    } else {
        7
    };
    if index != 0 && scaled.is_sign_negative() {
        index | 8
    } else {
        index
    }
}

/// **Quantizes one block of 32 finite values**: its E8M0 byte and its 32 codes in element order.
///
/// # Errors
///
/// A NaN or an infinite value, naming its index.
pub fn quantize_block(values: &[f32]) -> Result<(u8, [u8; MXFP4_BLOCK]), String> {
    if values.len() != MXFP4_BLOCK {
        return Err(format!("a block of {} values", values.len()));
    }
    let mut amax = 0.0_f32;
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(format!("element {index} is {value}"));
        }
        amax = amax.max(value.abs());
    }
    let scale_byte = even_scale_byte(amax);
    // a power of two: the division is exact, as Quark's own is
    let scale = e8m0_value(scale_byte).ok_or("the even scale is never the NaN byte")?;
    let mut codes = [0_u8; MXFP4_BLOCK];
    for (code, value) in codes.iter_mut().zip(values) {
        *code = e2m1_code(value / scale);
    }
    Ok((scale_byte, codes))
}

/// **Quantizes a row into the export's packing**: `columns / 2` code bytes (element `2j` low) and
/// `columns / 32` scale bytes, appended to `codes` and `scales`.
///
/// # Errors
///
/// A row that is not whole blocks, or a value that is not finite, naming the element.
pub fn quantize_row_quark(
    values: &[f32],
    codes: &mut Vec<u8>,
    scales: &mut Vec<u8>,
) -> Result<(), String> {
    if !values.len().is_multiple_of(MXFP4_BLOCK) {
        return Err(format!(
            "a row of {} values is not whole blocks",
            values.len()
        ));
    }
    for (block, chunk) in values.as_chunks::<MXFP4_BLOCK>().0.iter().enumerate() {
        let (scale, block_codes) =
            quantize_block(chunk).map_err(|error| format!("block {block}: {error}"))?;
        scales.push(scale);
        codes.extend(
            block_codes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[low, high]| low | (high << 4)),
        );
    }
    Ok(())
}

/// **Quantizes a row into ggml `MXFP4` blocks** (type 39), appended to `out`.
///
/// # Errors
///
/// As [`quantize_row_quark`].
pub fn quantize_row_ggml(values: &[f32], out: &mut Vec<u8>) -> Result<(), String> {
    if !values.len().is_multiple_of(MXFP4_BLOCK) {
        return Err(format!(
            "a row of {} values is not whole blocks",
            values.len()
        ));
    }
    for (block, chunk) in values.as_chunks::<MXFP4_BLOCK>().0.iter().enumerate() {
        let (scale, codes) =
            quantize_block(chunk).map_err(|error| format!("block {block}: {error}"))?;
        out.push(scale);
        let (low, high) = codes.split_at(16);
        out.extend(low.iter().zip(high).map(|(low, high)| low | (high << 4)));
    }
    Ok(())
}

/// **Dequantizes one ggml `MXFP4` block** into its 32 values, exactly.
///
/// # Errors
///
/// The NaN scale byte.
pub fn dequantize_ggml_block(block: &[u8; GGML_MXFP4_BLOCK_BYTES]) -> Result<[f32; 32], String> {
    let [scale, bytes @ ..] = block;
    let scale = e8m0_value(*scale).ok_or("the NaN scale byte")?;
    let mut values = [0.0_f32; MXFP4_BLOCK];
    let (low, high) = values.split_at_mut(16);
    for ((low, high), byte) in low.iter_mut().zip(high).zip(bytes) {
        *low = e2m1_value(byte & 15) * scale;
        *high = e2m1_value(byte >> 4) * scale;
    }
    Ok(values)
}

/// One plane of an expert unit: a matrix's codes and its scales, at their offsets in the unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitPlane {
    pub rows: usize,
    pub columns: usize,
    pub codes_offset: usize,
    pub scales_offset: usize,
}

impl UnitPlane {
    /// The plane's code bytes: two codes a byte.
    #[must_use]
    pub const fn code_bytes(&self) -> usize {
        self.rows * self.columns / 2
    }

    /// The plane's scale bytes: one a block.
    #[must_use]
    pub const fn scale_bytes(&self) -> usize {
        self.rows * self.columns / MXFP4_BLOCK
    }
}

/// **The file's expert unit, `quark-unit` version 1**: one expert's gate, up and down matrices in
/// that order, each its export code tensor followed by its export scale tensor, byte for byte as
/// the export stores them (row-major, element `2j` in the low nibble), the unit zero-padded to a
/// whole number of 4 KiB pages. One unit is one contiguous copy whatever home it moves to. The
/// card's resident interleave (ADR-0068 §4.1 `mxfp4-unit-r16`) is a re-lay of these bytes at load,
/// not this file's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitLayout {
    pub gate: UnitPlane,
    pub up: UnitPlane,
    pub down: UnitPlane,
    /// The unit's bytes before the padding.
    pub payload: usize,
    /// The unit's bytes, a multiple of [`DIRECT_PAGE_BYTES`].
    pub bytes: usize,
}

impl UnitLayout {
    /// The layout of an expert of `width` intermediate rows over `hidden` inputs: gate and up are
    /// `[width, hidden]`, down is `[hidden, width]`.
    #[must_use]
    pub const fn of(hidden: usize, width: usize) -> Self {
        let page = DIRECT_PAGE_BYTES as usize;
        let gate = UnitPlane {
            rows: width,
            columns: hidden,
            codes_offset: 0,
            scales_offset: width * hidden / 2,
        };
        let up_start = gate.scales_offset + gate.scale_bytes();
        let up = UnitPlane {
            rows: width,
            columns: hidden,
            codes_offset: up_start,
            scales_offset: up_start + width * hidden / 2,
        };
        let down_start = up.scales_offset + up.scale_bytes();
        let down = UnitPlane {
            rows: hidden,
            columns: width,
            codes_offset: down_start,
            scales_offset: down_start + hidden * width / 2,
        };
        let payload = down.scales_offset + down.scale_bytes();
        Self {
            gate,
            up,
            down,
            payload,
            bytes: payload.div_ceil(page) * page,
        }
    }

    /// The three planes in unit order.
    #[must_use]
    pub const fn planes(&self) -> [UnitPlane; 3] {
        [self.gate, self.up, self.down]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_reference::mxfp4::{e2m1_value as reference_value, quark_e2m1_round};

    /// **The code rule is Quark's rounding**, value for value: for every BF16 value as a block
    /// element under every scale the even rule can choose for it and its neighbours, the code's
    /// value times the scale is the reference's `quark_e2m1_round`, and zero is the positive code.
    ///
    /// Mutation caught: a tie sent away from the even code (0.75 to 0.5, 2.5 to 3), saturation
    /// starting at 6 instead of above 5, a negative zero code 8.
    #[test]
    fn the_code_rule_is_quarks_half_even_rounding() {
        for bits in 0..=u16::MAX {
            let value = f32::from_bits(u32::from(bits) << 16);
            if !value.is_finite() {
                continue;
            }
            // below the even scale the value saturates; above it, it rounds toward zero
            for shift in [-2_i16, -1, 0, 1, 2, 3] {
                let byte = (i16::from(even_scale_byte(value.abs())) + shift).clamp(0, 254) as u8;
                let scale = e8m0_value(byte).expect("a finite scale");
                let scaled = value / scale;
                let code = e2m1_code(scaled);
                let expected = quark_e2m1_round(scaled);
                assert_eq!(
                    e2m1_value(code).to_bits(),
                    expected.to_bits(),
                    "bf16 {bits:#06x} under 2^({byte} - 127): code {code}"
                );
                assert_eq!(e2m1_value(code), reference_value(code));
            }
        }
        for tie in [0.25_f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] {
            assert_eq!(
                e2m1_value(e2m1_code(tie)),
                quark_e2m1_round(tie),
                "tie {tie}"
            );
            assert_eq!(
                e2m1_value(e2m1_code(-tie)),
                quark_e2m1_round(-tie),
                "tie -{tie}"
            );
        }
        assert_eq!(e2m1_code(-0.1), 0);
        assert_eq!(e2m1_code(7.5), 7);
    }

    /// **The scale byte is Quark's `even` scale**: equal to the reference's
    /// `quark_even_scale` for every BF16 magnitude, a zero block included.
    #[test]
    fn the_scale_byte_is_quarks_even_scale() {
        for bits in 0..0x7f80_u16 {
            let amax = f32::from_bits(u32::from(bits) << 16);
            let byte = even_scale_byte(amax);
            let reference = tenta_reference::mxfp4::quark_even_scale(amax);
            assert_eq!(
                e8m0_value(byte).expect("finite").to_bits(),
                reference.to_bits(),
                "amax bf16 {bits:#06x}"
            );
        }
        assert_eq!(e8m0_value(E8M0_NAN), None);
    }

    /// **A block quantizes to the reference's quantize-dequantize**, and the two packings hold the
    /// same codes: the export's (`2j` low) and ggml's (`j` low, `j + 16` high).
    #[test]
    fn both_packings_hold_the_reference_block() {
        let values: Vec<f32> = (0..64)
            .map(|index| ((index as f32) * 0.37 - 9.0).sin() * 0.02 * (1 + index % 5) as f32)
            .collect();
        let (mut codes, mut scales, mut ggml) = (Vec::new(), Vec::new(), Vec::new());
        quantize_row_quark(&values, &mut codes, &mut scales).expect("a row");
        quantize_row_ggml(&values, &mut ggml).expect("a row");
        let mut export = vec![0.0_f32; 64];
        dequantize_quark_row(&codes, &scales, &mut export).expect("a row");
        for (block, chunk) in values.as_chunks::<32>().0.iter().enumerate() {
            let mut expected = chunk.to_vec();
            tenta_reference::mxfp4::quark_mxfp4_qdq(&mut expected);
            let stored: &[u8; 17] = ggml[block * 17..(block + 1) * 17]
                .try_into()
                .expect("a block");
            let decoded = dequantize_ggml_block(stored).expect("a finite scale");
            for index in 0..32 {
                assert_eq!(
                    export[block * 32 + index].to_bits(),
                    expected[index].to_bits()
                );
                assert_eq!(decoded[index].to_bits(), expected[index].to_bits());
            }
        }
        assert!(quantize_block(&[f32::NAN; 32]).is_err());
        assert!(quantize_row_ggml(&[0.0; 33], &mut Vec::new()).is_err());
    }

    /// **The unit of this model is 2,611,200 bytes padded to 2,613,248** (638 pages; ADR-0068
    /// §4.1), its planes end to end in gate, up, down order.
    #[test]
    fn the_unit_layout_is_the_adrs() {
        let unit = UnitLayout::of(2560, 640);
        assert_eq!(unit.payload, 2_611_200);
        assert_eq!(unit.bytes, 2_613_248);
        assert_eq!(unit.bytes / DIRECT_PAGE_BYTES as usize, 638);
        assert_eq!(unit.gate.codes_offset, 0);
        assert_eq!(unit.gate.scales_offset, 819_200);
        assert_eq!(unit.up.codes_offset, 870_400);
        assert_eq!(unit.up.scales_offset, 1_689_600);
        assert_eq!(unit.down.codes_offset, 1_740_800);
        assert_eq!(unit.down.scales_offset, 2_560_000);
        assert_eq!(unit.down.code_bytes(), 819_200);
        assert_eq!(unit.down.scale_bytes(), 51_200);
    }
}
