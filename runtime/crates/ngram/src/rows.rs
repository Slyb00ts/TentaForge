// =============================================================================
// File: rows.rs
// Description: The registered encodings of one n-gram table row (owner decision 4 of 2026-11-12: the table is served in the formats the published files carry) and their exact decoders: BF16, F16 and F32 as stored, and ggml's Q4_0, Q5_1, Q8_0 and IQ4_NL blocks of 32.
// Example: let bytes = RowEncoding::Iq4Nl.row_bytes(128)?; RowEncoding::Iq4Nl.decode(&row, &mut values)?;
// =============================================================================

use crate::NgramError;

/// Elements one quantized block holds.
const GGML_BLOCK: usize = 32;
/// ggml's `kvalues_iq4nl`: the sixteen values an `IQ4_NL` code names, before its block's scale.
pub const IQ4_NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// **One row's encoding.** Each decodes to exact `f32` values: a stored float widened, or a block's `f16` scale
/// widened and multiplied once by its code's value (`Q5_1` then adds its widened `f16` minimum), as ggml's
/// `dequantize_row_*` computes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RowEncoding {
    Bf16,
    F16,
    F32,
    /// Blocks of an `f16` scale and sixteen code bytes: element `j` the low nibble of byte `j`, element `j + 16` its high
    /// nibble, `d · (q − 8)`. The Flash-Next converter's table (ADR-0068 §1.4).
    Q4_0,
    /// Blocks of an `f16` scale, an `f16` minimum, 32 fifth bits and sixteen code bytes: `d · q + m`.
    Q5_1,
    /// Blocks of an `f16` scale and 32 signed bytes: `d · q`.
    Q8_0,
    /// Blocks of an `f16` scale and sixteen code bytes into ggml's non-linear values: Qwen4-35B-A3B's published table.
    Iq4Nl,
}

impl RowEncoding {
    /// Every registered encoding.
    pub const ALL: [Self; 7] = [
        Self::Bf16,
        Self::F16,
        Self::F32,
        Self::Q4_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Iq4Nl,
    ];

    /// The name a record spells.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::Q4_0 => "q4_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_0 => "q8_0",
            Self::Iq4Nl => "iq4_nl",
        }
    }

    /// The encoding a record names.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|encoding| encoding.name() == name)
    }

    /// `(elements, bytes)` of one block (one value for a float).
    #[must_use]
    pub const fn block(self) -> (usize, usize) {
        match self {
            Self::Bf16 | Self::F16 => (1, 2),
            Self::F32 => (1, 4),
            Self::Q4_0 | Self::Iq4Nl => (GGML_BLOCK, 18),
            Self::Q5_1 => (GGML_BLOCK, 24),
            Self::Q8_0 => (GGML_BLOCK, 34),
        }
    }

    /// **Bytes one row of `width` values takes.**
    ///
    /// # Errors
    ///
    /// A width of zero or one that is not whole blocks.
    pub fn row_bytes(self, width: usize) -> Result<usize, NgramError> {
        let (elements, bytes) = self.block();
        if width == 0 || !width.is_multiple_of(elements) {
            return Err(NgramError::Width {
                encoding: self,
                width,
            });
        }
        Ok(width / elements * bytes)
    }

    /// **Decodes one row** into `out` (its width).
    ///
    /// # Errors
    ///
    /// A width that is not whole blocks, or a row of another length.
    pub fn decode(self, row: &[u8], out: &mut [f32]) -> Result<(), NgramError> {
        let expected = self.row_bytes(out.len())?;
        if row.len() != expected {
            return Err(NgramError::RowLength {
                expected,
                actual: row.len(),
            });
        }
        match self {
            Self::Bf16 => {
                for (value, pair) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                    *value = f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16);
                }
            }
            Self::F16 => {
                for (value, pair) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                    *value = f16_to_f32(u16::from_le_bytes(*pair));
                }
            }
            Self::F32 => {
                for (value, word) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                    *value = f32::from_le_bytes(*word);
                }
            }
            Self::Q4_0 | Self::Iq4Nl => {
                for (values, block) in out
                    .as_chunks_mut::<GGML_BLOCK>()
                    .0
                    .iter_mut()
                    .zip(row.as_chunks::<18>().0)
                {
                    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let code = |nibble: u8| -> f32 {
                        if self == Self::Q4_0 {
                            f32::from(nibble) - 8.0
                        } else {
                            f32::from(IQ4_NL_VALUES[usize::from(nibble)])
                        }
                    };
                    for j in 0..GGML_BLOCK / 2 {
                        let byte = block[2 + j];
                        values[j] = scale * code(byte & 15);
                        values[j + GGML_BLOCK / 2] = scale * code(byte >> 4);
                    }
                }
            }
            Self::Q5_1 => {
                for (values, block) in out
                    .as_chunks_mut::<GGML_BLOCK>()
                    .0
                    .iter_mut()
                    .zip(row.as_chunks::<24>().0)
                {
                    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let minimum = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                    let high = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
                    for j in 0..GGML_BLOCK / 2 {
                        let byte = block[8 + j];
                        let low = u32::from(byte & 15) | (((high >> j) << 4) & 0x10);
                        let up = u32::from(byte >> 4) | ((high >> (j + 12)) & 0x10);
                        values[j] = low as f32 * scale + minimum;
                        values[j + GGML_BLOCK / 2] = up as f32 * scale + minimum;
                    }
                }
            }
            Self::Q8_0 => {
                for (values, block) in out
                    .as_chunks_mut::<GGML_BLOCK>()
                    .0
                    .iter_mut()
                    .zip(row.as_chunks::<34>().0)
                {
                    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    for (value, code) in values.iter_mut().zip(&block[2..]) {
                        *value = scale * f32::from(code.cast_signed());
                    }
                }
            }
        }
        Ok(())
    }
}

/// An IEEE binary16 widened exactly.
fn f16_to_f32(bits: u16) -> f32 {
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x3ff);
    let magnitude = match exponent {
        // a subnormal is `mantissa · 2^-24`, exact in binary32
        0 => mantissa as f32 * f32::from_bits(0x3380_0000),
        31 if mantissa == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => f32::from_bits(((u32::from(exponent) + 112) << 23) | (mantissa << 13)),
    };
    if bits >> 15 == 1 {
        -magnitude
    } else {
        magnitude
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: [u8; 2] = 0x3c00_u16.to_le_bytes();

    #[test]
    fn a_q4_0_row_reads_its_scale_and_nibbles() {
        let mut row = [0_u8; 90];
        for block in 0..5 {
            row[block * 18..block * 18 + 2].copy_from_slice(&ONE);
            for j in 0..16 {
                row[block * 18 + 2 + j] = (j as u8) | (((15 - j) as u8) << 4);
            }
        }
        let mut values = [0.0_f32; 160];
        RowEncoding::Q4_0.decode(&row, &mut values).expect("decode");
        assert_eq!(values[0], -8.0);
        assert_eq!(values[15], 7.0);
        assert_eq!(values[16], 7.0);
        assert_eq!(values[31], -8.0);
        assert_eq!(f16_to_f32(0x0001), f32::from_bits(0x3380_0000));
        assert_eq!(f16_to_f32(0x8001), -f32::from_bits(0x3380_0000));
    }

    #[test]
    fn an_iq4_nl_row_reads_the_nonlinear_values() {
        let mut row = [0_u8; 72];
        for block in 0..4 {
            row[block * 18..block * 18 + 2].copy_from_slice(&0x4000_u16.to_le_bytes());
            for j in 0..16 {
                row[block * 18 + 2 + j] = (j as u8) | (((15 - j) as u8) << 4);
            }
        }
        let mut values = [0.0_f32; 128];
        RowEncoding::Iq4Nl
            .decode(&row, &mut values)
            .expect("decode");
        assert_eq!(values[0], -254.0);
        assert_eq!(values[15], 226.0);
        assert_eq!(values[16], 226.0);
        assert_eq!(values[31], -254.0);
        assert_eq!(RowEncoding::Iq4Nl.row_bytes(128), Ok(72));
    }

    #[test]
    fn q8_0_and_q5_1_rows_read_their_blocks() {
        let mut q8 = [0_u8; 34];
        q8[..2].copy_from_slice(&ONE);
        for (j, byte) in q8[2..].iter_mut().enumerate() {
            *byte = (j as i8 - 16).cast_unsigned();
        }
        let mut values = [0.0_f32; 32];
        RowEncoding::Q8_0.decode(&q8, &mut values).expect("decode");
        assert_eq!(values[0], -16.0);
        assert_eq!(values[31], 15.0);
        let mut q5 = [0_u8; 24];
        q5[..2].copy_from_slice(&ONE);
        q5[2..4].copy_from_slice(&0xbc00_u16.to_le_bytes());
        q5[4..8].copy_from_slice(&0x8000_0001_u32.to_le_bytes());
        q5[8] = 0xf3;
        RowEncoding::Q5_1.decode(&q5, &mut values).expect("decode");
        // element 0: code 3 with its fifth bit (bit 0) = 19, minus one
        assert_eq!(values[0], 18.0);
        // element 16: code 15 with its fifth bit (bit 16) clear
        assert_eq!(values[16], 14.0);
        // element 31: code 0 with its fifth bit (bit 31) = 16
        assert_eq!(values[31], 15.0);
    }

    #[test]
    fn a_row_of_another_length_is_refused() {
        let mut values = [0.0_f32; 128];
        assert!(RowEncoding::Q4_0.decode(&[0; 71], &mut values).is_err());
        assert!(RowEncoding::Q8_0.row_bytes(100).is_err());
        assert_eq!(RowEncoding::from_name("iq4_nl"), Some(RowEncoding::Iq4Nl));
    }
}
