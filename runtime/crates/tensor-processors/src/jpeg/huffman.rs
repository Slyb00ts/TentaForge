// =============================================================================
// File: jpeg/huffman.rs
// Description: Canonical JPEG Huffman tables (T.81 Annex C, F.2.2.3): built from a DHT body's counts and symbols, validated as `image-decode` v1 validates them, with a 9-bit lookup, a fused 9-bit run/value lookup for AC tables and a per-length slow path to 16 bits.
// Example: let table = HuffmanTable::build(&counts, &symbols, TableClass::Ac)?; let symbol = table.decode(&mut bits)?;
// =============================================================================

use super::bits::Bits;
use super::error::JpegError;

/// The bits a primary lookup resolves: `image-decode` v1's lookahead
/// ([`crate::image::JPEG_HUFFMAN_LOOKAHEAD_BITS`]).
pub(crate) const LOOKAHEAD: u32 = 9;
const LOOKUP: usize = 1 << LOOKAHEAD;

/// Whether a table codes DC differences (symbols are magnitude categories 0–15) or AC run/size
/// pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TableClass {
    /// Tc = 0.
    Dc,
    /// Tc = 1.
    Ac,
}

/// One Huffman table, ready to decode.
#[derive(Clone)]
pub(crate) struct HuffmanTable {
    /// For every 9-bit prefix: `(length << 8) | symbol` of the code it starts with, or 0 when that
    /// code is longer than 9 bits (or no code starts so).
    lookup: [u16; LOOKUP],
    /// AC tables only: for every 9-bit prefix holding a whole code *and* its magnitude bits, the
    /// decoded coefficient: `value << 16 | run << 8 | total bits`; 0 otherwise.
    fused: [u32; LOOKUP],
    /// Per code length 10–16: one past the last code of that length, left-justified in 16 bits,
    /// or 0 when the length has no codes.
    bound: [u32; 17],
    /// Per code length: the first code of that length (right-justified).
    first_code: [u32; 17],
    /// Per code length: the index in `symbols` of the first code of that length.
    first_index: [u32; 17],
    /// The symbols in code order (`count` of them).
    symbols: [u8; 256],
}

/// `EXTEND` (T.81 F.2.2.1): the signed value of `size` magnitude bits `v`.
#[inline(always)]
pub(crate) fn extend(v: u32, size: u32) -> i32 {
    // `size` is 1–15 here and `v < 2^size`, so neither shift nor the subtraction overflows.
    let v = v as i32;
    if size == 0 {
        0
    } else if v < (1 << (size - 1)) {
        v - (1 << size) + 1
    } else {
        v
    }
}

impl HuffmanTable {
    /// Builds a table from `counts[l - 1]` codes of `l` bits and their `symbols` in code order.
    ///
    /// # Errors
    /// `Malformed` when the counts assign a code past the last code of a length (the all-ones code
    /// point of each length is reserved, as `image-decode` v1 has always required), or a DC symbol
    /// is above 15.
    pub(crate) fn build(
        counts: &[u8; 16],
        symbols: &[u8],
        class: TableClass,
    ) -> Result<Self, JpegError> {
        let bad = JpegError::Malformed("a JPEG Huffman table whose codes overflow their lengths");
        let mut table = Self {
            lookup: [0; LOOKUP],
            fused: [0; LOOKUP],
            bound: [0; 17],
            first_code: [0; 17],
            first_index: [0; 17],
            symbols: [0; 256],
        };
        let total: usize = counts.iter().map(|c| usize::from(*c)).sum();
        if total > 256 || symbols.len() != total {
            return Err(JpegError::Malformed(
                "a JPEG Huffman table with more than 256 symbols",
            ));
        }
        for (slot, symbol) in table.symbols.iter_mut().zip(symbols) {
            *slot = *symbol;
        }
        if class == TableClass::Dc && symbols.iter().any(|s| *s > 15) {
            return Err(JpegError::Malformed(
                "a JPEG DC Huffman table with a symbol above 15",
            ));
        }
        // Canonical codes (T.81 C.2): codes of one length are consecutive, and the first code of
        // the next length is one past the last, doubled.
        let mut code = 0_u32;
        let mut index = 0_u32;
        for (length, count) in (1_u32..=16).zip(counts) {
            let count = u32::from(*count);
            let l = length as usize;
            if let Some(slot) = table.first_code.get_mut(l) {
                *slot = code;
            }
            if let Some(slot) = table.first_index.get_mut(l) {
                *slot = index;
            }
            code += count;
            if code >= 1 << length {
                return Err(bad);
            }
            if count > 0
                && length > LOOKAHEAD
                && let Some(slot) = table.bound.get_mut(l)
            {
                *slot = code << (16 - length);
            }
            // The codes of this length that fit the lookahead fill their prefixes.
            if length <= LOOKAHEAD {
                let span = 1_u32 << (LOOKAHEAD - length);
                for c in (code - count)..code {
                    let symbol = table
                        .symbols
                        .get((index + c - (code - count)) as usize)
                        .copied()
                        .unwrap_or(0);
                    let entry = ((length as u16) << 8) | u16::from(symbol);
                    let start = (c << (LOOKAHEAD - length)) as usize;
                    for (prefix, slot) in (start..)
                        .zip(table.lookup.iter_mut().skip(start))
                        .take(span as usize)
                    {
                        *slot = entry;
                        if class == TableClass::Ac {
                            let run = u32::from(symbol >> 4);
                            let size = u32::from(symbol & 15);
                            if size != 0
                                && length + size <= LOOKAHEAD
                                && let Some(fused) = table.fused.get_mut(prefix)
                            {
                                let bits = ((prefix as u32) >> (LOOKAHEAD - length - size))
                                    & ((1 << size) - 1);
                                let value = extend(bits, size);
                                *fused = ((value as u32) << 16) | (run << 8) | (length + size);
                            }
                        }
                    }
                }
            }
            index += count;
            code <<= 1;
        }
        Ok(table)
    }

    /// The fused AC entry for the next 9 bits: `Some((value, run, total bits))` when the next code
    /// and its magnitude bits fit in them.
    #[inline(always)]
    pub(crate) fn fused(&self, peek9: u32) -> u32 {
        self.fused
            .get(peek9 as usize & (LOOKUP - 1))
            .copied()
            .unwrap_or(0)
    }

    /// Decodes the next symbol from `bits`, which holds at least 16 bits (or reads zeros past the
    /// segment's end), and consumes its code.
    ///
    /// # Errors
    /// `Malformed` when no code of the table starts the next 16 bits.
    #[inline(always)]
    pub(crate) fn decode(&self, bits: &mut Bits<'_>) -> Result<u8, JpegError> {
        let peek = bits.peek(LOOKAHEAD);
        let entry = self
            .lookup
            .get(peek as usize & (LOOKUP - 1))
            .copied()
            .unwrap_or(0);
        if entry != 0 {
            bits.consume(u32::from(entry >> 8));
            return Ok(entry as u8);
        }
        let (symbol, length) = self.decode_long(bits.peek(16))?;
        bits.consume(length);
        Ok(symbol)
    }

    /// The slow path: the symbol and length of the code of 10 to 16 bits that starts `peek`, the
    /// next 16 bits (a function of values, so the caller's reader keeps its registers).
    #[cold]
    fn decode_long(&self, peek: u32) -> Result<(u8, u32), JpegError> {
        for length in (LOOKAHEAD + 1)..=16 {
            let l = length as usize;
            let bound = self.bound.get(l).copied().unwrap_or(0);
            if peek < bound {
                let code = peek >> (16 - length);
                let first = self.first_code.get(l).copied().unwrap_or(0);
                let index = self.first_index.get(l).copied().unwrap_or(0) + (code - first);
                return Ok((
                    self.symbols.get(index as usize).copied().unwrap_or(0),
                    length,
                ));
            }
        }
        Err(JpegError::Malformed("a JPEG Huffman code its table lacks"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_complete_code_is_refused_and_one_with_a_spare_point_is_built() {
        // Two 1-bit codes use the all-ones point: refused.
        let mut counts = [0_u8; 16];
        counts[0] = 2;
        assert!(HuffmanTable::build(&counts, &[0, 1], TableClass::Dc).is_err());
        // One 1-bit and one 2-bit code leave `11` spare.
        counts[0] = 1;
        counts[1] = 1;
        assert!(HuffmanTable::build(&counts, &[0, 1], TableClass::Dc).is_ok());
        assert!(HuffmanTable::build(&counts, &[0, 16], TableClass::Dc).is_err());
        assert!(HuffmanTable::build(&counts, &[0, 16], TableClass::Ac).is_ok());
    }

    #[test]
    fn extend_maps_magnitude_bits_to_signed_values() {
        assert_eq!(extend(0, 1), -1);
        assert_eq!(extend(1, 1), 1);
        assert_eq!(extend(0, 3), -7);
        assert_eq!(extend(3, 3), -4);
        assert_eq!(extend(4, 3), 4);
        assert_eq!(extend(0x7FFF, 15), 0x7FFF);
        assert_eq!(extend(0, 15), -0x7FFF);
    }
}
