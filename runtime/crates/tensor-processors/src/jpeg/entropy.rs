// =============================================================================
// File: jpeg/entropy.rs
// Description: Huffman entropy decoding of one block (annex §A): a sequential block's dequantised coefficients and coefficient count (T.81 F.2.2), and the four progressive procedures — DC first and refinement, AC first and refinement with end-of-band runs (T.81 G.2).
// Example: let n = decode_sequential(&mut bits, dc, ac, &quant, &mut pred, &mut block)?;
// =============================================================================

use super::bits::Bits;
use super::error::JpegError;
use super::huffman::{HuffmanTable, LOOKAHEAD, extend};
use super::markers::ZIGZAG;

/// The natural index of zig-zag position `k` (`k` below 64).
#[inline(always)]
fn natural(k: usize) -> usize {
    usize::from(ZIGZAG.get(k & 63).copied().unwrap_or(0))
}

/// A sequential block: the DC difference and the AC run/size codes, each coefficient written
/// dequantised (wrapping 32-bit products) at its natural position of `block`, which the caller
/// zeroed. Returns the block's coefficient count (annex §C.3).
///
/// # Errors
/// `Malformed` for a code its table lacks or a run past the block's end.
#[inline(always)]
pub(crate) fn decode_sequential(
    reader: &mut Bits<'_>,
    dc: &HuffmanTable,
    ac: &HuffmanTable,
    quant: &[i32; 64],
    pred: &mut i32,
    block: &mut [i32; 64],
) -> Result<u8, JpegError> {
    // The reader's state in locals for the block (written back on every exit), so that the
    // coefficient stores cannot be taken to alias it.
    let mut local = *reader;
    let result = sequential_block(&mut local, dc, ac, quant, pred, block);
    *reader = local;
    result
}

#[inline(always)]
fn sequential_block(
    bits: &mut Bits<'_>,
    dc: &HuffmanTable,
    ac: &HuffmanTable,
    quant: &[i32; 64],
    pred: &mut i32,
    block: &mut [i32; 64],
) -> Result<u8, JpegError> {
    bits.ensure();
    let size = u32::from(dc.decode(bits)?);
    let diff = extend(bits.take(size), size);
    *pred = pred.wrapping_add(diff);
    block[0] = pred.wrapping_mul(quant[0]);
    let mut k = 1_usize;
    while k < 64 {
        bits.ensure();
        let fused = ac.fused(bits.peek(LOOKAHEAD));
        if fused != 0 {
            k += ((fused >> 8) & 15) as usize;
            if k > 63 {
                return Err(JpegError::Malformed("a JPEG block's run passes its end"));
            }
            let n = natural(k);
            let value = (fused as i32) >> 16;
            if let (Some(slot), Some(q)) = (block.get_mut(n), quant.get(n)) {
                *slot = value.wrapping_mul(*q);
            }
            bits.consume(fused & 0xFF);
            k += 1;
            continue;
        }
        let rs = ac.decode(bits)?;
        let (run, size) = (usize::from(rs >> 4), u32::from(rs & 15));
        if size != 0 {
            k += run;
            if k > 63 {
                return Err(JpegError::Malformed("a JPEG block's run passes its end"));
            }
            let n = natural(k);
            let value = extend(bits.take(size), size);
            if let (Some(slot), Some(q)) = (block.get_mut(n), quant.get(n)) {
                *slot = value.wrapping_mul(*q);
            }
            k += 1;
        } else if run == 15 {
            k += 16;
        } else {
            return Ok(k as u8);
        }
    }
    Ok(64)
}

/// The progressive state of one scan: the successive-approximation bit and the end-of-band run.
pub(crate) struct Progressive {
    pub(crate) ss: usize,
    pub(crate) se: usize,
    /// `1 << Al` as a coefficient.
    pub(crate) bit: i16,
    /// Blocks still to skip (first scans) or to refine without new coefficients.
    pub(crate) eob_run: u32,
}

impl Progressive {
    /// DC first (Ah = 0): the difference added to the predictor, which is stored truncated to 16
    /// bits and shifted left by `Al` (wrapping).
    #[inline]
    pub(crate) fn dc_first(
        &self,
        bits: &mut Bits<'_>,
        dc: &HuffmanTable,
        pred: &mut i32,
        block: &mut [i16; 64],
    ) -> Result<(), JpegError> {
        bits.ensure();
        let size = u32::from(dc.decode(bits)?);
        let diff = extend(bits.take(size), size);
        *pred = pred.wrapping_add(diff);
        block[0] = (*pred as i16).wrapping_mul(self.bit);
        Ok(())
    }

    /// DC refinement: one bit, added at `Al` when set.
    #[inline]
    pub(crate) fn dc_refine(&self, bits: &mut Bits<'_>, block: &mut [i16; 64]) {
        if bits.bit() == 1 {
            block[0] = block[0].wrapping_add(self.bit);
        }
    }

    /// AC first (Ah = 0) over `Ss..=Se`, a block of an end-of-band run skipped by the caller.
    #[inline]
    pub(crate) fn ac_first(
        &mut self,
        reader: &mut Bits<'_>,
        ac: &HuffmanTable,
        block: &mut [i16; 64],
    ) -> Result<(), JpegError> {
        let mut local = *reader;
        let result = self.ac_first_block(&mut local, ac, block);
        *reader = local;
        result
    }

    #[inline(always)]
    fn ac_first_block(
        &mut self,
        bits: &mut Bits<'_>,
        ac: &HuffmanTable,
        block: &mut [i16; 64],
    ) -> Result<(), JpegError> {
        let (se, bit) = (self.se, self.bit);
        let mut k = self.ss;
        while k <= se {
            bits.ensure();
            let fused = ac.fused(bits.peek(LOOKAHEAD));
            let (run, value) = if fused != 0 {
                bits.consume(fused & 0xFF);
                (((fused >> 8) & 15) as usize, (fused as i32) >> 16)
            } else {
                let rs = ac.decode(bits)?;
                let (run, size) = (u32::from(rs >> 4), u32::from(rs & 15));
                if size == 0 {
                    if run == 15 {
                        k += 16;
                        continue;
                    }
                    // An end-of-band run of 2^r + bits blocks, this one included.
                    self.eob_run = (1 << run) + bits.take(run) - 1;
                    return Ok(());
                }
                (run as usize, extend(bits.take(size), size))
            };
            k += run;
            if k > se {
                return Err(JpegError::Malformed("a JPEG band's run passes its end"));
            }
            if let Some(slot) = block.get_mut(natural(k)) {
                *slot = (value as i16).wrapping_mul(bit);
            }
            k += 1;
        }
        Ok(())
    }

    /// AC refinement over `Ss..=Se` (T.81 G.1.2.3): new coefficients of magnitude `1 << Al`, and a
    /// correction bit for each coefficient already non-zero that is passed over; inside an
    /// end-of-band run only the correction bits.
    #[inline]
    pub(crate) fn ac_refine(
        &mut self,
        reader: &mut Bits<'_>,
        ac: &HuffmanTable,
        block: &mut [i16; 64],
    ) -> Result<(), JpegError> {
        let mut local = *reader;
        let result = self.ac_refine_block(&mut local, ac, block);
        *reader = local;
        result
    }

    #[inline(always)]
    fn ac_refine_block(
        &mut self,
        bits: &mut Bits<'_>,
        ac: &HuffmanTable,
        block: &mut [i16; 64],
    ) -> Result<(), JpegError> {
        let (bit, se) = (self.bit, self.se);
        let mut k = self.ss;
        if self.eob_run == 0 {
            loop {
                bits.ensure();
                let rs = ac.decode(bits)?;
                let mut run = i32::from(rs >> 4);
                let size = rs & 15;
                let mut value = 0_i16;
                if size == 0 {
                    if run != 15 {
                        self.eob_run = (1 << run) + bits.take(run as u32);
                        break;
                    }
                } else {
                    value = if bits.bit() == 1 {
                        bit
                    } else {
                        bit.wrapping_neg()
                    };
                }
                if k <= se {
                    loop {
                        let n = natural(k);
                        let coefficient = block.get(n).copied().unwrap_or(0);
                        if coefficient != 0 {
                            refine(bits, block, n, coefficient, bit);
                        } else {
                            run -= 1;
                            if run < 0 {
                                break;
                            }
                        }
                        if k == se {
                            break;
                        }
                        k += 1;
                    }
                }
                if value != 0
                    && let Some(slot) = block.get_mut(natural(k))
                {
                    *slot = value;
                }
                k += 1;
                if k > se {
                    break;
                }
            }
        }
        if self.eob_run > 0 {
            if block.iter().skip(1).any(|c| *c != 0) {
                while k <= se {
                    let n = natural(k);
                    let coefficient = block.get(n).copied().unwrap_or(0);
                    if coefficient != 0 {
                        refine(bits, block, n, coefficient, bit);
                    }
                    k += 1;
                }
            }
            self.eob_run -= 1;
        }
        Ok(())
    }
}

/// A correction bit for the non-zero coefficient at `n`: when set, and the coefficient lacks the
/// bit, its magnitude grows by it.
#[inline(always)]
fn refine(bits: &mut Bits<'_>, block: &mut [i16; 64], n: usize, coefficient: i16, bit: i16) {
    if bits.bit() == 1
        && (coefficient & bit) == 0
        && let Some(slot) = block.get_mut(n)
    {
        *slot = if coefficient >= 0 {
            coefficient.wrapping_add(bit)
        } else {
            coefficient.wrapping_sub(bit)
        };
    }
}
