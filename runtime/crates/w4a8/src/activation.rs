// =============================================================================
// File: activation.rs
// Description: Q8B32 activations: the quantizer kernel (§4 of the definition, written so the compiler vectorizes it), the rows a product reads (codes, scales and each block's code sum, which the unsigned-by-signed kernels subtract), and the borrowed view of a run of them.
// Example: let mut x = QuantizedRows::new(8, 2560)?; x.quantize(0, &hidden)?; let y = product(isa, &plane, &x.rows(0..1)?, &mut out)?;
// =============================================================================

//! **Two ways in.** A row is quantized here from its binary32 values ([`QuantizedRows::quantize`],
//! the CPU backend and the expert's own down-projection input) or taken as the codes and scales a
//! card already computed ([`QuantizedRows::set_codes`], the host miss road of ADR-0068 §6.1: the
//! CPU never re-derives what the card quantized). Either way the row also keeps `Σ q` a block,
//! computed here, so no caller can hand a kernel a sum that is not its codes'.
//!
//! **The quantizer kernel.** [`quantize_row`] is the definition's §4 with two exact rewrites:
//! `m` is the largest of the magnitudes' bit patterns as unsigned integers (for non-negative
//! binary32 values the integer order is the float order, and every NaN pattern is above `+inf`'s
//! `0x7f80_0000`, so the integer maximum *is* `max |v|` with NaN propagating), and `rne(t)` is
//! `(t + 1.5·2^23) − 1.5·2^23`, which rounds to nearest even exactly for `|t| ≤ 2^22` (`|t|` is at
//! most 127 and a hair here). Both are plain loops the compiler vectorizes; the permanent tests
//! hold them to the definition over the census of §10.

use crate::{BLOCK_LEN, CANONICAL_NAN, W4a8Error, blocks_of, definition::ZERO_BLOCK_BELOW};

/// `1.5 · 2^23`: adding and subtracting it rounds a binary32 of magnitude at most `2^22` to the
/// nearest integer, ties to even.
const ROUNDING_MAGIC: f32 = 12_582_912.0;

/// The bits of `+inf`; a magnitude pattern above it is a NaN.
const INFINITY_BITS: u32 = 0x7f80_0000;

/// **Q8B32 of one row** into caller buffers (`codes.len() == values.len()`, `scales.len() ==
/// values.len() / 32`): the definition's §4, bit for bit.
///
/// # Errors
///
/// A width that is not a nonzero multiple of 32 or buffers of the wrong length.
pub fn quantize_row(values: &[f32], codes: &mut [i8], scales: &mut [f32]) -> Result<(), W4a8Error> {
    crate::check_float_mode()?;
    let blocks = blocks_of(values.len())?;
    if codes.len() != values.len() {
        return Err(W4a8Error::Length {
            what: "the codes",
            got: codes.len(),
            needed: values.len(),
        });
    }
    if scales.len() != blocks {
        return Err(W4a8Error::Length {
            what: "the scales",
            got: scales.len(),
            needed: blocks,
        });
    }
    let (value_blocks, _) = values.as_chunks::<BLOCK_LEN>();
    let (code_blocks, _) = codes.as_chunks_mut::<BLOCK_LEN>();
    for ((v, q), d) in value_blocks.iter().zip(code_blocks).zip(scales.iter_mut()) {
        *d = quantize_block(v, q);
    }
    Ok(())
}

#[inline(always)]
fn quantize_block(v: &[f32; BLOCK_LEN], q: &mut [i8; BLOCK_LEN]) -> f32 {
    let m_bits = v
        .iter()
        .fold(0_u32, |m, x| m.max(x.to_bits() & 0x7fff_ffff));
    if m_bits >= INFINITY_BITS {
        *q = [0; BLOCK_LEN];
        return f32::from_bits(CANONICAL_NAN);
    }
    let m = f32::from_bits(m_bits);
    if m < ZERO_BLOCK_BELOW {
        *q = [0; BLOCK_LEN];
        return 0.0;
    }
    let d = m / 127.0;
    let rcp = 127.0 / m;
    for (code, x) in q.iter_mut().zip(v) {
        let t = x * rcp;
        let rounded = (t + ROUNDING_MAGIC) - ROUNDING_MAGIC;
        // An integer in -128..=128 before the clamp; -127..=127 after it.
        *code = rounded.clamp(-127.0, 127.0) as i8;
    }
    d
}

/// **Rows of Q8B32 activations**: `rows × columns` codes, `rows × columns/32` scales, and each
/// block's code sum. Allocated once; rows are written in place.
#[derive(Clone, Debug)]
pub struct QuantizedRows {
    codes: Vec<i8>,
    scales: Vec<f32>,
    sums: Vec<i32>,
    rows: usize,
    columns: usize,
}

impl QuantizedRows {
    /// Room for `rows` rows of `columns`, every row a zero row (codes 0, scales `+0.0`).
    ///
    /// # Errors
    ///
    /// No row, a refused width, or a size past `usize`.
    pub fn new(rows: usize, columns: usize) -> Result<QuantizedRows, W4a8Error> {
        let blocks = blocks_of(columns)?;
        if rows == 0 {
            return Err(W4a8Error::NoRows);
        }
        let elements = rows.checked_mul(columns).ok_or(W4a8Error::Overflow)?;
        Ok(QuantizedRows {
            codes: vec![0; elements],
            scales: vec![0.0; rows * blocks],
            sums: vec![0; rows * blocks],
            rows,
            columns,
        })
    }

    /// Rows held.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.rows
    }

    /// Columns a row.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Quantizes `values` (one row of binary32 values) into row `row` by [`quantize_row`].
    ///
    /// # Errors
    ///
    /// A row past the capacity or a width that is not this one.
    pub fn quantize(&mut self, row: usize, values: &[f32]) -> Result<(), W4a8Error> {
        let (codes, scales, sums) = self.row_mut(row, values.len())?;
        quantize_row(values, codes, scales)?;
        fill_sums(codes, sums);
        Ok(())
    }

    /// Takes row `row` as given codes and scales (a card's `Q8B32(x)`, ADR-0068 §6.1) and computes
    /// its block sums.
    ///
    /// # Errors
    ///
    /// A row past the capacity or lengths that are not this width's.
    pub fn set_codes(&mut self, row: usize, codes: &[i8], scales: &[f32]) -> Result<(), W4a8Error> {
        let blocks = self.columns / BLOCK_LEN;
        if scales.len() != blocks {
            return Err(W4a8Error::Length {
                what: "the scales",
                got: scales.len(),
                needed: blocks,
            });
        }
        let (own_codes, own_scales, sums) = self.row_mut(row, codes.len())?;
        own_codes.copy_from_slice(codes);
        own_scales.copy_from_slice(scales);
        fill_sums(own_codes, sums);
        Ok(())
    }

    fn row_mut(&mut self, row: usize, width: usize) -> Result<RowMut<'_>, W4a8Error> {
        if width != self.columns {
            return Err(W4a8Error::Length {
                what: "the row",
                got: width,
                needed: self.columns,
            });
        }
        if row >= self.rows {
            return Err(W4a8Error::Shape {
                what: "a row past the activations' capacity",
            });
        }
        let blocks = self.columns / BLOCK_LEN;
        let codes = self
            .codes
            .get_mut(row * self.columns..(row + 1) * self.columns)
            .ok_or(W4a8Error::Overflow)?;
        let scales = self
            .scales
            .get_mut(row * blocks..(row + 1) * blocks)
            .ok_or(W4a8Error::Overflow)?;
        let sums = self
            .sums
            .get_mut(row * blocks..(row + 1) * blocks)
            .ok_or(W4a8Error::Overflow)?;
        Ok((codes, scales, sums))
    }

    /// The view of rows `range`, the operand of a product.
    ///
    /// # Errors
    ///
    /// An empty range or one past the capacity.
    pub fn rows(&self, range: std::ops::Range<usize>) -> Result<ActivationRows<'_>, W4a8Error> {
        if range.is_empty() {
            return Err(W4a8Error::NoRows);
        }
        if range.end > self.rows {
            return Err(W4a8Error::Shape {
                what: "rows past the activations' capacity",
            });
        }
        let blocks = self.columns / BLOCK_LEN;
        let pick = |len: usize| range.start * len..range.end * len;
        Ok(ActivationRows {
            codes: self.codes.get(pick(self.columns)).unwrap_or(&[]),
            scales: self.scales.get(pick(blocks)).unwrap_or(&[]),
            sums: self.sums.get(pick(blocks)).unwrap_or(&[]),
            rows: range.len(),
            columns: self.columns,
        })
    }

    /// Row `row`'s codes and scales.
    #[must_use]
    pub fn row(&self, row: usize) -> Option<(&[i8], &[f32])> {
        let blocks = self.columns / BLOCK_LEN;
        Some((
            self.codes
                .get(row * self.columns..(row + 1) * self.columns)?,
            self.scales.get(row * blocks..(row + 1) * blocks)?,
        ))
    }
}

/// One row's codes, scales and block sums, borrowed for writing.
type RowMut<'r> = (&'r mut [i8], &'r mut [f32], &'r mut [i32]);

fn fill_sums(codes: &[i8], sums: &mut [i32]) {
    let (blocks, _) = codes.as_chunks::<BLOCK_LEN>();
    for (sum, block) in sums.iter_mut().zip(blocks) {
        *sum = block.iter().map(|q| i32::from(*q)).sum();
    }
}

/// **A borrowed run of quantized rows**: what a product reads. Made only by
/// [`QuantizedRows::rows`], so its sums are its codes'.
#[derive(Clone, Copy, Debug)]
pub struct ActivationRows<'a> {
    codes: &'a [i8],
    scales: &'a [f32],
    sums: &'a [i32],
    rows: usize,
    columns: usize,
}

impl<'a> ActivationRows<'a> {
    /// Rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Columns a row.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Row `row`: its codes, scales and block sums.
    #[inline(always)]
    #[must_use]
    pub fn row(&self, row: usize) -> (&'a [i8], &'a [f32], &'a [i32]) {
        let blocks = self.columns / BLOCK_LEN;
        (
            self.codes
                .get(row * self.columns..(row + 1) * self.columns)
                .unwrap_or(&[]),
            self.scales
                .get(row * blocks..(row + 1) * blocks)
                .unwrap_or(&[]),
            self.sums
                .get(row * blocks..(row + 1) * blocks)
                .unwrap_or(&[]),
        )
    }
}
