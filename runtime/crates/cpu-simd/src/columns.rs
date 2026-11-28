// =============================================================================
// File: columns.rs
// Description: Disjoint column ranges of one row-major f32 output for the tasks of one parallel step: each task claims its columns of every row once, a claim that overlaps another or leaves the width is refused, and a claimed range is the only way to write.
// Example: let split = ColumnSplit::new(out, rows, width)?; lease.run(tiles, &|tile| { let mut cell = split.claim(first..first + count)?; cell.row_mut(row)?.copy_from_slice(..); });
// =============================================================================

//! **Why this exists.** An integer product writes a `rows × width` row-major output, and its
//! tasks each compute a range of output columns for every row. A task's values are therefore not
//! one contiguous range of the buffer, and safe Rust cannot hand several threads disjoint,
//! strided parts of one `&mut [f32]`. A lock around the whole buffer serialises the copies (on
//! the GB10 the participants of a prompt pass spent as long waiting for it as computing).
//! [`ColumnSplit`] hands out disjoint column ranges instead, each at most once.
//!
//! **The claim.** [`ColumnSplit::claim`] takes a column range. It is refused when it is empty,
//! when it ends past the width, or when it overlaps any range claimed before, by the same task or
//! another. The claimed columns are one bit each in a word array the split allocates once; a claim
//! sets its range's bits word by word (`fetch_or`) and is refused at the first bit already set, the
//! bits it set itself cleared again, so no column is ever held by two claims. No lock is taken (a
//! decode step claims tens of thousands of small tiles), so nothing can be poisoned. Two claims
//! that race over the same columns may both be refused; a claim is never given back: a split lives
//! for one step.
//!
//! **The one `unsafe` write.** A claimed range's row is a slice made from the buffer's base
//! pointer. That is sound because:
//! 1. the split holds the buffer's `&'a mut` borrow for its whole life, so nothing else reads or
//!    writes the buffer meanwhile, and no reference to the whole slice exists while cells live;
//! 2. the claimed column ranges are pairwise disjoint (the claim's check), so two cells never
//!    share an element of any row;
//! 3. every element a cell reaches is in bounds: the split checked `rows × width` against the
//!    buffer's length at [`ColumnSplit::new`], the claim checked `end ≤ width`, and a row is
//!    checked `< rows` before the slice is made;
//! 4. a cell gives out one row slice at a time ([`Columns::row_mut`] borrows the cell mutably), and
//!    a cell borrows the split, so it cannot outlive the buffer's borrow.
//!
//! So at any moment every element is reachable through at most one live `&mut`, exactly as with
//! `split_at_mut`.

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

/// Why a split or a claim is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnError {
    /// `rows × width` overflows or is not the buffer's length.
    Shape {
        /// Elements the shape covers, `usize::MAX` on overflow.
        needed: usize,
        /// Elements the buffer has.
        available: usize,
    },
    /// An empty column range.
    Empty,
    /// A range that ends past the width.
    PastWidth {
        /// The range's end.
        end: usize,
        /// The width.
        width: usize,
    },
    /// A range that overlaps one claimed before.
    Overlap {
        /// The first column of the range that was already claimed.
        column: usize,
    },
}

impl std::fmt::Display for ColumnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ColumnError::Shape { needed, available } => write!(
                f,
                "a column split of {needed} elements over a buffer of {available}"
            ),
            ColumnError::Empty => write!(f, "an empty column range"),
            ColumnError::PastWidth { end, width } => {
                write!(f, "a column range ending at {end} past the width {width}")
            }
            ColumnError::Overlap { column } => write!(
                f,
                "a column range overlapping a claimed range at column {column}"
            ),
        }
    }
}

impl std::error::Error for ColumnError {}

/// A row-major `rows × width` buffer whose column ranges are claimed once each (the module's rule).
pub struct ColumnSplit<'a> {
    base: *mut f32,
    rows: usize,
    width: usize,
    claimed: Box<[AtomicU64]>,
    _buffer: PhantomData<&'a mut [f32]>,
}

impl std::fmt::Debug for ColumnSplit<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColumnSplit")
            .field("rows", &self.rows)
            .field("width", &self.width)
            .finish_non_exhaustive()
    }
}

// SAFETY: sharing a split between threads lets each of them claim column ranges, and the claim
// refuses any range one of whose columns' bits is already set (each bit set by one atomic
// `fetch_or`, so exactly one claim sets it), so no two threads can reach the same element; the split holds the buffer's exclusive borrow, as a `&mut [f32]`, which
// is `Send`.
unsafe impl Sync for ColumnSplit<'_> {}

impl<'a> ColumnSplit<'a> {
    /// Splits `buffer`, `rows` rows of `width` elements, by columns.
    ///
    /// # Errors
    /// [`ColumnError::Shape`] when `rows × width` overflows or is not `buffer.len()`.
    pub fn new(
        buffer: &'a mut [f32],
        rows: usize,
        width: usize,
    ) -> Result<ColumnSplit<'a>, ColumnError> {
        let needed = rows.saturating_mul(width);
        if needed != buffer.len() {
            return Err(ColumnError::Shape {
                needed,
                available: buffer.len(),
            });
        }
        Ok(ColumnSplit {
            base: buffer.as_mut_ptr(),
            rows,
            width,
            claimed: (0..width.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            _buffer: PhantomData,
        })
    }

    /// The rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The width.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// The columns `columns` of every row, the first time a range that meets them is asked for.
    ///
    /// # Errors
    /// [`ColumnError::Empty`], [`ColumnError::PastWidth`], or [`ColumnError::Overlap`] when the range
    /// meets a range claimed before.
    pub fn claim(&self, columns: Range<usize>) -> Result<Columns<'_>, ColumnError> {
        if columns.start >= columns.end {
            return Err(ColumnError::Empty);
        }
        if columns.end > self.width {
            return Err(ColumnError::PastWidth {
                end: columns.end,
                width: self.width,
            });
        }
        // the range's bits, word by word; at the first bit already set, the bits this claim set are
        // cleared again (in the earlier words every bit of the range was set by this claim)
        let words = columns.start / 64..(columns.end - 1) / 64 + 1;
        let slots = self
            .claimed
            .get(words.clone())
            .ok_or(ColumnError::PastWidth {
                end: columns.end,
                width: self.width,
            })?;
        for (taken, (word, slot)) in words.zip(slots).enumerate() {
            let mask = range_mask(word, &columns);
            let previous = slot.fetch_or(mask, Ordering::AcqRel);
            if previous & mask != 0 {
                slot.fetch_and(!(mask & !previous), Ordering::AcqRel);
                for (earlier, slot) in (columns.start / 64..).zip(slots).take(taken) {
                    slot.fetch_and(!range_mask(earlier, &columns), Ordering::AcqRel);
                }
                return Err(ColumnError::Overlap {
                    column: word * 64 + (previous & mask).trailing_zeros() as usize,
                });
            }
        }
        Ok(Columns {
            base: self.base,
            rows: self.rows,
            width: self.width,
            columns,
            _split: PhantomData,
        })
    }
}

/// The bits of word `word` (columns `64·word .. 64·word + 64`) that `columns` covers.
fn range_mask(word: usize, columns: &Range<usize>) -> u64 {
    let low = columns.start.saturating_sub(word * 64).min(64);
    let high = (columns.end - word * 64).min(64);
    let below = |bits: usize| {
        if bits >= 64 {
            u64::MAX
        } else {
            (1_u64 << bits) - 1
        }
    };
    below(high) & !below(low)
}

/// One claimed column range of a [`ColumnSplit`], in every row.
pub struct Columns<'s> {
    base: *mut f32,
    rows: usize,
    width: usize,
    columns: Range<usize>,
    _split: PhantomData<&'s mut [f32]>,
}

impl std::fmt::Debug for Columns<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Columns")
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

impl Columns<'_> {
    /// The columns this cell writes.
    #[must_use]
    pub fn columns(&self) -> Range<usize> {
        self.columns.clone()
    }

    /// Row `row`'s elements in this cell's columns (`columns().len()` of them); `None` for a row
    /// past the split's.
    #[must_use]
    #[inline]
    pub fn row_mut(&mut self, row: usize) -> Option<&mut [f32]> {
        if row >= self.rows {
            return None;
        }
        // In bounds: `row < rows` and `columns.end ≤ width`, so the range ends at or before
        // `rows · width`, the buffer's length (checked by the split).
        let pointer = self
            .base
            .wrapping_add(row * self.width + self.columns.start);
        let len = self.columns.len();
        // SAFETY: `pointer .. pointer + len` lies inside the buffer the split borrows exclusively
        // (the bound above); no other cell's columns meet these (the claim), and the slice borrows
        // `self` mutably, so it is the only live reference to them (the module's rule).
        Some(unsafe { std::slice::from_raw_parts_mut(pointer, len) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_split_checks_its_shape() {
        let mut buffer = vec![0.0_f32; 12];
        assert!(ColumnSplit::new(&mut buffer, 3, 4).is_ok());
        assert_eq!(
            ColumnSplit::new(&mut buffer, 3, 5).err(),
            Some(ColumnError::Shape {
                needed: 15,
                available: 12
            })
        );
        assert!(matches!(
            ColumnSplit::new(&mut buffer, usize::MAX, 2),
            Err(ColumnError::Shape {
                needed: usize::MAX,
                ..
            })
        ));
    }

    /// **A claim that meets another is refused, the same range or a different one**; an empty range
    /// and one past the width are refused; disjoint ranges in any order are given.
    ///
    /// **Mutation caught:** a mask one bit wide on either side (an adjacent range refused), a claim
    /// testing only its first word.
    #[test]
    fn overlapping_empty_and_wide_claims_are_refused() {
        let mut buffer = vec![0.0_f32; 2 * 20];
        let split = ColumnSplit::new(&mut buffer, 2, 20).unwrap();
        assert!(split.claim(8..12).is_ok());
        assert_eq!(
            split.claim(8..12).err(),
            Some(ColumnError::Overlap { column: 8 })
        );
        assert_eq!(
            split.claim(11..14).err(),
            Some(ColumnError::Overlap { column: 11 })
        );
        assert_eq!(
            split.claim(4..9).err(),
            Some(ColumnError::Overlap { column: 8 })
        );
        assert_eq!(
            split.claim(0..20).err(),
            Some(ColumnError::Overlap { column: 8 })
        );
        assert_eq!(split.claim(5..5).err(), Some(ColumnError::Empty));
        assert_eq!(
            split.claim(18..21).err(),
            Some(ColumnError::PastWidth { end: 21, width: 20 })
        );
        // adjacent ranges on both sides, then one between two claims
        assert!(split.claim(12..16).is_ok());
        assert!(split.claim(0..8).is_ok());
        assert_eq!(
            split.claim(15..17).err(),
            Some(ColumnError::Overlap { column: 15 })
        );
        assert!(split.claim(16..20).is_ok());
    }

    /// **Claims across word boundaries**: a refused claim clears the bits it set, so the columns it
    /// did not meet stay free.
    ///
    /// **Mutation caught:** a refused claim leaving its earlier words' bits set (the last claim refused).
    #[test]
    fn a_refused_claim_across_words_gives_its_free_columns_back() {
        let mut buffer = vec![0.0_f32; 200];
        let split = ColumnSplit::new(&mut buffer, 1, 200).unwrap();
        assert!(split.claim(130..140).is_ok());
        assert_eq!(
            split.claim(10..135).err(),
            Some(ColumnError::Overlap { column: 130 })
        );
        assert!(split.claim(10..130).is_ok());
        assert!(split.claim(140..200).is_ok());
        assert!(split.claim(0..10).is_ok());
        assert_eq!(
            split.claim(63..65).err(),
            Some(ColumnError::Overlap { column: 63 })
        );
    }

    /// **Cells write their columns of every row and nothing else**, from several threads at once.
    #[test]
    fn cells_write_disjoint_columns_from_several_threads() {
        let (rows, width, block) = (5_usize, 37_usize, 4_usize);
        let mut buffer = vec![-1.0_f32; rows * width];
        let split = ColumnSplit::new(&mut buffer, rows, width).unwrap();
        std::thread::scope(|scope| {
            for first in (0..width).step_by(block) {
                let split = &split;
                scope.spawn(move || {
                    let mut cell = split.claim(first..(first + block).min(width)).unwrap();
                    for row in 0..rows {
                        for (k, value) in cell.row_mut(row).unwrap().iter_mut().enumerate() {
                            *value = (row * width + first + k) as f32;
                        }
                    }
                    assert!(cell.row_mut(rows).is_none());
                });
            }
        });
        drop(split);
        for (n, value) in buffer.iter().enumerate() {
            assert_eq!(*value, n as f32);
        }
    }
}
