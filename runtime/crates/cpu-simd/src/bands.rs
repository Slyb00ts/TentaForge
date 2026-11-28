// =============================================================================
// File: bands.rs
// Description: Disjoint output cells for one parallel step: a tensor of equal planes split into plane blocks × in-plane bands, each cell handed out at most once, so the tasks of a pool step write one output buffer concurrently without overlapping (TF-P02-092 CG2).
// Example: let split = PlaneSplit::new(out, Grid::new(planes, plane_bytes, 4, row_bytes, 8)?)?; lease.run(split.grid().cells(), &|task| { let mut cell = split.claim(task)?; .. });
// =============================================================================

//! **Why this exists.** A graph node's output is `planes` equal planes (NCHW: one plane per batch
//! item and channel). A step splits the node into tasks that each write a band of rows of a block
//! of planes — so a task's bytes are not one contiguous range, and safe Rust cannot hand several
//! threads disjoint, non-contiguous parts of one `&mut [u8]` without allocating a list of slices
//! per step. [`PlaneSplit`] does it without allocation: it holds the buffer's exclusive borrow and
//! hands out each [`Cell`] of its [`Grid`] at most once.
//!
//! **The grid.** Planes are grouped into blocks of `plane_block` consecutive planes (the last block
//! may be shorter). Within a plane the bytes are cut into `unit`-byte units (the last may be
//! shorter) and the units into `bands` bands: band `b` covers units `⌊b·U/B⌋ .. ⌊(b+1)·U/B⌋`. Cell
//! `c` is plane block `c / bands` × band `c % bands`. Both partitions are monotone, so the cells
//! are pairwise disjoint and together cover every byte of the first `planes · plane_bytes`.
//!
//! **The one `unsafe`.** A cell's plane bytes are a slice made from the buffer's base pointer. That
//! is sound because (1) the split holds the buffer's `&'a mut` borrow for its whole life, so nothing
//! else reads or writes the buffer meanwhile; (2) distinct cells never share a byte (the grid
//! above); (3) a cell is handed out once ([`PlaneSplit::claim`] sets its bit atomically); and (4) a
//! cell gives out one plane slice at a time ([`Cell::plane_mut`] borrows the cell mutably), within
//! its own planes and band. So at any moment every byte is reachable through at most one live
//! `&mut`, exactly as with `split_at_mut`.

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

/// The most cells one split may have: a step's task count. 1,024 cells is 128 bytes of claim bits.
pub const MAX_CELLS: usize = 1024;

const WORDS: usize = MAX_CELLS / 64;

/// Why a grid or a split is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridError {
    /// A zero plane block, unit or band count.
    Empty,
    /// More than [`MAX_CELLS`] cells.
    TooManyCells,
    /// `planes · plane_bytes` overflows.
    Overflow,
    /// The buffer is shorter than the grid's `planes · plane_bytes`.
    Short {
        /// Bytes the grid covers.
        needed: usize,
        /// Bytes the buffer has.
        available: usize,
    },
}

/// How a tensor of equal planes is cut into cells (the module's grid).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    planes: usize,
    plane_bytes: usize,
    plane_block: usize,
    unit: usize,
    bands: usize,
}

impl Grid {
    /// `planes` planes of `plane_bytes`, blocks of `plane_block` planes, `bands` bands of
    /// `unit`-byte units per plane.
    ///
    /// # Errors
    /// [`GridError::Empty`] for a zero block, unit or band count; [`GridError::Overflow`];
    /// [`GridError::TooManyCells`].
    pub fn new(
        planes: usize,
        plane_bytes: usize,
        plane_block: usize,
        unit: usize,
        bands: usize,
    ) -> Result<Grid, GridError> {
        if plane_block == 0 || unit == 0 || bands == 0 {
            return Err(GridError::Empty);
        }
        planes.checked_mul(plane_bytes).ok_or(GridError::Overflow)?;
        let cells = planes
            .div_ceil(plane_block)
            .checked_mul(bands)
            .ok_or(GridError::TooManyCells)?;
        if cells > MAX_CELLS {
            return Err(GridError::TooManyCells);
        }
        Ok(Grid {
            planes,
            plane_bytes,
            plane_block,
            unit,
            bands,
        })
    }

    /// One cell covering everything.
    ///
    /// # Errors
    /// [`GridError::Overflow`].
    pub fn whole(planes: usize, plane_bytes: usize) -> Result<Grid, GridError> {
        Grid::new(planes, plane_bytes, planes.max(1), plane_bytes.max(1), 1)
    }

    /// Cells: plane blocks × bands (zero when there is no plane).
    #[must_use]
    pub const fn cells(&self) -> usize {
        self.planes.div_ceil(self.plane_block) * self.bands
    }

    /// Bytes the grid covers: `planes · plane_bytes`.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.planes * self.plane_bytes
    }

    /// Planes.
    #[must_use]
    pub const fn planes(&self) -> usize {
        self.planes
    }

    /// Bytes per plane.
    #[must_use]
    pub const fn plane_bytes(&self) -> usize {
        self.plane_bytes
    }

    /// Bands per plane.
    #[must_use]
    pub const fn bands(&self) -> usize {
        self.bands
    }

    /// The planes of cell `cell` (empty past the last cell).
    #[must_use]
    #[inline]
    pub fn planes_of(&self, cell: usize) -> Range<usize> {
        if cell >= self.cells() {
            return 0..0;
        }
        // `first` is below `planes` (the cell is a real one), so it cannot overflow; its end may
        // for a block near `usize::MAX`, and is then the last plane's end.
        let block = cell / self.bands;
        let first = block.saturating_mul(self.plane_block).min(self.planes);
        let end = first
            .checked_add(self.plane_block)
            .map_or(self.planes, |end| end.min(self.planes));
        first..end
    }

    /// The bytes within each of its planes that cell `cell` covers (empty past the last cell, or
    /// for a band with no unit when there are more bands than units).
    #[must_use]
    #[inline]
    pub fn span_of(&self, cell: usize) -> Range<usize> {
        if cell >= self.cells() {
            return 0..0;
        }
        let band = cell % self.bands;
        let units = self.plane_bytes.div_ceil(self.unit);
        // In u128: `band · units` cannot overflow, and the quotient is at most `units`.
        let at = |band: usize| -> usize {
            let unit = (band as u128 * units as u128 / self.bands as u128) as usize;
            unit.saturating_mul(self.unit).min(self.plane_bytes)
        };
        at(band)..at(band + 1)
    }
}

/// A buffer split into a [`Grid`]'s cells, each handed out once (the module's rule).
pub struct PlaneSplit<'a> {
    base: *mut u8,
    grid: Grid,
    claimed: [AtomicU64; WORDS],
    _buffer: PhantomData<&'a mut [u8]>,
}

impl std::fmt::Debug for PlaneSplit<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlaneSplit")
            .field("grid", &self.grid)
            .finish_non_exhaustive()
    }
}

// SAFETY: sharing a split between threads lets each of them claim cells, and a cell is handed out
// once and never shares a byte with another cell (the module's rule), so no two threads can reach
// the same byte; the split holds the buffer's exclusive borrow, as a `&mut [u8]`, which is `Send`.
unsafe impl Sync for PlaneSplit<'_> {}

impl<'a> PlaneSplit<'a> {
    /// Splits `buffer` by `grid`.
    ///
    /// # Errors
    /// [`GridError::Short`] when the buffer is shorter than the grid.
    pub fn new(buffer: &'a mut [u8], grid: Grid) -> Result<PlaneSplit<'a>, GridError> {
        if buffer.len() < grid.bytes() {
            return Err(GridError::Short {
                needed: grid.bytes(),
                available: buffer.len(),
            });
        }
        Ok(PlaneSplit {
            base: buffer.as_mut_ptr(),
            grid,
            claimed: std::array::from_fn(|_| AtomicU64::new(0)),
            _buffer: PhantomData,
        })
    }

    /// The grid.
    #[must_use]
    pub const fn grid(&self) -> Grid {
        self.grid
    }

    /// Cell `cell`, the first time it is asked for; `None` past the last cell or when it was
    /// already handed out.
    #[must_use]
    #[inline]
    pub fn claim(&self, cell: usize) -> Option<Cell<'_>> {
        if cell >= self.grid.cells() {
            return None;
        }
        let bit = 1_u64 << (cell % 64);
        let word = self.claimed.get(cell / 64)?;
        if word.fetch_or(bit, Ordering::AcqRel) & bit != 0 {
            return None;
        }
        Some(Cell {
            base: self.base,
            plane_bytes: self.grid.plane_bytes,
            planes: self.grid.planes_of(cell),
            span: self.grid.span_of(cell),
            _split: PhantomData,
        })
    }
}

/// One cell of a [`PlaneSplit`]: a block of planes × one band of bytes in each.
pub struct Cell<'s> {
    base: *mut u8,
    plane_bytes: usize,
    planes: Range<usize>,
    span: Range<usize>,
    _split: PhantomData<&'s mut [u8]>,
}

impl std::fmt::Debug for Cell<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cell")
            .field("planes", &self.planes)
            .field("span", &self.span)
            .finish_non_exhaustive()
    }
}

impl Cell<'_> {
    /// The planes this cell writes.
    #[must_use]
    #[inline]
    pub fn planes(&self) -> Range<usize> {
        self.planes.clone()
    }

    /// The bytes within each plane this cell writes.
    #[must_use]
    #[inline]
    pub fn span(&self) -> Range<usize> {
        self.span.clone()
    }

    /// Plane `plane`'s bytes in this cell's band (`span().len()` bytes); `None` for a plane outside
    /// the cell.
    #[must_use]
    #[inline]
    pub fn plane_mut(&mut self, plane: usize) -> Option<&mut [u8]> {
        if !self.planes.contains(&plane) {
            return None;
        }
        // In bounds: `plane < planes` and `span.end ≤ plane_bytes`, so the range ends at or before
        // `planes · plane_bytes`, which the split checked against the buffer's length.
        let start = plane * self.plane_bytes + self.span.start;
        let pointer = self.base.wrapping_add(start);
        // SAFETY: `pointer .. pointer + span.len()` lies inside the buffer the split borrows
        // exclusively for `'s` (the bound above); no other cell covers any of these bytes, this
        // cell was handed out once, and the slice borrows `self` mutably, so it is the only live
        // reference to them (the module's rule).
        Some(unsafe { std::slice::from_raw_parts_mut(pointer, self.span.len()) })
    }

    /// The band's bytes of `count ≤ N` consecutive planes from `first` at once (`span().len()`
    /// bytes each), the rest of the array empty: what a register tile of `N` output channels
    /// stores to. `None` when a plane is outside the cell or `count > N`.
    #[inline]
    #[must_use]
    pub fn planes_mut<const N: usize>(
        &mut self,
        first: usize,
        count: usize,
    ) -> Option<[&mut [u8]; N]> {
        let end = first.checked_add(count)?;
        if count > N || first < self.planes.start || end > self.planes.end {
            return None;
        }
        let (base, plane_bytes, start, len) = (
            self.base,
            self.plane_bytes,
            self.span.start,
            self.span.len(),
        );
        Some(std::array::from_fn(|k| {
            if k >= count {
                return <&mut [u8]>::default();
            }
            // In bounds as in `plane_mut`: plane `first + k` is inside the cell.
            let pointer = base.wrapping_add((first + k) * plane_bytes + start);
            // SAFETY: as in `plane_mut`, these bytes are this cell's own, inside the borrowed
            // buffer; the `count` slices are of distinct planes, so they never overlap one
            // another, and all of them borrow `self` mutably, so they are the only live
            // references to these bytes.
            unsafe { std::slice::from_raw_parts_mut(pointer, len) }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::{LoadSignal, PoolConfig, WorkerPool};

    fn grids() -> Vec<Grid> {
        let mut out = Vec::new();
        for planes in [0, 1, 2, 3, 7, 16] {
            for plane_bytes in [0, 1, 4, 63, 64, 100, 1000] {
                for plane_block in [1, 2, 3, 4, 16] {
                    for unit in [1, 4, 64, 256] {
                        for bands in [1, 2, 3, 5, 8, 13] {
                            if let Ok(grid) =
                                Grid::new(planes, plane_bytes, plane_block, unit, bands)
                            {
                                out.push(grid);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn the_cells_cover_every_byte_exactly_once() {
        for grid in grids() {
            let mut owner = vec![usize::MAX; grid.bytes()];
            for cell in 0..grid.cells() {
                for plane in grid.planes_of(cell) {
                    for at in grid.span_of(cell) {
                        let slot = &mut owner[plane * grid.plane_bytes + at];
                        assert_eq!(*slot, usize::MAX, "{grid:?} cell {cell} overlaps {slot}");
                        *slot = cell;
                    }
                }
            }
            assert!(
                owner.iter().all(|o| *o != usize::MAX),
                "{grid:?} leaves a byte uncovered"
            );
            // Bands are monotone and unit-aligned except at the plane's end.
            for cell in 0..grid.cells() {
                let span = grid.span_of(cell);
                assert!(span.start <= span.end);
                assert!(span.start % grid.unit == 0 || span.start == grid.plane_bytes);
            }
        }
    }

    #[test]
    fn a_grid_refuses_empty_counts_overflow_and_too_many_cells() {
        assert_eq!(Grid::new(4, 4, 0, 1, 1), Err(GridError::Empty));
        assert_eq!(Grid::new(4, 4, 1, 0, 1), Err(GridError::Empty));
        assert_eq!(Grid::new(4, 4, 1, 1, 0), Err(GridError::Empty));
        assert_eq!(Grid::new(usize::MAX, 2, 1, 1, 1), Err(GridError::Overflow));
        assert_eq!(Grid::new(1025, 1, 1, 1, 1), Err(GridError::TooManyCells));
        assert_eq!(Grid::new(32, 1, 1, 1, 32).map(|g| g.cells()), Ok(1024));
        assert_eq!(Grid::new(32, 1, 1, 1, 33), Err(GridError::TooManyCells));
        assert_eq!(Grid::whole(0, 0).map(|g| g.cells()), Ok(0));
        assert_eq!(Grid::whole(5, 12).map(|g| g.cells()), Ok(1));
    }

    #[test]
    fn a_last_block_near_the_end_of_usize_ends_at_the_last_plane() {
        // Two blocks of `usize::MAX − 1` planes: the second starts at `usize::MAX − 1`, and its end
        // (`first + plane_block`) would overflow; it is the last plane's end.
        let grid = Grid::new(usize::MAX, 0, usize::MAX - 1, 1, 1).expect("a grid");
        assert_eq!(grid.cells(), 2);
        assert_eq!(grid.planes_of(0), 0..usize::MAX - 1);
        assert_eq!(grid.planes_of(1), usize::MAX - 1..usize::MAX);
        assert_eq!(grid.planes_of(2), 0..0);
    }

    #[test]
    fn a_cell_is_handed_out_once_and_only_inside_the_grid() {
        let mut buffer = vec![0_u8; 64];
        let split = PlaneSplit::new(&mut buffer, Grid::new(4, 16, 2, 4, 2).unwrap()).unwrap();
        assert_eq!(split.grid().cells(), 4);
        let first = split.claim(1);
        assert!(first.is_some());
        assert!(split.claim(1).is_none(), "a second claim of the same cell");
        assert!(split.claim(4).is_none(), "past the last cell");
        let mut cell = first.unwrap();
        assert_eq!(cell.planes(), 0..2);
        assert_eq!(cell.span(), 8..16);
        assert!(cell.plane_mut(2).is_none(), "a plane of another block");
        cell.plane_mut(1).unwrap().fill(7);
        let expected: Vec<u8> = (0..64)
            .map(|i| if (24..32).contains(&i) { 7 } else { 0 })
            .collect();
        assert_eq!(buffer, expected);
    }

    #[test]
    fn several_planes_at_once_are_the_cell_s_own_and_distinct() {
        let mut buffer = vec![0_u8; 6 * 8];
        let split = PlaneSplit::new(&mut buffer, Grid::new(6, 8, 3, 4, 2).unwrap()).unwrap();
        let mut cell = split.claim(3).unwrap();
        assert_eq!((cell.planes(), cell.span()), (3..6, 4..8));
        assert!(
            cell.planes_mut::<4>(2, 2).is_none(),
            "a plane of another block"
        );
        assert!(cell.planes_mut::<4>(4, 3).is_none(), "past the block");
        assert!(cell.planes_mut::<2>(3, 3).is_none(), "more than N");
        let [a, b, c, d] = cell.planes_mut::<4>(3, 3).unwrap();
        assert!(d.is_empty());
        a.fill(1);
        b.fill(2);
        c.fill(3);
        let mut expected = vec![0_u8; 48];
        for (plane, value) in [(3, 1), (4, 2), (5, 3)] {
            expected[plane * 8 + 4..plane * 8 + 8].fill(value);
        }
        assert_eq!(buffer, expected);
    }

    #[test]
    fn a_short_buffer_is_refused() {
        let mut buffer = vec![0_u8; 15];
        assert_eq!(
            PlaneSplit::new(&mut buffer, Grid::new(4, 4, 1, 1, 1).unwrap()).err(),
            Some(GridError::Short {
                needed: 16,
                available: 15
            })
        );
    }

    #[test]
    fn concurrent_cells_write_every_byte_of_one_buffer() {
        let pool = WorkerPool::new(PoolConfig {
            workers: Some(7),
            // One domain: on a two-CCD machine a lease takes helpers from one domain only.
            topology: Some(crate::topology::CpuTopology::unknown()),
            pin_to_domains: false,
            load: LoadSignal::Ignore,
            ..PoolConfig::default()
        });
        for grid in grids().into_iter().filter(|g| g.bytes() > 0).step_by(7) {
            let mut buffer = vec![0_u8; grid.bytes() + 3];
            let split = PlaneSplit::new(&mut buffer, grid).unwrap();
            let mut lease = pool.lease(8);
            lease.run(grid.cells(), &|task| {
                let mut cell = split.claim(task).expect("each task once");
                for plane in cell.planes() {
                    let span = cell.span();
                    let bytes = cell.plane_mut(plane).expect("own plane");
                    for (k, byte) in bytes.iter_mut().enumerate() {
                        *byte = ((plane * 31 + span.start + k) % 251) as u8 + 1;
                    }
                }
            });
            drop(lease);
            for (at, byte) in buffer.iter().enumerate() {
                let expected = if at < grid.bytes() {
                    let (plane, offset) = (at / grid.plane_bytes, at % grid.plane_bytes);
                    ((plane * 31 + offset) % 251) as u8 + 1
                } else {
                    0
                };
                assert_eq!(*byte, expected, "{grid:?} byte {at}");
            }
        }
    }
}
